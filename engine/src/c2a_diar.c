#include "c2a_diar.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <wasm_simd128.h>

/* ============================================================================
 * PYN3 v1 exact layout constants (written by engine/pack/pack_pyannote_seg3.py)
 * ============================================================================ */
#define PYN3_HEADER_BYTES  64u
#define PYN3_CONV0_OUT     80
#define PYN3_CONV0_K       251
#define PYN3_CONV0_KPAD    256
#define PYN3_CONV0_STRIDE  10
#define PYN3_CONV1_OUT     60
#define PYN3_CONV1_COLS    400 /* 5 * 80 */
#define PYN3_CONV2_OUT     60
#define PYN3_CONV2_COLS    300 /* 5 * 60 */
#define PYN3_CONV2_CPAD    304
#define PYN3_LSTM_LAYERS   4
#define PYN3_LSTM_H        128
#define PYN3_LSTM_GATES    512 /* 4 * 128 (ONNX IOFC order) */
#define PYN3_LIN0_OUT      128
#define PYN3_LIN1_OUT      128
#define PYN3_NUM_CLASSES   7

/* Streaming live defaults */
#define LIVE_WIN_SAMPLES   (4 * C2A_DIAR_SR)       /* 4.0s = 64000 */
#define LIVE_HOP_SAMPLES   ((3 * C2A_DIAR_SR) / 10)/* 0.30s = 4800 */
#define LIVE_MIN_BUF       (18 * C2A_DIAR_SR / 10) /* 1.8s warmup */
#define LIVE_MIN_UTT_SAMP  (12 * C2A_DIAR_SR / 10) /* 0.75s -> 12000 */
#define LIVE_RING_CAP      (LIVE_WIN_SAMPLES + 4096)
#define LIVE_CONV0_CAP     ((LIVE_RING_CAP - PYN3_CONV0_K) / PYN3_CONV0_STRIDE + 8)

typedef struct {
    int           rows;
    int           cols;
    int           cols_pad;
    const float  *scales;
    const int8_t *q;
} q8_mat_t;

struct c2a_diar_model {
    uint8_t *raw;

    /* FP32 front-end, norms & biases */
    const float *wav_norm_w;  /* [1] */
    const float *wav_norm_b;  /* [1] */
    const float *conv0_w;     /* [80, 256] */
    const float *conv0_sum;   /* [80] */
    const float *norm0_w;     /* [80] */
    const float *norm0_b;     /* [80] */
    const float *conv1_b;     /* [60] */
    const float *norm1_w;     /* [60] */
    const float *norm1_b;     /* [60] */
    const float *conv2_b;     /* [60] */
    const float *norm2_w;     /* [60] */
    const float *norm2_b;     /* [60] */
    const float *lstm_b[PYN3_LSTM_LAYERS][2]; /* [512] pre-summed Wb+Rb */
    const float *lin0_b;      /* [128] */
    const float *lin1_b;      /* [128] */
    const float *cls_b;       /* [7] */

    /* Load-time row-wise Q8 copy of conv0_w for L1-resident SIMD Conv0 */
    float   conv0_q8_scales[PYN3_CONV0_OUT];
    int8_t  conv0_q8_data[PYN3_CONV0_OUT * PYN3_CONV0_KPAD];
    q8_mat_t conv0_q8;

    /* Packed Q8 matrices */
    q8_mat_t conv1_w;
    q8_mat_t conv2_w;
    q8_mat_t lstm_ih[PYN3_LSTM_LAYERS][2];
    q8_mat_t lstm_hh[PYN3_LSTM_LAYERS][2];
    q8_mat_t lin0_w;
    q8_mat_t lin1_w;
    q8_mat_t cls_w;
};

struct c2a_diar_ctx {
    const c2a_diar_model_t *m;

    /* Dynamically sized forward scratch buffers */
    int    cap_samples;
    float *buf_a;      /* max(T0_pool * 80, T * 256) */
    float *buf_b;      /* max(T1 * 60, T * 256) */
    float *buf_xh;     /* T * 512 */
    float *buf_conv0;  /* T0 * 80 (for non-streaming forward) */

    /* Streaming live 4s rolling state (lazily allocated) */
    float   *ring_pcm;        /* [LIVE_RING_CAP] */
    float   *ring_conv0;      /* [LIVE_CONV0_CAP * 80] */
    int      ring_len;        /* valid samples in ring_pcm */
    int      ring_conv0_valid;/* valid stride-10 positions in ring_conv0 */
    uint64_t ring_start_abs;  /* absolute sample index of ring_pcm[0] */
    int      has_ring_start;
    uint64_t next_eval_abs;   /* next abs sample count to run live hop */
    int      has_pending;
    double   pending_cut_sec;
    double   last_fired_sec;
};

/* ============================================================================
 * Little-endian readers & Model Loader
 * ============================================================================ */
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int bind_q8(q8_mat_t *dst, const uint8_t **pp, const uint8_t *end,
                   int rows, int cols, int cols_pad) {
    size_t sc_bytes = (size_t)rows * sizeof(float);
    size_t q_bytes  = (size_t)rows * (size_t)cols_pad;
    if ((size_t)(end - *pp) < sc_bytes + q_bytes) return -1;
    dst->rows     = rows;
    dst->cols     = cols;
    dst->cols_pad = cols_pad;
    dst->scales   = (const float *)(*pp);
    *pp += sc_bytes;
    dst->q        = (const int8_t *)(*pp);
    *pp += q_bytes;
    return 0;
}

c2a_diar_model_t *c2a_diar_load_mem(const void *data, size_t size) {
    if (!data || size < PYN3_HEADER_BYTES + 1024u) return NULL;
    const uint8_t *in = (const uint8_t *)data;
    uint32_t magic   = rd_u32(in + 0);
    uint32_t version = rd_u32(in + 4);
    uint32_t flags   = rd_u32(in + 8);
    uint32_t n_bytes = rd_u32(in + 12);
    if (magic != C2A_DIAR_MAGIC || version != C2A_DIAR_VERSION ||
        (flags & 1u) == 0u || n_bytes > size || n_bytes < PYN3_HEADER_BYTES) {
        return NULL;
    }

    c2a_diar_model_t *m = (c2a_diar_model_t *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->raw = (uint8_t *)malloc(n_bytes);
    if (!m->raw) {
        free(m);
        return NULL;
    }
    memcpy(m->raw, data, n_bytes);

    const uint8_t *p   = m->raw + PYN3_HEADER_BYTES;
    const uint8_t *end = m->raw + n_bytes;

    /* FP32 section: exact 25,441 floats = 101,764 bytes */
    const size_t f32_floats = 2u + (size_t)(PYN3_CONV0_OUT * PYN3_CONV0_KPAD) +
                              (size_t)PYN3_CONV0_OUT +
                              (size_t)(2 * PYN3_CONV0_OUT) +
                              (size_t)(3 * PYN3_CONV1_OUT) +
                              (size_t)(3 * PYN3_CONV2_OUT) +
                              (size_t)(PYN3_LSTM_LAYERS * 2 * PYN3_LSTM_GATES) +
                              (size_t)(PYN3_LIN0_OUT + PYN3_LIN1_OUT + PYN3_NUM_CLASSES);
    if ((size_t)(end - p) < f32_floats * sizeof(float)) {
        c2a_diar_free_model(m);
        return NULL;
    }
    const float *fp = (const float *)p;
    m->wav_norm_w = fp; fp += 1;
    m->wav_norm_b = fp; fp += 1;
    m->conv0_w    = fp; fp += PYN3_CONV0_OUT * PYN3_CONV0_KPAD;
    m->conv0_sum  = fp; fp += PYN3_CONV0_OUT;
    m->norm0_w    = fp; fp += PYN3_CONV0_OUT;
    m->norm0_b    = fp; fp += PYN3_CONV0_OUT;
    m->conv1_b    = fp; fp += PYN3_CONV1_OUT;
    m->norm1_w    = fp; fp += PYN3_CONV1_OUT;
    m->norm1_b    = fp; fp += PYN3_CONV1_OUT;
    m->conv2_b    = fp; fp += PYN3_CONV2_OUT;
    m->norm2_w    = fp; fp += PYN3_CONV2_OUT;
    m->norm2_b    = fp; fp += PYN3_CONV2_OUT;
    for (int l = 0; l < PYN3_LSTM_LAYERS; l++) {
        for (int d = 0; d < 2; d++) {
            m->lstm_b[l][d] = fp;
            fp += PYN3_LSTM_GATES;
        }
    }
    m->lin0_b = fp; fp += PYN3_LIN0_OUT;
    m->lin1_b = fp; fp += PYN3_LIN1_OUT;
    m->cls_b  = fp; fp += PYN3_NUM_CLASSES;
    p = (const uint8_t *)fp;

    /* Heavy Q8 matrices */
    if (bind_q8(&m->conv1_w, &p, end, PYN3_CONV1_OUT, PYN3_CONV1_COLS, PYN3_CONV1_COLS) != 0 ||
        bind_q8(&m->conv2_w, &p, end, PYN3_CONV2_OUT, PYN3_CONV2_COLS, PYN3_CONV2_CPAD) != 0) {
        c2a_diar_free_model(m);
        return NULL;
    }
    for (int l = 0; l < PYN3_LSTM_LAYERS; l++) {
        int in_cols = (l == 0) ? 60 : 256;
        int in_pad  = (l == 0) ? 64 : 256;
        for (int d = 0; d < 2; d++) {
            if (bind_q8(&m->lstm_ih[l][d], &p, end, PYN3_LSTM_GATES, in_cols, in_pad) != 0 ||
                bind_q8(&m->lstm_hh[l][d], &p, end, PYN3_LSTM_GATES, PYN3_LSTM_H, PYN3_LSTM_H) != 0) {
                c2a_diar_free_model(m);
                return NULL;
            }
        }
    }
    if (bind_q8(&m->lin0_w, &p, end, PYN3_LIN0_OUT, 256, 256) != 0 ||
        bind_q8(&m->lin1_w, &p, end, PYN3_LIN1_OUT, 128, 128) != 0 ||
        bind_q8(&m->cls_w,  &p, end, PYN3_NUM_CLASSES, 128, 128) != 0) {
        c2a_diar_free_model(m);
        return NULL;
    }

    /* Pre-quantize Conv0 filters [80, 256] into L1-resident Q8 (20 KiB) */
    for (int r = 0; r < PYN3_CONV0_OUT; r++) {
        const float *wrow = m->conv0_w + (size_t)r * PYN3_CONV0_KPAD;
        float amax = 0.0f;
        for (int c = 0; c < PYN3_CONV0_K; c++) {
            float v = fabsf(wrow[c]);
            if (v > amax) amax = v;
        }
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / sc;
        m->conv0_q8_scales[r] = sc;
        int8_t *qrow = m->conv0_q8_data + (size_t)r * PYN3_CONV0_KPAD;
        for (int c = 0; c < PYN3_CONV0_K; c++) {
            float qf = wrow[c] * inv;
            int qi = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qrow[c] = (int8_t)qi;
        }
        for (int c = PYN3_CONV0_K; c < PYN3_CONV0_KPAD; c++) qrow[c] = 0;
    }
    m->conv0_q8.rows     = PYN3_CONV0_OUT;
    m->conv0_q8.cols     = PYN3_CONV0_K;
    m->conv0_q8.cols_pad = PYN3_CONV0_KPAD;
    m->conv0_q8.scales   = m->conv0_q8_scales;
    m->conv0_q8.q        = m->conv0_q8_data;

    return m;
}

void c2a_diar_free_model(c2a_diar_model_t *m) {
    if (!m) return;
    free(m->raw);
    free(m);
}

/* ============================================================================
 * Context lifecycle & lazy scratch allocation
 * ============================================================================ */
c2a_diar_ctx_t *c2a_diar_ctx_create(const c2a_diar_model_t *m) {
    if (!m) return NULL;
    c2a_diar_ctx_t *ctx = (c2a_diar_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->m = m;
    ctx->last_fired_sec = -10.0;
    return ctx;
}

void c2a_diar_ctx_reset(c2a_diar_ctx_t *ctx) {
    if (!ctx) return;
    ctx->ring_len         = 0;
    ctx->ring_conv0_valid = 0;
    ctx->ring_start_abs   = 0;
    ctx->has_ring_start   = 0;
    ctx->next_eval_abs    = 0;
    ctx->has_pending      = 0;
    ctx->pending_cut_sec  = 0.0;
    ctx->last_fired_sec   = -10.0;
}

void c2a_diar_ctx_destroy(c2a_diar_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->buf_a);
    free(ctx->buf_b);
    free(ctx->buf_xh);
    free(ctx->buf_conv0);
    free(ctx->ring_pcm);
    free(ctx->ring_conv0);
    free(ctx);
}

static int ensure_scratch(c2a_diar_ctx_t *ctx, int n_samples, int need_conv0_buf) {
    if (n_samples <= ctx->cap_samples && (!need_conv0_buf || ctx->buf_conv0 != NULL)) {
        return 0;
    }
    int cap = n_samples > ctx->cap_samples ? n_samples : ctx->cap_samples;
    if (cap < 64000) cap = 64000;
    int t0      = (cap - PYN3_CONV0_K) / PYN3_CONV0_STRIDE + 1;
    int t0_pool = t0 / 3;
    int t1      = (t0_pool > 4) ? (t0_pool - 4) : 1;
    int t       = t0 / 27 + 4;

    size_t sz_a = (size_t)t0_pool * 80u;
    if ((size_t)t * 256u > sz_a) sz_a = (size_t)t * 256u;
    size_t sz_b = (size_t)t1 * 60u;
    if ((size_t)t * 256u > sz_b) sz_b = (size_t)t * 256u;
    size_t sz_xh = (size_t)t * 512u;

    if (cap > ctx->cap_samples) {
        float *na  = (float *)realloc(ctx->buf_a,  sz_a  * sizeof(float));
        float *nb  = (float *)realloc(ctx->buf_b,  sz_b  * sizeof(float));
        float *nxh = (float *)realloc(ctx->buf_xh, sz_xh * sizeof(float));
        if (!na || !nb || !nxh) {
            if (na)  ctx->buf_a  = na;
            if (nb)  ctx->buf_b  = nb;
            if (nxh) ctx->buf_xh = nxh;
            return -1;
        }
        ctx->buf_a  = na;
        ctx->buf_b  = nb;
        ctx->buf_xh = nxh;
        if (ctx->buf_conv0) {
            float *nc0 = (float *)realloc(ctx->buf_conv0, (size_t)t0 * 80u * sizeof(float));
            if (!nc0) return -1;
            ctx->buf_conv0 = nc0;
        }
        ctx->cap_samples = cap;
    }
    if (need_conv0_buf && !ctx->buf_conv0) {
        ctx->buf_conv0 = (float *)malloc((size_t)t0 * 80u * sizeof(float));
        if (!ctx->buf_conv0) return -1;
    }
    return 0;
}

static int ensure_live_ring(c2a_diar_ctx_t *ctx) {
    if (!ctx->ring_pcm) {
        ctx->ring_pcm = (float *)malloc((size_t)LIVE_RING_CAP * sizeof(float));
        if (!ctx->ring_pcm) return -1;
    }
    if (!ctx->ring_conv0) {
        ctx->ring_conv0 = (float *)malloc((size_t)LIVE_CONV0_CAP * PYN3_CONV0_OUT * sizeof(float));
        if (!ctx->ring_conv0) return -1;
    }
    return 0;
}

/* ============================================================================
 * High-speed SIMD kernels (11-bit int16 activations x int8 weights -> int32)
 * ============================================================================ */

/* Quantize float x[cols] into symmetric 11-bit int16 xq[cols_pad] in [-1024..1024].
 * Max dot product for cols<=400: 400 * 127 * 1024 = 52M << INT32_MAX (41x headroom!). */
static inline float quantize_act_i16(const float *x, int cols, int cols_pad, int16_t *xq) {
    float amax = 0.0f;
    for (int i = 0; i < cols; i++) {
        float v = fabsf(x[i]);
        if (v > amax) amax = v;
    }
    if (amax < 1e-12f) {
        memset(xq, 0, (size_t)cols_pad * sizeof(int16_t));
        return 0.0f;
    }
    float scale = amax * (1.0f / 1024.0f);
    float inv   = 1024.0f / amax;
    for (int i = 0; i < cols; i++) {
        float qf = x[i] * inv;
        int qi = (int)(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
        if (qi > 1024) qi = 1024;
        if (qi < -1024) qi = -1024;
        xq[i] = (int16_t)qi;
    }
    for (int i = cols; i < cols_pad; i++) xq[i] = 0;
    return scale;
}

static inline int32_t hsum_i32x4(v128_t v) {
    return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1) +
           wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
}

/* 2-row unrolled Q8 x I16 matvec (reuses xq loads across 2 rows).
 * If add_mode==0: out[r] = bias[r] + dot(W[r], x)   (bias may be NULL -> 0)
 * If add_mode==1: out[r] += dot(W[r], x) */
static void q8_matvec_i16_impl(const q8_mat_t *M, const int16_t *xq, float x_scale,
                               const float *bias, float *out, int add_mode) {
    const int rows = M->rows;
    const int cpad = M->cols_pad;
    if (x_scale == 0.0f) {
        if (!add_mode) {
            if (bias) memcpy(out, bias, (size_t)rows * sizeof(float));
            else      memset(out, 0, (size_t)rows * sizeof(float));
        }
        return;
    }
    int r = 0;
    for (; r + 1 < rows; r += 2) {
        const int8_t *w0 = M->q + (size_t)r * (size_t)cpad;
        const int8_t *w1 = w0 + cpad;
        v128_t acc0 = wasm_i32x4_splat(0);
        v128_t acc1 = wasm_i32x4_splat(0);
        for (int c = 0; c < cpad; c += 16) {
            v128_t xlo = wasm_v128_load(xq + c);
            v128_t xhi = wasm_v128_load(xq + c + 8);

            v128_t a0 = wasm_v128_load(w0 + c);
            acc0 = wasm_i32x4_add(acc0, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a0), xlo));
            acc0 = wasm_i32x4_add(acc0, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a0), xhi));

            v128_t a1 = wasm_v128_load(w1 + c);
            acc1 = wasm_i32x4_add(acc1, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a1), xlo));
            acc1 = wasm_i32x4_add(acc1, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a1), xhi));
        }
        float v0 = (float)hsum_i32x4(acc0) * (M->scales[r]     * x_scale);
        float v1 = (float)hsum_i32x4(acc1) * (M->scales[r + 1] * x_scale);
        if (add_mode) {
            out[r]     += v0;
            out[r + 1] += v1;
        } else {
            out[r]     = (bias ? bias[r]     : 0.0f) + v0;
            out[r + 1] = (bias ? bias[r + 1] : 0.0f) + v1;
        }
    }
    for (; r < rows; r++) {
        const int8_t *w0 = M->q + (size_t)r * (size_t)cpad;
        v128_t acc0 = wasm_i32x4_splat(0);
        for (int c = 0; c < cpad; c += 16) {
            v128_t xlo = wasm_v128_load(xq + c);
            v128_t xhi = wasm_v128_load(xq + c + 8);
            v128_t a0  = wasm_v128_load(w0 + c);
            acc0 = wasm_i32x4_add(acc0, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(a0), xlo));
            acc0 = wasm_i32x4_add(acc0, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(a0), xhi));
        }
        float v0 = (float)hsum_i32x4(acc0) * (M->scales[r] * x_scale);
        if (add_mode) out[r] += v0;
        else          out[r]  = (bias ? bias[r] : 0.0f) + v0;
    }
}

/* 4-timestep tiled Q8 x I16 matmul: shares each loaded weight row across 4 input vectors!
 * Cuts weight memory bandwidth by 4x for Conv0, Conv1, Conv2, BiLSTM W_ih, and Linear layers. */
static void q8_matmul_4t_i16_impl(const q8_mat_t *M,
                                  const int16_t *xq0, float sc0,
                                  const int16_t *xq1, float sc1,
                                  const int16_t *xq2, float sc2,
                                  const int16_t *xq3, float sc3,
                                  const float *bias,
                                  float *o0, float *o1, float *o2, float *o3) {
    const int rows = M->rows;
    const int cpad = M->cols_pad;
    for (int r = 0; r < rows; r++) {
        const int8_t *w = M->q + (size_t)r * (size_t)cpad;
        v128_t a0 = wasm_i32x4_splat(0);
        v128_t a1 = wasm_i32x4_splat(0);
        v128_t a2 = wasm_i32x4_splat(0);
        v128_t a3 = wasm_i32x4_splat(0);
        for (int c = 0; c < cpad; c += 16) {
            v128_t w8  = wasm_v128_load(w + c);
            v128_t wlo = wasm_i16x8_extend_low_i8x16(w8);
            v128_t whi = wasm_i16x8_extend_high_i8x16(w8);
            a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(wlo, wasm_v128_load(xq0 + c)));
            a0 = wasm_i32x4_add(a0, wasm_i32x4_dot_i16x8(whi, wasm_v128_load(xq0 + c + 8)));
            a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(wlo, wasm_v128_load(xq1 + c)));
            a1 = wasm_i32x4_add(a1, wasm_i32x4_dot_i16x8(whi, wasm_v128_load(xq1 + c + 8)));
            a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(wlo, wasm_v128_load(xq2 + c)));
            a2 = wasm_i32x4_add(a2, wasm_i32x4_dot_i16x8(whi, wasm_v128_load(xq2 + c + 8)));
            a3 = wasm_i32x4_add(a3, wasm_i32x4_dot_i16x8(wlo, wasm_v128_load(xq3 + c)));
            a3 = wasm_i32x4_add(a3, wasm_i32x4_dot_i16x8(whi, wasm_v128_load(xq3 + c + 8)));
        }
        float b  = bias ? bias[r] : 0.0f;
        float ws = M->scales[r];
        o0[r] = b + (float)hsum_i32x4(a0) * (ws * sc0);
        o1[r] = b + (float)hsum_i32x4(a1) * (ws * sc1);
        o2[r] = b + (float)hsum_i32x4(a2) * (ws * sc2);
        o3[r] = b + (float)hsum_i32x4(a3) * (ws * sc3);
    }
}

/* ============================================================================
 * Fast, <1e-6 accurate expf / sigmoid / tanh for BiLSTM cell loop
 * ============================================================================ */
static inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x >  88.0f) x = 88.0f;
    /* Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2 */
    const float inv_ln2 = 1.44269504088896341f;
    const float ln2_hi  = 0.693359375f;
    const float ln2_lo  = -2.12194440e-4f;
    float kf = floorf(x * inv_ln2 + 0.5f);
    int   ki = (int)kf;
    float r  = (x - kf * ln2_hi) - kf * ln2_lo;
    /* 5th-order Taylor polynomial for exp(r), max err < 3e-7 on [-0.35, 0.35] */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    /* Multiply by 2^ki via IEEE-754 exponent bits */
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(ki + 127) << 23;
    return p * s.f;
}

static inline float fast_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = fast_expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = fast_expf(x);
        return e / (1.0f + e);
    }
}

static inline float fast_tanh(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    float e2 = fast_expf(-2.0f * fabsf(x));
    float y  = (1.0f - e2) / (1.0f + e2);
    return (x >= 0.0f) ? y : -y;
}

/* ============================================================================
 * Layer building blocks (all time-major [T, C])
 * ============================================================================ */
static void compute_conv0_raw_range(const c2a_diar_model_t *m,
                                    const float *pcm,
                                    int t_begin, int t_end,
                                    float *out_conv0) {
    int16_t xq0[PYN3_CONV0_KPAD], xq1[PYN3_CONV0_KPAD], xq2[PYN3_CONV0_KPAD], xq3[PYN3_CONV0_KPAD];
    int t = t_begin;
    for (; t + 3 < t_end; t += 4) {
        float sc0 = quantize_act_i16(pcm + (size_t)(t + 0) * PYN3_CONV0_STRIDE, PYN3_CONV0_K, PYN3_CONV0_KPAD, xq0);
        float sc1 = quantize_act_i16(pcm + (size_t)(t + 1) * PYN3_CONV0_STRIDE, PYN3_CONV0_K, PYN3_CONV0_KPAD, xq1);
        float sc2 = quantize_act_i16(pcm + (size_t)(t + 2) * PYN3_CONV0_STRIDE, PYN3_CONV0_K, PYN3_CONV0_KPAD, xq2);
        float sc3 = quantize_act_i16(pcm + (size_t)(t + 3) * PYN3_CONV0_STRIDE, PYN3_CONV0_K, PYN3_CONV0_KPAD, xq3);
        q8_matmul_4t_i16_impl(&m->conv0_q8,
                              xq0, sc0, xq1, sc1, xq2, sc2, xq3, sc3, NULL,
                              out_conv0 + (size_t)(t + 0) * PYN3_CONV0_OUT,
                              out_conv0 + (size_t)(t + 1) * PYN3_CONV0_OUT,
                              out_conv0 + (size_t)(t + 2) * PYN3_CONV0_OUT,
                              out_conv0 + (size_t)(t + 3) * PYN3_CONV0_OUT);
    }
    for (; t < t_end; t++) {
        float x_sc = quantize_act_i16(pcm + (size_t)t * PYN3_CONV0_STRIDE, PYN3_CONV0_K, PYN3_CONV0_KPAD, xq0);
        q8_matvec_i16_impl(&m->conv0_q8, xq0, x_sc, NULL,
                           out_conv0 + (size_t)t * PYN3_CONV0_OUT, 0);
    }
}

static void inst_norm_lrelu_inplace(float *x, int T, int C,
                                    const float *w, const float *b) {
    if (T <= 0) return;
    const float inv_t = 1.0f / (float)T;
    for (int c = 0; c < C; c++) {
        double sum = 0.0;
        for (int t = 0; t < T; t++) sum += (double)x[(size_t)t * C + c];
        float mu = (float)(sum * inv_t);
        double vsum = 0.0;
        for (int t = 0; t < T; t++) {
            float d = x[(size_t)t * C + c] - mu;
            vsum += (double)(d * d);
        }
        float inv_std = 1.0f / sqrtf((float)(vsum * inv_t) + 1e-5f);
        float scale = w[c] * inv_std;
        float shift = b[c] - mu * scale;
        for (int t = 0; t < T; t++) {
            float y = x[(size_t)t * C + c] * scale + shift;
            x[(size_t)t * C + c] = (y > 0.0f) ? y : (0.01f * y);
        }
    }
}

static void maxpool3_tc(const float *in, int T_in, int C, float *out) {
    int T_out = T_in / 3;
    for (int t = 0; t < T_out; t++) {
        const float *r0 = in + (size_t)(3 * t) * C;
        const float *r1 = r0 + C;
        const float *r2 = r1 + C;
        float *dst = out + (size_t)t * C;
        for (int c = 0; c < C; c++) {
            float v = r0[c];
            if (r1[c] > v) v = r1[c];
            if (r2[c] > v) v = r2[c];
            dst[c] = v;
        }
    }
}

/* Core forward pass starting from precomputed conv0_raw[T0, 80] and waveform mean/var.
 * Runs the layers of pyannote segmentation 3.0 (MIT), read from its ONNX file:
 * https://huggingface.co/onnx-community/pyannote-segmentation-3.0 */
static int forward_from_conv0(c2a_diar_ctx_t *ctx,
                              const float *conv0_raw, int T0,
                              float wav_alpha, float wav_beta,
                              float *out_spk_probs, int max_frames) {
    const c2a_diar_model_t *m = ctx->m;
    int t0_pool = T0 / 3;
    if (t0_pool < 5) return 0;
    int t1      = t0_pool - 4;
    int t1_pool = t1 / 3;
    if (t1_pool < 5) return 0;
    int t2      = t1_pool - 4;
    int T       = t2 / 3;
    if (T <= 0) return 0;
    if (T > max_frames) T = max_frames;

    /* 1) Fold wav InstanceNorm + Abs + MaxPool(3) directly into buf_a[t0_pool, 80] */
    float *x0 = ctx->buf_a;
    float bias_fold[PYN3_CONV0_OUT];
    for (int c = 0; c < PYN3_CONV0_OUT; c++) bias_fold[c] = wav_beta * m->conv0_sum[c];

    for (int t = 0; t < t0_pool; t++) {
        const float *r0 = conv0_raw + (size_t)(3 * t) * PYN3_CONV0_OUT;
        const float *r1 = r0 + PYN3_CONV0_OUT;
        const float *r2 = r1 + PYN3_CONV0_OUT;
        float *dst = x0 + (size_t)t * PYN3_CONV0_OUT;
        for (int c = 0; c < PYN3_CONV0_OUT; c++) {
            float v0 = fabsf(wav_alpha * r0[c] + bias_fold[c]);
            float v1 = fabsf(wav_alpha * r1[c] + bias_fold[c]);
            float v2 = fabsf(wav_alpha * r2[c] + bias_fold[c]);
            float mx = v0 > v1 ? v0 : v1;
            if (v2 > mx) mx = v2;
            dst[c] = mx;
        }
    }
    inst_norm_lrelu_inplace(x0, t0_pool, PYN3_CONV0_OUT, m->norm0_w, m->norm0_b);

    /* 2) Conv1 (k=5, s=1) on contiguous time-major x0[t..t+4, 80] -> buf_b[t1, 60] */
    float *x1 = ctx->buf_b;
    int16_t xq[400], xq1[400], xq2[400], xq3[400];
    {
        int t = 0;
        for (; t + 3 < t1; t += 4) {
            float sc0 = quantize_act_i16(x0 + (size_t)(t + 0) * 80, PYN3_CONV1_COLS, PYN3_CONV1_COLS, xq);
            float sc1 = quantize_act_i16(x0 + (size_t)(t + 1) * 80, PYN3_CONV1_COLS, PYN3_CONV1_COLS, xq1);
            float sc2 = quantize_act_i16(x0 + (size_t)(t + 2) * 80, PYN3_CONV1_COLS, PYN3_CONV1_COLS, xq2);
            float sc3 = quantize_act_i16(x0 + (size_t)(t + 3) * 80, PYN3_CONV1_COLS, PYN3_CONV1_COLS, xq3);
            q8_matmul_4t_i16_impl(&m->conv1_w, xq, sc0, xq1, sc1, xq2, sc2, xq3, sc3, m->conv1_b,
                                  x1 + (size_t)(t + 0) * 60, x1 + (size_t)(t + 1) * 60,
                                  x1 + (size_t)(t + 2) * 60, x1 + (size_t)(t + 3) * 60);
        }
        for (; t < t1; t++) {
            float x_sc = quantize_act_i16(x0 + (size_t)t * 80, PYN3_CONV1_COLS, PYN3_CONV1_COLS, xq);
            q8_matvec_i16_impl(&m->conv1_w, xq, x_sc, m->conv1_b, x1 + (size_t)t * 60, 0);
        }
    }
    /* MaxPool(3) -> buf_a[t1_pool, 60] + IN + LReLU */
    maxpool3_tc(x1, t1, 60, x0);
    inst_norm_lrelu_inplace(x0, t1_pool, 60, m->norm1_w, m->norm1_b);

    /* 3) Conv2 (k=5, s=1) on contiguous time-major x0[t..t+4, 60] -> buf_b[t2, 60] */
    {
        int t = 0;
        for (; t + 3 < t2; t += 4) {
            float sc0 = quantize_act_i16(x0 + (size_t)(t + 0) * 60, PYN3_CONV2_COLS, PYN3_CONV2_CPAD, xq);
            float sc1 = quantize_act_i16(x0 + (size_t)(t + 1) * 60, PYN3_CONV2_COLS, PYN3_CONV2_CPAD, xq1);
            float sc2 = quantize_act_i16(x0 + (size_t)(t + 2) * 60, PYN3_CONV2_COLS, PYN3_CONV2_CPAD, xq2);
            float sc3 = quantize_act_i16(x0 + (size_t)(t + 3) * 60, PYN3_CONV2_COLS, PYN3_CONV2_CPAD, xq3);
            q8_matmul_4t_i16_impl(&m->conv2_w, xq, sc0, xq1, sc1, xq2, sc2, xq3, sc3, m->conv2_b,
                                  x1 + (size_t)(t + 0) * 60, x1 + (size_t)(t + 1) * 60,
                                  x1 + (size_t)(t + 2) * 60, x1 + (size_t)(t + 3) * 60);
        }
        for (; t < t2; t++) {
            float x_sc = quantize_act_i16(x0 + (size_t)t * 60, PYN3_CONV2_COLS, PYN3_CONV2_CPAD, xq);
            q8_matvec_i16_impl(&m->conv2_w, xq, x_sc, m->conv2_b, x1 + (size_t)t * 60, 0);
        }
    }
    /* MaxPool(3) -> buf_a[T, 60] + IN + LReLU */
    maxpool3_tc(x1, t2, 60, x0);
    inst_norm_lrelu_inplace(x0, T, 60, m->norm2_w, m->norm2_b);

    /* 4) 4x Bidirectional LSTM (hidden=128, ONNX IOFC gate order).
     * Ping-pong between cur_in and cur_out (buf_a / buf_b). */
    float *cur_in  = ctx->buf_a;
    float *cur_out = ctx->buf_b;
    float *xh      = ctx->buf_xh;

    for (int li = 0; li < PYN3_LSTM_LAYERS; li++) {
        int in_dim = (li == 0) ? 60 : 256;
        int in_pad = (li == 0) ? 64 : 256;

        for (int d = 0; d < 2; d++) {
            const q8_mat_t *W_ih = &m->lstm_ih[li][d];
            const q8_mat_t *W_hh = &m->lstm_hh[li][d];
            const float    *bias = m->lstm_b[li][d];

            /* Precompute W_ih * x[t] + bias 4 timesteps at a time (4x less weight bandwidth!) */
            {
                int t = 0;
                for (; t + 3 < T; t += 4) {
                    float sc0 = quantize_act_i16(cur_in + (size_t)(t + 0) * in_dim, in_dim, in_pad, xq);
                    float sc1 = quantize_act_i16(cur_in + (size_t)(t + 1) * in_dim, in_dim, in_pad, xq1);
                    float sc2 = quantize_act_i16(cur_in + (size_t)(t + 2) * in_dim, in_dim, in_pad, xq2);
                    float sc3 = quantize_act_i16(cur_in + (size_t)(t + 3) * in_dim, in_dim, in_pad, xq3);
                    q8_matmul_4t_i16_impl(W_ih, xq, sc0, xq1, sc1, xq2, sc2, xq3, sc3, bias,
                                          xh + (size_t)(t + 0) * PYN3_LSTM_GATES,
                                          xh + (size_t)(t + 1) * PYN3_LSTM_GATES,
                                          xh + (size_t)(t + 2) * PYN3_LSTM_GATES,
                                          xh + (size_t)(t + 3) * PYN3_LSTM_GATES);
                }
                for (; t < T; t++) {
                    float x_sc = quantize_act_i16(cur_in + (size_t)t * in_dim, in_dim, in_pad, xq);
                    q8_matvec_i16_impl(W_ih, xq, x_sc, bias, xh + (size_t)t * PYN3_LSTM_GATES, 0);
                }
            }

            float ht[PYN3_LSTM_H];
            float ct[PYN3_LSTM_H];
            memset(ht, 0, sizeof(ht));
            memset(ct, 0, sizeof(ct));

            const int off = (d == 0) ? 0 : PYN3_LSTM_H;
            for (int step = 0; step < T; step++) {
                int t = (d == 0) ? step : (T - 1 - step);
                float *g = xh + (size_t)t * PYN3_LSTM_GATES;
                if (step > 0) {
                    float h_sc = quantize_act_i16(ht, PYN3_LSTM_H, PYN3_LSTM_H, xq);
                    q8_matvec_i16_impl(W_hh, xq, h_sc, NULL, g, 1);
                }
                float *dst = cur_out + (size_t)t * 256 + off;
                for (int k = 0; k < PYN3_LSTM_H; k++) {
                    float gi = fast_sigmoid(g[k]);
                    float go = fast_sigmoid(g[k + 128]);
                    float gf = fast_sigmoid(g[k + 256]);
                    float gc = fast_tanh(g[k + 384]);
                    float c_new = gf * ct[k] + gi * gc;
                    float h_new = go * fast_tanh(c_new);
                    ct[k]  = c_new;
                    ht[k]  = h_new;
                    dst[k] = h_new;
                }
            }
        }
        /* Swap ping-pong buffers */
        float *tmp = cur_in;
        cur_in  = cur_out;
        cur_out = tmp;
    }

    /* 5) 3x Linear (256 -> 128 -> 128 -> 7) + LogSoftmax + Powerset -> [s0, s1, s2] */
    float h0[PYN3_LIN0_OUT];
    float h1[PYN3_LIN1_OUT];
    float lg[PYN3_NUM_CLASSES];
    float pr[PYN3_NUM_CLASSES];

    for (int t = 0; t < T; t++) {
        float sc0 = quantize_act_i16(cur_in + (size_t)t * 256, 256, 256, xq);
        q8_matvec_i16_impl(&m->lin0_w, xq, sc0, m->lin0_b, h0, 0);
        for (int k = 0; k < PYN3_LIN0_OUT; k++) if (h0[k] < 0.0f) h0[k] *= 0.01f;

        float sc1 = quantize_act_i16(h0, 128, 128, xq);
        q8_matvec_i16_impl(&m->lin1_w, xq, sc1, m->lin1_b, h1, 0);
        for (int k = 0; k < PYN3_LIN1_OUT; k++) if (h1[k] < 0.0f) h1[k] *= 0.01f;

        float sc2 = quantize_act_i16(h1, 128, 128, xq);
        q8_matvec_i16_impl(&m->cls_w, xq, sc2, m->cls_b, lg, 0);

        float mx = lg[0];
        for (int k = 1; k < PYN3_NUM_CLASSES; k++) if (lg[k] > mx) mx = lg[k];
        float sum = 0.0f;
        for (int k = 0; k < PYN3_NUM_CLASSES; k++) {
            pr[k] = fast_expf(lg[k] - mx);
            sum += pr[k];
        }
        float inv_s = 1.0f / sum;
        for (int k = 0; k < PYN3_NUM_CLASSES; k++) {
            pr[k] *= inv_s;
        }
        {
            /* Powerset: 0=none, 1=s0, 2=s1, 3=s2, 4=s0+s1, 5=s0+s2, 6=s1+s2 */
            float *sp = out_spk_probs + (size_t)t * 3;
            sp[0] = pr[1] + pr[4] + pr[5];
            sp[1] = pr[2] + pr[4] + pr[6];
            sp[2] = pr[3] + pr[5] + pr[6];
        }
    }
    return T;
}

static int forward_pcm(c2a_diar_ctx_t *ctx,
                       const float *pcm, int n_samples,
                       float *out_spk_probs, int max_frames) {
    if (n_samples < 2000) return -1;
    if (ensure_scratch(ctx, n_samples, 1) != 0) return -1;

    double sum = 0.0;
    for (int i = 0; i < n_samples; i++) sum += (double)pcm[i];
    double mu = sum / (double)n_samples;
    double vsum = 0.0;
    for (int i = 0; i < n_samples; i++) {
        double d = (double)pcm[i] - mu;
        vsum += d * d;
    }
    float alpha = ctx->m->wav_norm_w[0] / sqrtf((float)(vsum / (double)n_samples) + 1e-5f);
    float beta  = ctx->m->wav_norm_b[0] - alpha * (float)mu;

    int T0 = (n_samples - PYN3_CONV0_K) / PYN3_CONV0_STRIDE + 1;
    compute_conv0_raw_range(ctx->m, pcm, 0, T0, ctx->buf_conv0);
    return forward_from_conv0(ctx, ctx->buf_conv0, T0, alpha, beta,
                              out_spk_probs, max_frames);
}

/* ============================================================================
 * Speaker-change extraction from [T, 3] speaker activity probabilities
 * ============================================================================ */
typedef struct {
    double t_start;
    double t_end;
    int    spk;
    float  conf;
} diar_run_t;

typedef struct {
    double t_cut;
    float  conf;
} diar_change_t;

static int extract_changes_from_spk(const float *spk, int T, double t0_sec,
                                    float thresh, double min_dur_s,
                                    diar_change_t *out_changes, int max_changes) {
    if (T < 3 || max_changes <= 0) return 0;
    const double dt    = (double)C2A_DIAR_STEP_SAMPLES / (double)C2A_DIAR_SR;
    const double off_s = (double)C2A_DIAR_OFFSET_SAMPLES / (double)C2A_DIAR_SR;

    int8_t dom[1024];
    int8_t dom_s[1024];
    if (T > 1024) T = 1024;

    for (int i = 0; i < T; i++) {
        const float *p = spk + i * 3;
        int best = 0;
        float mp = p[0];
        if (p[1] > mp) { mp = p[1]; best = 1; }
        if (p[2] > mp) { mp = p[2]; best = 2; }
        dom[i] = (mp >= thresh) ? (int8_t)best : (int8_t)-1;
    }
    memcpy(dom_s, dom, (size_t)T);
    for (int i = 1; i < T - 1; i++) {
        if (dom[i - 1] == dom[i + 1] && dom[i] != dom[i - 1]) {
            dom_s[i] = dom[i - 1];
        }
    }

    diar_run_t runs[128];
    int n_runs = 0;
    int i = 0;
    while (i < T) {
        int s = dom_s[i];
        int j = i + 1;
        while (j < T && dom_s[j] == s) j++;
        if (s >= 0 && n_runs < 128) {
            double ts = t0_sec + off_s + (double)i * dt;
            double te = t0_sec + off_s + (double)j * dt;
            if (te - ts >= min_dur_s) {
                float csum = 0.0f;
                for (int k = i; k < j; k++) csum += spk[k * 3 + s];
                float conf = csum / (float)(j - i);
                if (n_runs > 0 && runs[n_runs - 1].spk == s &&
                    (ts - runs[n_runs - 1].t_end) < 0.45) {
                    double d1 = runs[n_runs - 1].t_end - runs[n_runs - 1].t_start;
                    double d2 = te - ts;
                    runs[n_runs - 1].conf = (float)((runs[n_runs - 1].conf * d1 + conf * d2) /
                                                    (d1 + d2 + 1e-9));
                    runs[n_runs - 1].t_end = te;
                } else {
                    runs[n_runs].t_start = ts;
                    runs[n_runs].t_end   = te;
                    runs[n_runs].spk     = s;
                    runs[n_runs].conf    = conf;
                    n_runs++;
                }
            }
        }
        i = j;
    }

    int n_ch = 0;
    for (int k = 0; k + 1 < n_runs && n_ch < max_changes; k++) {
        const diar_run_t *a = &runs[k];
        const diar_run_t *b = &runs[k + 1];
        if (a->spk != b->spk) {
            double gap = b->t_start - a->t_end;
            double tc  = (gap >= 0.0) ? (0.5 * (a->t_end + b->t_start)) : b->t_start;
            out_changes[n_ch].t_cut = tc;
            out_changes[n_ch].conf  = a->conf < b->conf ? a->conf : b->conf;
            n_ch++;
        }
    }
    return n_ch;
}

/* ============================================================================
 * Batch / Look-Ahead Speaker Cut Extractor (10s overlapping windows, 5s hop)
 * ============================================================================ */
static float local_rms_win(const float *pcm, int n_samples, int center, int half_w) {
    int s0 = center - half_w;
    int s1 = center + half_w;
    if (s0 < 0) s0 = 0;
    if (s1 > n_samples) s1 = n_samples;
    if (s1 <= s0) return 0.0f;
    double e = 0.0;
    for (int i = s0; i < s1; i++) {
        double v = (double)pcm[i];
        e += v * v;
    }
    return (float)sqrt(e / (double)(s1 - s0));
}

/* Snap a Pyannote speaker-change cut away from active speech onto the nearest
 * low-energy silence valley within +-0.42 s so words at speaker handoffs are
 * never sawed in half and dropped by ASR. Uses a 140 ms RMS window so intra-word
 * stop-consonant closures (e.g. 50-80 ms Japanese sokuon っ) are not mistaken for
 * inter-utterance silence. Cuts already in silence stay untouched. */
static int snap_cut_to_valley(const float *pcm, int n_samples, int cut_smp) {
    if (!pcm || n_samples <= 0) return cut_smp;
    const int half_w = 1120; /* 140 ms RMS window (+/-70 ms) — ignores <=80 ms sokuon closures */
    const int step   = 320;  /* 20 ms stride */
    float r_cut = local_rms_win(pcm, n_samples, cut_smp, half_w);
    if (r_cut < 0.012f) return cut_smp;

    int ref_lo = cut_smp - 24000;
    int ref_hi = cut_smp + 24000;
    if (ref_lo < 0) ref_lo = 0;
    if (ref_hi > n_samples) ref_hi = n_samples;
    float r_ref = r_cut;
    for (int p = ref_lo + half_w; p + half_w <= ref_hi; p += 1600) {
        float r = local_rms_win(pcm, n_samples, p, half_w);
        if (r > r_ref) r_ref = r;
    }
    if (r_ref < 0.015f || r_cut < 0.14f * r_ref) return cut_smp;

    int lo = cut_smp - 6720; /* +-0.42 s */
    int hi = cut_smp + 6720;
    if (lo < half_w) lo = half_w;
    if (hi > n_samples - half_w) hi = n_samples - half_w;

    int best_p = cut_smp;
    float best_score = 1e30f;
    float best_r = r_cut;
    for (int p = lo; p <= hi; p += step) {
        float r = local_rms_win(pcm, n_samples, p, half_w);
        if (r >= 0.35f * r_cut) continue;
        if (r > 0.025f && r > 0.20f * r_ref) continue;
        float dist_s = fabsf((float)(p - cut_smp)) / (float)C2A_DIAR_SR;
        float sc = (r / (r_ref + 1e-6f)) + 0.22f * dist_s;
        if (sc < best_score) {
            best_score = sc;
            best_p = p;
            best_r = r;
        }
    }
    if (best_p != cut_smp && best_r < 0.35f * r_cut) {
        return best_p;
    }
    return cut_smp;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int c2a_diar_find_cuts_pcm(c2a_diar_ctx_t *ctx,
                           const float *pcm, int n_samples,
                           int *out_cut_samples, int max_cuts) {
    if (!ctx || !ctx->m || !pcm || n_samples < 4000 || !out_cut_samples || max_cuts <= 0) {
        return 0;
    }
    const int win_n = 10 * C2A_DIAR_SR;
    const int hop_n = 5  * C2A_DIAR_SR;
    const double dur = (double)n_samples / (double)C2A_DIAR_SR;

    int starts[128];
    int n_starts = 0;
    if (n_samples <= win_n) {
        starts[n_starts++] = 0;
    } else {
        for (int s0 = 0; s0 <= n_samples - win_n && n_starts < 127; s0 += hop_n) {
            starts[n_starts++] = s0;
        }
        if (starts[n_starts - 1] + win_n < n_samples && n_starts < 128) {
            starts[n_starts++] = n_samples - win_n;
        }
    }

    float spk_buf[640 * 3];
    double raw_cuts[256];
    int n_raw = 0;

    for (int idx = 0; idx < n_starts; idx++) {
        int s0   = starts[idx];
        int clen = n_samples - s0;
        if (clen > win_n) clen = win_n;
        double t0 = (double)s0 / (double)C2A_DIAR_SR;
        double t1 = (double)(s0 + clen) / (double)C2A_DIAR_SR;

        int T = forward_pcm(ctx, pcm + s0, clen, spk_buf, 640);
        if (T <= 0) continue;

        diar_change_t ch[32];
        int nch = extract_changes_from_spk(spk_buf, T, t0, 0.5f, 0.25, ch, 32);

        double lo = (idx == 0) ? t0 : (t0 + 1.5);
        double hi = (idx == n_starts - 1) ? dur : (t1 - 1.5);
        for (int k = 0; k < nch; k++) {
            if (ch[k].t_cut >= lo && ch[k].t_cut <= hi && n_raw < 256) {
                raw_cuts[n_raw++] = ch[k].t_cut;
            }
        }
    }

    if (n_raw == 0) return 0;
    qsort(raw_cuts, (size_t)n_raw, sizeof(double), cmp_double_asc);

    /* Deduplicate cuts within 0.45s (same cut seen in overlapping chunks) */
    double dedup[256];
    int n_dedup = 0;
    for (int i = 0; i < n_raw; i++) {
        if (n_dedup > 0 && fabs(raw_cuts[i] - dedup[n_dedup - 1]) < 0.45) {
            dedup[n_dedup - 1] = 0.5 * (dedup[n_dedup - 1] + raw_cuts[i]);
        } else {
            dedup[n_dedup++] = raw_cuts[i];
        }
    }

    int out_n = 0;
    for (int i = 0; i < n_dedup && out_n < max_cuts; i++) {
        int smp = (int)(dedup[i] * (double)C2A_DIAR_SR + 0.5);
        if (smp < 0) smp = 0;
        if (smp > n_samples) smp = n_samples;
        smp = snap_cut_to_valley(pcm, n_samples, smp);
        if (out_n > 0 && smp <= out_cut_samples[out_n - 1] + 5600) {
            continue;
        }
        out_cut_samples[out_n++] = smp;
    }
    return out_n;
}

/* ============================================================================
 * Streaming Live Speaker-Change Detector (4s ring + bit-exact Conv0 cache)
 * ============================================================================ */
/* `shift` samples leave the ring: a multiple of the stride, so that the cached Conv0 rows still fit. */
static void drop_oldest(c2a_diar_ctx_t *ctx, int shift) {
    ctx->ring_len -= shift;
    ctx->ring_start_abs += (uint64_t)shift;
    memmove(ctx->ring_pcm, ctx->ring_pcm + shift, (size_t)ctx->ring_len * sizeof(float));
    const int rows = shift / PYN3_CONV0_STRIDE;
    ctx->ring_conv0_valid = (ctx->ring_conv0_valid > rows) ? ctx->ring_conv0_valid - rows : 0;
    memmove(ctx->ring_conv0, ctx->ring_conv0 + (size_t)rows * PYN3_CONV0_OUT,
            (size_t)ctx->ring_conv0_valid * PYN3_CONV0_OUT * sizeof(float));
}

int c2a_diar_stream_push(c2a_diar_ctx_t *ctx,
                         const float *pcm, int n_samples,
                         uint64_t abs_start_sample,
                         int active_speech,
                         uint64_t utt_start_sample,
                         int utt_len_samples,
                         uint64_t *out_cut_abs_sample) {
    if (!ctx || !pcm || n_samples <= 0 || n_samples > LIVE_RING_CAP - LIVE_WIN_SAMPLES) return 0;
    if (ensure_live_ring(ctx) != 0) return 0;

    /* Reset ring if stream jumped non-contiguously */
    if (!ctx->has_ring_start ||
        abs_start_sample != ctx->ring_start_abs + (uint64_t)ctx->ring_len) {
        ctx->ring_start_abs   = abs_start_sample;
        ctx->ring_len         = 0;
        ctx->ring_conv0_valid = 0;
        ctx->has_ring_start   = 1;
        ctx->next_eval_abs    = abs_start_sample + (uint64_t)LIVE_MIN_BUF;
        ctx->has_pending      = 0;
    }

    if (ctx->ring_len + n_samples > LIVE_RING_CAP) {
        const int over = ctx->ring_len + n_samples - LIVE_WIN_SAMPLES;
        drop_oldest(ctx, ((over + PYN3_CONV0_STRIDE - 1) / PYN3_CONV0_STRIDE) * PYN3_CONV0_STRIDE);
    }
    memcpy(ctx->ring_pcm + ctx->ring_len, pcm, (size_t)n_samples * sizeof(float));
    ctx->ring_len += n_samples;

    uint64_t abs_end = ctx->ring_start_abs + (uint64_t)ctx->ring_len;
    if (!active_speech) {
        ctx->has_pending = 0;
        return 0;
    }
    if (ctx->ring_len < LIVE_MIN_BUF || utt_len_samples < LIVE_MIN_UTT_SAMP) {
        return 0;
    }
    if (abs_end < ctx->next_eval_abs) {
        return 0;
    }
    /* Schedule next hop */
    ctx->next_eval_abs = abs_end + (uint64_t)LIVE_HOP_SAMPLES;

    if (ctx->ring_len > LIVE_WIN_SAMPLES)
        drop_oldest(ctx, ((ctx->ring_len - LIVE_WIN_SAMPLES) / PYN3_CONV0_STRIDE) * PYN3_CONV0_STRIDE);

    if (ensure_scratch(ctx, ctx->ring_len, 0) != 0) return 0;

    /* Compute ONLY newly arrived Conv0_raw positions (bit-exact cache!) */
    int T0 = (ctx->ring_len - PYN3_CONV0_K) / PYN3_CONV0_STRIDE + 1;
    if (T0 > ctx->ring_conv0_valid) {
        compute_conv0_raw_range(ctx->m, ctx->ring_pcm,
                                ctx->ring_conv0_valid, T0, ctx->ring_conv0);
        ctx->ring_conv0_valid = T0;
    }

    /* Waveform InstanceNorm over active ring window */
    double sum = 0.0;
    for (int i = 0; i < ctx->ring_len; i++) sum += (double)ctx->ring_pcm[i];
    double mu = sum / (double)ctx->ring_len;
    double vsum = 0.0;
    for (int i = 0; i < ctx->ring_len; i++) {
        double d = (double)ctx->ring_pcm[i] - mu;
        vsum += d * d;
    }
    float alpha = ctx->m->wav_norm_w[0] / sqrtf((float)(vsum / (double)ctx->ring_len) + 1e-5f);
    float beta  = ctx->m->wav_norm_b[0] - alpha * (float)mu;

    float spk_buf[300 * 3];
    int T = forward_from_conv0(ctx, ctx->ring_conv0, T0, alpha, beta, spk_buf, 300);
    if (T <= 0) return 0;

    double t0_sec  = (double)ctx->ring_start_abs / (double)C2A_DIAR_SR;
    double now_sec = (double)abs_end / (double)C2A_DIAR_SR;
    double utt_s0  = (double)utt_start_sample / (double)C2A_DIAR_SR;

    diar_change_t ch[24];
    int nch = extract_changes_from_spk(spk_buf, T, t0_sec, 0.5f, 0.35, ch, 24);

    /* Pick most recent high-confidence switch inside current utterance */
    int best_idx = -1;
    for (int k = 0; k < nch; k++) {
        if (ch[k].t_cut > ctx->last_fired_sec + 0.55 &&
            ch[k].t_cut > utt_s0 + 0.25 &&
            ch[k].t_cut <= now_sec - 0.30 &&
            ch[k].conf >= 0.72f) {
            best_idx = k;
        }
    }

    if (best_idx >= 0) {
        double tc = ch[best_idx].t_cut;
        if (ctx->has_pending && fabs(tc - ctx->pending_cut_sec) < 0.35) {
            /* Confirmed across 2 consecutive hops! Snap off active speech onto quiet valley. */
            uint64_t cut_smp = (uint64_t)(tc * (double)C2A_DIAR_SR + 0.5);
            if (cut_smp >= ctx->ring_start_abs &&
                cut_smp <= ctx->ring_start_abs + (uint64_t)ctx->ring_len) {
                int rel = (int)(cut_smp - ctx->ring_start_abs);
                int snapped = snap_cut_to_valley(ctx->ring_pcm, ctx->ring_len, rel);
                cut_smp = ctx->ring_start_abs + (uint64_t)snapped;
            }
            ctx->last_fired_sec = (double)cut_smp / (double)C2A_DIAR_SR;
            ctx->has_pending    = 0;
            if (cut_smp > utt_start_sample + 3500u &&
                cut_smp < utt_start_sample + (uint64_t)utt_len_samples) {
                if (out_cut_abs_sample) *out_cut_abs_sample = cut_smp;
                return 1;
            }
        } else {
            ctx->has_pending     = 1;
            ctx->pending_cut_sec = tc;
        }
    } else {
        ctx->has_pending = 0;
    }
    return 0;
}
