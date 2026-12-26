#include "q3a_vad.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Exact 16 kHz Silero VAD v5 tensor sizes (309,633 float32 = 1,238,532 B + 8 B header) */
#define SV5_STFT_N    (258u * 256u)
#define SV5_E0_W      (128u * 129u * 3u)
#define SV5_E0_B      128u
#define SV5_E1_W      (64u * 128u * 3u)
#define SV5_E1_B      64u
#define SV5_E2_W      (64u * 64u * 3u)
#define SV5_E2_B      64u
#define SV5_E3_W      (128u * 64u * 3u)
#define SV5_E3_B      128u
#define SV5_RNN_IH    (512u * 128u)
#define SV5_RNN_HH    (512u * 128u)
#define SV5_RNN_B     512u
#define SV5_OUT_W     128u
#define SV5_OUT_B     1u

#define SV5_TOTAL_FLOATS (SV5_STFT_N + SV5_E0_W + SV5_E0_B + SV5_E1_W + SV5_E1_B + \
                          SV5_E2_W + SV5_E2_B + SV5_E3_W + SV5_E3_B + \
                          SV5_RNN_IH + SV5_RNN_HH + SV5_RNN_B + SV5_RNN_B + \
                          SV5_OUT_W + SV5_OUT_B)

struct q3a_vad_model {
    float *buf;
    const float *stft_w;   /* [258, 256] */
    const float *e0_w;     /* [128, 129, 3] */
    const float *e0_b;     /* [128] */
    const float *e1_w;     /* [64, 128, 3] */
    const float *e1_b;     /* [64] */
    const float *e2_w;     /* [64, 64, 3] */
    const float *e2_b;     /* [64] */
    const float *e3_w;     /* [128, 64, 3] */
    const float *e3_b;     /* [128] */
    const float *rnn_w_ih; /* [512, 128] */
    const float *rnn_w_hh; /* [512, 128] */
    const float *rnn_b_ih; /* [512] */
    const float *rnn_b_hh; /* [512] */
    const float *out_w;    /* [128] */
    const float *out_b;    /* [1] */
};

static q3a_vad_model *q3a_vad_model_init_from_floats(float *buf) {
    q3a_vad_model *m = (q3a_vad_model *)calloc(1, sizeof(*m));
    if (!m) {
        free(buf);
        return NULL;
    }
    m->buf = buf;

    const float *p = buf;
    m->stft_w   = p; p += SV5_STFT_N;
    m->e0_w     = p; p += SV5_E0_W;
    m->e0_b     = p; p += SV5_E0_B;
    m->e1_w     = p; p += SV5_E1_W;
    m->e1_b     = p; p += SV5_E1_B;
    m->e2_w     = p; p += SV5_E2_W;
    m->e2_b     = p; p += SV5_E2_B;
    m->e3_w     = p; p += SV5_E3_W;
    m->e3_b     = p; p += SV5_E3_B;
    m->rnn_w_ih = p; p += SV5_RNN_IH;
    m->rnn_w_hh = p; p += SV5_RNN_HH;
    m->rnn_b_ih = p; p += SV5_RNN_B;
    m->rnn_b_hh = p; p += SV5_RNN_B;
    m->out_w    = p; p += SV5_OUT_W;
    m->out_b    = p; p += SV5_OUT_B;
    return m;
}

q3a_vad_model *q3a_vad_model_load_mem(const uint8_t *data, size_t len) {
    const size_t need_bytes = 8u + (size_t)SV5_TOTAL_FLOATS * sizeof(float);
    if (!data || len < need_bytes) return NULL;

    uint32_t ver = (uint32_t)data[4] | ((uint32_t)data[5] << 8) |
                   ((uint32_t)data[6] << 16) | ((uint32_t)data[7] << 24);
    if (memcmp(data, "SV5F", 4) != 0 || ver != 1u) {
        return NULL;
    }

    float *buf = (float *)malloc((size_t)SV5_TOTAL_FLOATS * sizeof(float));
    if (!buf) return NULL;
    memcpy(buf, data + 8u, (size_t)SV5_TOTAL_FLOATS * sizeof(float));
    return q3a_vad_model_init_from_floats(buf);
}

void q3a_vad_model_free(q3a_vad_model *m) {
    if (!m) return;
    free(m->buf);
    free(m);
}

void q3a_vad_state_reset(q3a_vad_state *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

static inline float dot_f32(const float *a, const float *b, size_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i]     * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* Conv1D (k=3, pad=1, stride=S) + ReLU.
 * Input layout:  in[c_in][t_in]  (C_in x T_in)
 * Weight layout: w[c_out][c_in][3]
 * Output layout: out[c_out][t_out] */
static void conv1d_k3_p1_relu(const float *in, int C_in, int T_in,
                              const float *w, const float *b,
                              int C_out, int stride,
                              float *out, int T_out) {
    for (int oc = 0; oc < C_out; oc++) {
        const float *w_oc = w + (size_t)oc * (size_t)C_in * 3u;
        float bias = b[oc];
        float *o_oc = out + (size_t)oc * (size_t)T_out;
        for (int ot = 0; ot < T_out; ot++) {
            int it0 = ot * stride - 1;
            float acc = bias;
            if (it0 >= 0 && it0 + 2 < T_in) {
                for (int ic = 0; ic < C_in; ic++) {
                    const float *x = in + (size_t)ic * (size_t)T_in + it0;
                    const float *wk = w_oc + (size_t)ic * 3u;
                    acc += x[0] * wk[0] + x[1] * wk[1] + x[2] * wk[2];
                }
            } else {
                for (int ic = 0; ic < C_in; ic++) {
                    const float *x = in + (size_t)ic * (size_t)T_in;
                    const float *wk = w_oc + (size_t)ic * 3u;
                    if (it0     >= 0 && it0     < T_in) acc += x[it0]     * wk[0];
                    if (it0 + 1 >= 0 && it0 + 1 < T_in) acc += x[it0 + 1] * wk[1];
                    if (it0 + 2 >= 0 && it0 + 2 < T_in) acc += x[it0 + 2] * wk[2];
                }
            }
            o_oc[ot] = (acc > 0.0f) ? acc : 0.0f;
        }
    }
}

/* Runs the layers of Silero VAD v5 (MIT), read from its ONNX file:
 * https://github.com/snakers4/silero-vad */
float q3a_vad_step(const q3a_vad_model *m, q3a_vad_state *st, const float pcm512[Q3A_VAD_FRAME_SAMPLES]) {
    if (!m || !st || !pcm512) return 0.0f;

    /* 1. Concat [ctx(64), pcm512(512)] -> 576 samples, then reflect-pad right by 64 -> 640 samples.
     *    ONNX Pad(mode="reflect", pads=[0, 0, 0, 64]) on length L=576:
     *    x_pad[576 + k] = x[576 - 2 - k] = x[574 - k] for k = 0..63. */
    float x_pad[640];
    memcpy(x_pad, st->ctx, Q3A_VAD_CTX_SAMPLES * sizeof(float));
    memcpy(x_pad + Q3A_VAD_CTX_SAMPLES, pcm512, Q3A_VAD_FRAME_SAMPLES * sizeof(float));
    for (int k = 0; k < 64; k++) {
        x_pad[576 + k] = x_pad[574 - k];
    }

    /* Update 64-sample context for next frame (tail of pcm512) */
    memcpy(st->ctx, pcm512 + (Q3A_VAD_FRAME_SAMPLES - Q3A_VAD_CTX_SAMPLES),
           Q3A_VAD_CTX_SAMPLES * sizeof(float));

    /* 2. STFT magnitude: Conv1D(258 x 1 x 256, stride=128) on 640 -> [258, 4] -> mag[129, 4] */
    float spec[129 * 4];
    for (int bin = 0; bin < 129; bin++) {
        const float *w_re = m->stft_w + (size_t)bin * 256u;
        const float *w_im = m->stft_w + (size_t)(bin + 129) * 256u;
        float *sp = spec + (size_t)bin * 4u;
        for (int t = 0; t < 4; t++) {
            const float *win = x_pad + (size_t)t * 128u;
            float re = dot_f32(win, w_re, 256u);
            float im = dot_f32(win, w_im, 256u);
            sp[t] = sqrtf(re * re + im * im);
        }
    }

    /* 3. 4-layer Conv1D encoder -> [128, 1] */
    float b0[128 * 4];
    float b1[64 * 2];
    float b2[64 * 1];
    float b3[128 * 1];

    conv1d_k3_p1_relu(spec, 129, 4, m->e0_w, m->e0_b, 128, 1, b0, 4);
    conv1d_k3_p1_relu(b0,   128, 4, m->e1_w, m->e1_b,  64, 2, b1, 2);
    conv1d_k3_p1_relu(b1,    64, 2, m->e2_w, m->e2_b,  64, 2, b2, 1);
    conv1d_k3_p1_relu(b2,    64, 1, m->e3_w, m->e3_b, 128, 1, b3, 1);

    /* 4. Single-step LSTMCell (128 -> 128): gates = [i(0..127), f(128..255), g(256..383), o(384..511)] */
    float gates[512];
    for (int r = 0; r < 512; r++) {
        float g = m->rnn_b_ih[r] + m->rnn_b_hh[r]
                + dot_f32(m->rnn_w_ih + (size_t)r * 128u, b3,    128u)
                + dot_f32(m->rnn_w_hh + (size_t)r * 128u, st->h, 128u);
        gates[r] = g;
    }

    for (int d = 0; d < 128; d++) {
        float ig = sigmoid_f32(gates[d]);
        float fg = sigmoid_f32(gates[128 + d]);
        float gg = tanhf(gates[256 + d]);
        float og = sigmoid_f32(gates[384 + d]);
        float cn = fg * st->c[d] + ig * gg;
        float hn = og * tanhf(cn);
        st->c[d] = cn;
        st->h[d] = hn;
    }

    /* 5. Output head: sigmoid(dot(out_w, ReLU(h)) + out_b) */
    float logit = m->out_b[0];
    for (int d = 0; d < 128; d++) {
        float hv = st->h[d];
        if (hv > 0.0f) logit += m->out_w[d] * hv;
    }
    return sigmoid_f32(logit);
}
