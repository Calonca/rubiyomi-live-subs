/*
 * Fast OpenMP C quantizer for asr-web-v1 Q4F and Q8F blocks.
 *
 * Exact WGSL-fast block formats (100% 32-bit aligned):
 *   - Q4F (144 bytes / 256 weights = 4.5 bpw):
 *       bytes   0..7  : uint16_t d[4]   (IEEE-754 float16 scale per 64-weight sub-block)
 *       bytes   8..15 : uint16_t m[4]   (IEEE-754 float16 min   per 64-weight sub-block)
 *       bytes  16..143: uint32_t qs[32] (8 x 4-bit unsigned nibbles per u32)
 *       Linear WGSL nibble order:
 *         for i in 0..255:
 *           sb = i >> 6
 *           q  = (qs[i >> 3] >> ((i & 7) * 4)) & 0xFu
 *           w  = fp16(d[sb]) * (float)q + fp16(m[sb])
 *
 *   - Q8F (272 bytes / 256 weights = 8.5 bpw):
 *       bytes   0..15 : uint16_t d[8]   (IEEE-754 float16 scale per 32-weight sub-block)
 *       bytes  16..271: int8_t   qs[256] (q in -127..127)
 *       for i in 0..255:
 *           sb = i >> 5
 *           w  = fp16(d[sb]) * (float)qs[i]
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    uint16_t d[4];
    uint16_t m[4];
    uint32_t qs[32];
} web_blk_q4f_t;

typedef struct {
    uint16_t d[8];
    int8_t   qs[256];
} web_blk_q8f_t;

_Static_assert(sizeof(web_blk_q4f_t) == 144, "web_blk_q4f_t must be 144 bytes");
_Static_assert(sizeof(web_blk_q8f_t) == 272, "web_blk_q8f_t must be 272 bytes");

/* Exact IEEE-754 binary16 <-> binary32 (round-to-nearest-even, matches numpy.float16) */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                e--;
            }
            m &= 0x3FFu;
            f = s | (e << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static inline uint16_t fp32_to_fp16_rne(float x) {
    uint32_t f;
    memcpy(&f, &x, 4);
    uint32_t s = (f >> 16) & 0x8000u;
    int32_t  e = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = f & 0x7FFFFFu;

    if (((f >> 23) & 0xFFu) == 0xFFu) {
        /* Inf or NaN */
        if (m != 0u) return (uint16_t)(s | 0x7E00u | (m >> 13));
        return (uint16_t)(s | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t mant  = m >> shift;
        uint32_t rem   = m & ((1u << shift) - 1u);
        uint32_t half  = 1u << (shift - 1u);
        if (rem > half || (rem == half && (mant & 1u))) mant++;
        return (uint16_t)(s | mant);
    }
    if (e >= 31) {
        /* Clamp finite overflow to max finite FP16 (65504.0) for quantization scales */
        return (uint16_t)(s | 0x7BFFu);
    }
    uint32_t mant = m >> 13;
    uint32_t rem  = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
        mant++;
        if (mant >= 0x400u) {
            mant = 0u;
            e++;
            if (e >= 31) return (uint16_t)(s | 0x7BFFu);
        }
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | mant);
}

/*
 * Quantize [N, K] float32 -> Q4F (144 B per 256 weights).
 * Tries several spans, improves each by least squares and keeps the one with the smallest error,
 * counted with the float16 scales as they are stored.
 */
void quant_q4f_f32(
    const float *src,
    uint8_t     *dst_bytes,
    int64_t      N,
    int64_t      K,
    double      *se_out,
    double      *ss_out)
{
    static const float k_ratios[7] = { 1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 0.64f };
    const int64_t nb = K / 256;
    web_blk_q4f_t *dst = (web_blk_q4f_t *)dst_bytes;

    double se_tot = 0.0;
    double ss_tot = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:se_tot,ss_tot)
    for (int64_t r = 0; r < N; r++) {
        const float *row = src + r * K;
        web_blk_q4f_t *out_row = dst + r * nb;

        for (int64_t b = 0; b < nb; b++) {
            const float *x = row + b * 256;
            for (int sb = 0; sb < 4; sb++) {
                const float *xg = x + sb * 64;
                float mn = xg[0], mx = xg[0], sum_x = 0.0f;
                for (int i = 0; i < 64; i++) {
                    float v = xg[i];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sum_x += v;
                }
                float span = mx - mn;
                uint16_t best_dh = fp32_to_fp16_rne(span * (1.0f / 15.0f));
                uint16_t best_mh = fp32_to_fp16_rne(mn);

                if (span > 1e-12f) {
                    float best_se = 1e30f;
                    for (int ri = 0; ri < 7; ri++) {
                        float ratio = k_ratios[ri];
                        int n_modes = (ri == 0) ? 1 : 3;
                        for (int mode = 0; mode < n_modes; mode++) {
                            float d = (span * ratio) * (1.0f / 15.0f);
                            float m = mn;
                            if (mode == 0)      m = mn + 0.5f * (1.0f - ratio) * span;
                            else if (mode == 1) m = mn;
                            else                m = mx - span * ratio;

                            for (int it = 0; it < 3; it++) {
                                if (d <= 1e-12f) break;
                                float inv = 1.0f / d;
                                float sq = 0.0f, sq2 = 0.0f, sxq = 0.0f;
                                for (int i = 0; i < 64; i++) {
                                    float u = (xg[i] - m) * inv;
                                    u = u < 0.0f ? 0.0f : (u > 15.0f ? 15.0f : u);
                                    float fq = nearbyintf(u);
                                    sq  += fq;
                                    sq2 += fq * fq;
                                    sxq += xg[i] * fq;
                                }
                                float denom = 64.0f * sq2 - sq * sq;
                                if (denom <= 1e-6f) break;
                                float nd = (64.0f * sxq - sq * sum_x) / denom;
                                if (nd <= 0.0f) break;
                                float nm = (sum_x - nd * sq) * (1.0f / 64.0f);
                                if (fabsf(nd - d) < 1e-7f && fabsf(nm - m) < 1e-7f) {
                                    d = nd; m = nm;
                                    break;
                                }
                                d = nd; m = nm;
                            }

                            uint16_t dh = fp32_to_fp16_rne(d);
                            uint16_t mh = fp32_to_fp16_rne(m);
                            float d_eff = fp16_to_fp32(dh);
                            float m_eff = fp16_to_fp32(mh);
                            float inv = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;
                            float cur_se = 0.0f;
                            for (int i = 0; i < 64; i++) {
                                float u = (xg[i] - m_eff) * inv;
                                u = u < 0.0f ? 0.0f : (u > 15.0f ? 15.0f : u);
                                float fq = nearbyintf(u);
                                float err = xg[i] - (d_eff * fq + m_eff);
                                cur_se += err * err;
                            }
                            if (cur_se < best_se) {
                                best_se = cur_se;
                                best_dh = dh;
                                best_mh = mh;
                            }
                        }
                    }
                }

                out_row[b].d[sb] = best_dh;
                out_row[b].m[sb] = best_mh;
                float d_eff = fp16_to_fp32(best_dh);
                float m_eff = fp16_to_fp32(best_mh);
                float inv = (d_eff > 1e-12f) ? (1.0f / d_eff) : 0.0f;

                /* Linear WGSL nibble packing: weight i -> (qs[i>>3] >> ((i&7)*4)) & 0xF */
                for (int w = 0; w < 8; w++) {
                    uint32_t word = 0u;
                    for (int j = 0; j < 8; j++) {
                        float v = xg[w * 8 + j];
                        float u = (v - m_eff) * inv;
                        u = u < 0.0f ? 0.0f : (u > 15.0f ? 15.0f : u);
                        uint32_t q = (uint32_t)nearbyintf(u);
                        if (q > 15u) q = 15u;
                        word |= (q << (j * 4));
                        double err = (double)v - (double)(d_eff * (float)q + m_eff);
                        se_tot += err * err;
                        ss_tot += (double)v * (double)v;
                    }
                    out_row[b].qs[sb * 8 + w] = word;
                }
            }
        }
    }

    if (se_out) *se_out = se_tot;
    if (ss_out) *ss_out = ss_tot;
}

void quant_q8f_f32(
    const float *src,
    uint8_t     *dst_bytes,
    int64_t      N,
    int64_t      K,
    double      *se_out,
    double      *ss_out)
{
    const int64_t nb = K / 256;
    web_blk_q8f_t *dst = (web_blk_q8f_t *)dst_bytes;

    double se_tot = 0.0;
    double ss_tot = 0.0;

    #pragma omp parallel for schedule(static) reduction(+:se_tot,ss_tot)
    for (int64_t r = 0; r < N; r++) {
        const float *row = src + r * K;
        web_blk_q8f_t *out_row = dst + r * nb;
        for (int64_t b = 0; b < nb; b++) {
            const float *x = row + b * 256;
            for (int sb = 0; sb < 8; sb++) {
                const float *xg = x + sb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float a = fabsf(xg[i]);
                    if (a > amax) amax = a;
                }
                uint16_t dh = fp32_to_fp16_rne(amax / 127.0f);
                out_row[b].d[sb] = dh;
                float d_eff = fp16_to_fp32(dh);
                float inv = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                for (int i = 0; i < 32; i++) {
                    float u = nearbyintf(xg[i] * inv);
                    if (u < -127.0f) u = -127.0f;
                    if (u >  127.0f) u =  127.0f;
                    int8_t q = (int8_t)(int)u;
                    out_row[b].qs[sb * 32 + i] = q;
                    double err = (double)xg[i] - (double)(d_eff * (float)q);
                    se_tot += err * err;
                    ss_tot += (double)xg[i] * (double)xg[i];
                }
            }
        }
    }

    if (se_out) *se_out = se_tot;
    if (ss_out) *ss_out = ss_tot;
}
