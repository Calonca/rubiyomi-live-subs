#include "c2a_mel.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define C2A_NFFT      512
#define C2A_HALF_FFT  256
#define C2A_FBINS     257
#define C2A_WIN       400
#define C2A_HOP       160
#define C2A_NMELS     128
#define C2A_PREEMPH   0.97f
#define C2A_LOG_GUARD 5.960464477539063e-8f /* 2^-24 */
#define C2A_NORM_EPS  1e-5f

/* Precomputed tables (initialized once) */
static int   g_tables_ready = 0;
static float g_hann[C2A_NFFT];          /* symmetric Hann(400) centered in 512 (pad 56 left/right) */
static float g_tw_re[C2A_HALF_FFT];     /* cos(-2*pi*k/512) */
static float g_tw_im[C2A_HALF_FFT];     /* sin(-2*pi*k/512) */
static uint16_t g_bitrev[C2A_NFFT];

/* Cached sparse non-zero bounds for mel_fb[128, 257] (triangular filters = ~6 bins/filter -> ~35x faster!) */
static const float *g_cached_fb = NULL;
static int g_fb_start[C2A_NMELS];
static int g_fb_end[C2A_NMELS];

static void c2a_ensure_sparse_fb(const float *mel_fb) {
    if (g_cached_fb == mel_fb) return;
    for (int m = 0; m < C2A_NMELS; m++) {
        const float *fb = mel_fb + (size_t)m * C2A_FBINS;
        int s = C2A_FBINS, e = 0;
        for (int k = 0; k < C2A_FBINS; k++) {
            if (fb[k] != 0.0f) {
                if (k < s) s = k;
                e = k + 1;
            }
        }
        g_fb_start[m] = (s < e) ? s : 0;
        g_fb_end[m]   = (s < e) ? e : 0;
    }
    g_cached_fb = mel_fb;
}

static void c2a_init_fft_tables(void) {
    if (g_tables_ready) return;
    memset(g_hann, 0, sizeof(g_hann));
    int pad = (C2A_NFFT - C2A_WIN) / 2; /* 56 */
    /* torch.hann_window(400, periodic=False) = 0.5 * (1 - cos(2*pi*n / (400-1))) */
    for (int n = 0; n < C2A_WIN; n++) {
        g_hann[pad + n] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)n / (double)(C2A_WIN - 1))));
    }
    for (int k = 0; k < C2A_HALF_FFT; k++) {
        double ang = -2.0 * M_PI * (double)k / (double)C2A_NFFT;
        g_tw_re[k] = (float)cos(ang);
        g_tw_im[k] = (float)sin(ang);
    }
    for (int i = 0; i < C2A_NFFT; i++) {
        uint16_t r = 0;
        int v = i;
        for (int b = 0; b < 9; b++) {
            r = (uint16_t)((r << 1) | (v & 1));
            v >>= 1;
        }
        g_bitrev[i] = r;
    }
    g_tables_ready = 1;
}

/* In-place 512-point radix-2 DIT FFT on (re[512], im[512]) */
static inline void fft512(float *re, float *im) {
    for (int len = 2; len <= C2A_NFFT; len <<= 1) {
        int half = len >> 1;
        int step = C2A_NFFT / len;
        for (int i = 0; i < C2A_NFFT; i += len) {
            for (int j = 0; j < half; j++) {
                float wr = g_tw_re[j * step];
                float wi = g_tw_im[j * step];
                int u = i + j;
                int v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
}

/* Follows _torch_extract_fbank_features in Hugging Face Transformers (Apache 2.0):
 * https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py */
int c2a_compute_mel_incremental(
    const float *pcm,
    int          n_samples,
    const float *mel_fb,
    float       *raw_mel_cache,
    int         *cached_frames,
    float       *out_mel)
{
    c2a_init_fft_tables();
    if (!pcm || n_samples < C2A_HOP || !mel_fb || !raw_mel_cache || !cached_frames || !out_mel) return 0;
    c2a_ensure_sparse_fb(mel_fb);

    int L0 = n_samples / C2A_HOP;
    if (L0 <= 0) return 0;

    int start_t = *cached_frames;
    if (start_t < 0) start_t = 0;
    if (start_t > L0) start_t = L0;

    /* Compute ONLY newly arrived or boundary-affected STFT frames (no heap alloc!) */
    for (int t = start_t; t < L0; t++) {
        float re[C2A_NFFT];
        float im[C2A_NFFT];
        int base_j = t * C2A_HOP - C2A_HALF_FFT;
        for (int i = 0; i < C2A_NFFT; i++) {
            uint16_t br = g_bitrev[i];
            int j = base_j + i;
            float val = 0.0f;
            if (j >= 0 && j < n_samples) {
                val = (j == 0) ? pcm[0] : (pcm[j] - C2A_PREEMPH * pcm[j - 1]);
            }
            re[br] = val * g_hann[i];
            im[br] = 0.0f;
        }
        fft512(re, im);

        float mag2[C2A_FBINS];
        for (int k = 0; k < C2A_FBINS; k++) {
            mag2[k] = re[k] * re[k] + im[k] * im[k];
        }

        float *dst = raw_mel_cache + (size_t)t * C2A_NMELS;
        for (int m = 0; m < C2A_NMELS; m++) {
            const float *fb = mel_fb + (size_t)m * C2A_FBINS;
            int ks = g_fb_start[m];
            int ke = g_fb_end[m];
            float acc = 0.0f;
            for (int k = ks; k < ke; k++) {
                acc += fb[k] * mag2[k];
            }
            dst[m] = logf(acc + C2A_LOG_GUARD);
        }
    }

    /* Frames whose rightmost sample (t*160 + 255) < n_samples are permanently immutable on append */
    int perm = (n_samples > C2A_HALF_FFT) ? ((n_samples - C2A_HALF_FFT - 1) / C2A_HOP + 1) : 0;
    if (perm > L0) perm = L0;
    *cached_frames = perm;

    /* Exact per-mel-bin zero-mean, unit-std normalization (Bessel's correction L0 - 1) */
    double mean[C2A_NMELS];
    double var[C2A_NMELS];
    memset(mean, 0, sizeof(mean));
    memset(var,  0, sizeof(var));

    for (int t = 0; t < L0; t++) {
        const float *row = raw_mel_cache + (size_t)t * C2A_NMELS;
        for (int m = 0; m < C2A_NMELS; m++) mean[m] += (double)row[m];
    }
    double inv_n = 1.0 / (double)L0;
    for (int m = 0; m < C2A_NMELS; m++) mean[m] *= inv_n;

    for (int t = 0; t < L0; t++) {
        const float *row = raw_mel_cache + (size_t)t * C2A_NMELS;
        for (int m = 0; m < C2A_NMELS; m++) {
            double d = (double)row[m] - mean[m];
            var[m] += d * d;
        }
    }
    float mean_f[C2A_NMELS];
    float inv_std_f[C2A_NMELS];
    double denom = (L0 > 1) ? (double)(L0 - 1) : 1.0;
    for (int m = 0; m < C2A_NMELS; m++) {
        mean_f[m] = (float)mean[m];
        float std = sqrtf((float)(var[m] / denom));
        inv_std_f[m] = 1.0f / (std + C2A_NORM_EPS);
    }

    for (int t = 0; t < L0; t++) {
        const float *src = raw_mel_cache + (size_t)t * C2A_NMELS;
        float *dst = out_mel + (size_t)t * C2A_NMELS;
        for (int m = 0; m < C2A_NMELS; m++) {
            dst[m] = (src[m] - mean_f[m]) * inv_std_f[m];
        }
    }

    return L0;
}
