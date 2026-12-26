#include "c2a_ctc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct c2a_ctc_map {
    int       dec_vocab_size;
    int       blank_id;
    uint32_t *entries; /* [dec_vocab_size]: (pool_off << 8) | len */
    uint16_t *pool;
    size_t    pool_len;
};

c2a_ctc_map_t *c2a_ctc_load_map_raw(const void *tok_map_ptr, size_t tok_map_bytes,
                                    int dec_vocab_size, int blank_id) {
    if (!tok_map_ptr || dec_vocab_size <= 0 || blank_id <= 0) return NULL;
    size_t ent_bytes = (size_t)dec_vocab_size * sizeof(uint32_t);
    if (tok_map_bytes < ent_bytes) return NULL;
    size_t pool_bytes = tok_map_bytes - ent_bytes;
    size_t pool_len   = pool_bytes / sizeof(uint16_t);

    c2a_ctc_map_t *m = (c2a_ctc_map_t *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    m->dec_vocab_size = dec_vocab_size;
    m->blank_id       = blank_id;
    m->pool_len       = pool_len;
    m->entries        = (uint32_t *)malloc(ent_bytes);
    m->pool           = pool_len > 0 ? (uint16_t *)malloc(pool_len * sizeof(uint16_t)) : NULL;
    if (!m->entries || (pool_len > 0 && !m->pool)) {
        c2a_ctc_free_map(m);
        return NULL;
    }
    const uint8_t *src = (const uint8_t *)tok_map_ptr;
    memcpy(m->entries, src, ent_bytes);
    if (pool_len > 0) memcpy(m->pool, src + ent_bytes, pool_len * sizeof(uint16_t));
    return m;
}

void c2a_ctc_free_map(c2a_ctc_map_t *m) {
    if (!m) return;
    free(m->entries);
    free(m->pool);
    free(m);
}

int c2a_ctc_prepare(const c2a_ctc_map_t *m,
                    const int32_t *dec_toks, int n_toks,
                    c2a_ctc_plan_t *plan,
                    int32_t *out_unique_classes, int max_unique) {
    if (!m || !dec_toks || n_toks <= 0 || !plan || !out_unique_classes || max_unique < 2) {
        return 0;
    }
    if (n_toks > C2A_CTC_MAX_TOKS) n_toks = C2A_CTC_MAX_TOKS;
    if (max_unique > C2A_CTC_MAX_UNIQUE) max_unique = C2A_CTC_MAX_UNIQUE;

    memset(plan, 0, sizeof(*plan));
    plan->n_toks   = n_toks;
    plan->blank_id = m->blank_id;

    int32_t raw_labels[C2A_CTC_MAX_LABELS];
    int L = 0;

    for (int i = 0; i < n_toks; i++) {
        plan->tok_lbl_start[i] = (uint16_t)L;
        int32_t tid = dec_toks[i];
        if (tid >= 0 && tid < m->dec_vocab_size) {
            uint32_t ent = m->entries[tid];
            size_t off   = (size_t)(ent >> 8);
            int cnt      = (int)(ent & 0xFFu);
            if (cnt > 0 && off + (size_t)cnt <= m->pool_len) {
                for (int k = 0; k < cnt && L < C2A_CTC_MAX_LABELS; k++) {
                    raw_labels[L++] = (int32_t)m->pool[off + (size_t)k];
                }
            }
        }
        plan->tok_lbl_end[i] = (uint16_t)L;
    }

    if (L == 0) return 0;

    /* Build unique class list (preserving room for blank_id at the end) */
    int U = 0;
    int repeats = 0;
    for (int i = 0; i < L; i++) {
        if (i > 0 && raw_labels[i] == raw_labels[i - 1]) repeats++;
        int32_t cid = raw_labels[i];
        int loc = -1;
        for (int j = 0; j < U; j++) {
            if (out_unique_classes[j] == cid) { loc = j; break; }
        }
        if (loc < 0) {
            if (U >= max_unique - 1) return 0; /* too many unique classes */
            loc = U;
            out_unique_classes[U++] = cid;
        }
        plan->targets_local[i] = (uint16_t)loc;
    }
    out_unique_classes[U++] = m->blank_id;

    plan->n_labels = L;
    plan->n_unique = U;
    plan->repeats  = repeats;
    return U;
}

/* Follows _align_row in Hugging Face Transformers (Apache 2.0), with its own Viterbi search
 * in place of torchaudio's forced_align:
 * https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr_v2/processing_cohere_asr_v2.py */
int c2a_ctc_align(const c2a_ctc_plan_t *plan,
                  const float *log_probs, int T_enc, int T_mel,
                  float *out_tok_start_sec, float *out_tok_end_sec) {
    if (!plan || !log_probs || T_enc <= 0 || T_mel <= 0 ||
        !out_tok_start_sec || !out_tok_end_sec || plan->n_labels <= 0 || plan->n_unique < 2) {
        return -1;
    }

    const int L = plan->n_labels;
    const int U = plan->n_unique;
    const int blank = U - 1;
    const int min_frames = L + plan->repeats;

    int split = 0;
    if (T_enc >= min_frames) split = 1;
    else if (T_enc * 2 >= min_frames) split = 2;
    else return -1;

    const int T = T_enc * split;
    const int S = 2 * L + 1;
    const float NEG = -1e30f;

    uint16_t *ext      = (uint16_t *)malloc((size_t)S * sizeof(uint16_t));
    uint8_t  *can_skip = (uint8_t  *)calloc((size_t)S, 1);
    float    *dp_prev  = (float    *)malloc((size_t)S * sizeof(float));
    float    *dp_cur   = (float    *)malloc((size_t)S * sizeof(float));
    int8_t   *bp       = (int8_t   *)malloc((size_t)T * (size_t)S);
    uint16_t *path     = (uint16_t *)malloc((size_t)T * sizeof(uint16_t));
    int      *lbl_s    = (int      *)malloc((size_t)L * sizeof(int));
    int      *lbl_e    = (int      *)malloc((size_t)L * sizeof(int));
    if (!ext || !can_skip || !dp_prev || !dp_cur || !bp || !path || !lbl_s || !lbl_e) {
        free(ext); free(can_skip); free(dp_prev); free(dp_cur);
        free(bp); free(path); free(lbl_s); free(lbl_e);
        return -1;
    }

    for (int s = 0; s < S; s++) {
        ext[s] = (s & 1) ? plan->targets_local[s >> 1] : (uint16_t)blank;
    }
    for (int s = 2; s < S; s++) {
        if (ext[s] != (uint16_t)blank && ext[s] != ext[s - 2]) can_skip[s] = 1;
    }

    for (int s = 0; s < S; s++) dp_prev[s] = NEG;
    dp_prev[0] = log_probs[blank];
    if (S > 1) dp_prev[1] = log_probs[ext[1]];

    for (int t = 1; t < T; t++) {
        const float *lp = log_probs + (size_t)(t / split) * (size_t)U;
        int8_t *bp_row  = bp + (size_t)t * (size_t)S;
        for (int s = 0; s < S; s++) {
            float best = dp_prev[s];
            int8_t ch  = 0;
            if (s >= 1 && dp_prev[s - 1] > best) {
                best = dp_prev[s - 1];
                ch   = 1;
            }
            if (can_skip[s] && dp_prev[s - 2] > best) {
                best = dp_prev[s - 2];
                ch   = 2;
            }
            dp_cur[s] = best + lp[ext[s]];
            bp_row[s] = ch;
        }
        float *tmp = dp_prev; dp_prev = dp_cur; dp_cur = tmp;
    }

    int cur_s = (S == 1 || dp_prev[S - 1] >= dp_prev[S - 2]) ? (S - 1) : (S - 2);
    if (dp_prev[cur_s] <= NEG * 0.5f) {
        free(ext); free(can_skip); free(dp_prev); free(dp_cur);
        free(bp); free(path); free(lbl_s); free(lbl_e);
        return -1;
    }

    for (int t = T - 1; t >= 0; t--) {
        path[t] = (uint16_t)cur_s;
        if (t > 0) cur_s -= (int)bp[(size_t)t * (size_t)S + (size_t)cur_s];
    }

    /* Extract exact [start, end) frame spans for each odd state (label idx = s >> 1) */
    for (int i = 0; i < L; i++) { lbl_s[i] = -1; lbl_e[i] = -1; }
    for (int t = 0; t < T; t++) {
        int s = (int)path[t];
        if (s & 1) {
            int li = s >> 1;
            if (lbl_s[li] < 0) lbl_s[li] = t;
            lbl_e[li] = t + 1;
        }
    }

    /* Convert encoder frames -> spectrogram 10ms frames (subsampling=8, split=1|2) -> seconds */
    const int step_mel = 8 / split;
    for (int i = 0; i < plan->n_toks; i++) {
        int ls = (int)plan->tok_lbl_start[i];
        int le = (int)plan->tok_lbl_end[i];
        if (le > ls && lbl_s[ls] >= 0 && lbl_e[le - 1] > 0) {
            int mf_s = lbl_s[ls] * step_mel;
            int mf_e = lbl_e[le - 1] * step_mel;
            if (mf_s > T_mel) mf_s = T_mel;
            if (mf_e > T_mel) mf_e = T_mel;
            if (mf_e <= mf_s) mf_e = mf_s + step_mel;
            out_tok_start_sec[i] = (float)mf_s * 0.010f;
            out_tok_end_sec[i]   = (float)mf_e * 0.010f;
        } else {
            out_tok_start_sec[i] = -1.0f;
            out_tok_end_sec[i]   = -1.0f;
        }
    }

    free(ext); free(can_skip); free(dp_prev); free(dp_cur);
    free(bp); free(path); free(lbl_s); free(lbl_e);
    return 0;
}
