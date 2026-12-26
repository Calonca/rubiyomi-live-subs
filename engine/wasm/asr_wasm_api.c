#include "asr_wasm_api.h"
#include "c2a_mel.h"
#include "c2a_diar.h"
#include "c2a_ctc.h"
#include "c2af_format.h"
#include "lines.h"
#include "q3a_vad.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <emscripten.h>
#define WASM_EXPORT EMSCRIPTEN_KEEPALIVE

#define WASM_LIVE_MAX_UTT_SAMPLES (36 * 16000)
#define WASM_LIVE_MAX_MEL_FRAMES  (WASM_LIVE_MAX_UTT_SAMPLES / 160) /* 3600, the WGSL engine's limit */
#define WASM_PCM_STAGING_CAP      32000
#define WASM_OUT_TOKS_CAP         480
#define PREROLL_SAMPLES           (384 * 16)
#define PUNCT_SILENCE_SAMPLES     (220 * 16)
#define MAX_UTT_SAMPLES           (28 * 16000) /* a longer utterance is split at a quiet place */
#define WASM_MEL_FB_FLOATS        (C2AF_MEL_BINS * C2AF_FFT_BINS) /* 32896 */
#define WASM_MEL_FB_BYTES         (WASM_MEL_FB_FLOATS * sizeof(float)) /* 131584 */

/* ============================================================================
 * UTF-8, Punctuation & Music-Filler Helpers
 * ============================================================================ */

static size_t utf8_next_cp(const char *s, size_t pos, uint32_t *out_cp) {
    const unsigned char *p = (const unsigned char *)s + pos;
    if (*p == 0) { if (out_cp) *out_cp = 0; return pos; }
    if (*p < 0x80) { if (out_cp) *out_cp = *p; return pos + 1; }
    if ((*p & 0xE0) == 0xC0 && p[1]) {
        if (out_cp) *out_cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        return pos + 2;
    }
    if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
        if (out_cp) *out_cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
        return pos + 3;
    }
    if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
        if (out_cp) *out_cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
                              ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        return pos + 4;
    }
    if (out_cp) *out_cp = *p;
    return pos + 1;
}

static size_t utf8_step_back(const char *s, size_t pos, uint32_t *out_cp) {
    if (pos == 0) { if (out_cp) *out_cp = 0; return 0; }
    size_t p = pos - 1;
    while (p > 0 && (((unsigned char)s[p] & 0xC0) == 0x80)) p--;
    utf8_next_cp(s, p, out_cp);
    return p;
}

static bool is_kanji_or_katakana(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x30A0 && cp <= 0x30FF) || cp == 0x30FC;
}

static bool is_live_trailing_punct(uint32_t cp) {
    return cp == '.' || cp == ',' || cp == '!' || cp == '?' ||
           cp == 0x3001 || cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F || cp == 0x2026;
}

static bool is_ws_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x3000;
}

static bool is_unambiguous_sent_punct(uint32_t cp) {
    return cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F || cp == '!' || cp == '?';
}

static bool is_closing_quote_cp(uint32_t cp) {
    return cp == 0x300D || cp == 0x300F || cp == 0x201D || cp == 0x2019 ||
           cp == '"' || cp == '\'' || cp == ')' || cp == 0xFF09;
}

static const char *skip_leading_ws(const char *s) {
    if (!s) return "";
    size_t p = 0;
    while (s[p]) {
        uint32_t cp = 0;
        size_t np = utf8_next_cp(s, p, &cp);
        if (!is_ws_cp(cp)) break;
        p = np;
    }
    return s + p;
}

static void strip_trailing_live_punct(char *s) {
    size_t len = strlen(s);
    while (len > 0) {
        uint32_t cp = 0;
        size_t prev = utf8_step_back(s, len, &cp);
        if (!is_live_trailing_punct(cp)) break;
        len = prev;
        s[len] = '\0';
    }
}

static bool utf8_ends_complete(const char *buf, size_t len) {
    if (len == 0) return true;
    size_t i = 0;
    while (i < len) {
        unsigned char c = (unsigned char)buf[i];
        size_t need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else return false;
        if (i + need > len) return false;
        for (size_t k = 1; k < need; k++) {
            if (((unsigned char)buf[i + k] & 0xC0) != 0x80) return false;
        }
        i += need;
    }
    return true;
}

static bool is_music_filler_text(const char *s) {
    if (!s || !s[0]) return true;
    char tmp[96];
    size_t n = strlen(s);
    if (n >= sizeof(tmp)) return false;
    memcpy(tmp, s, n + 1);
    strip_trailing_live_punct(tmp);
    char *p = tmp;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    size_t m = strlen(p);
    while (m > 0 && (p[m - 1] == ' ' || p[m - 1] == '\t' || p[m - 1] == '\n' || p[m - 1] == '\r')) p[--m] = '\0';
    strip_trailing_live_punct(p);
    m = strlen(p);
    if (m == 0) return true;
    for (size_t i = 0; i < m; i++) {
        if (p[i] >= 'A' && p[i] <= 'Z') p[i] = (char)(p[i] - 'A' + 'a');
    }
    static const char *const k_fillers[] = {
        "あ", "ああ", "あー", "あっ",
        "い", "いい", "いー",
        "う", "うう", "うー", "うん", "うーん", "うっ",
        "え", "ええ", "えー", "えっ",
        "お", "おお", "おー", "おっ",
        "ん", "んー", "んっ",
        "は", "はあ", "はー", "はい", "はっ",
        "ふ", "ふう", "ふー", "ふっ",
        "あは", "あはは", "はは", "ははは", "ハハハ", "ハハハハ",
        "ア", "アア", "アー", "ウ", "ウー", "ウン", "エ", "エー", "オ", "オー", "ン",
        "uh", "uhh", "uh-huh", "ah", "ahh", "aah", "um", "umm", "hm", "hmm", "hmmm",
        "mm", "mmm", "mhm", "oh", "ooh", "huh", "ha", "haha", "eh", "ehh",
        "okay", "ok", "yeah", "yes", "thank you", "thanks"
    };
    for (size_t i = 0; i < sizeof(k_fillers) / sizeof(k_fillers[0]); i++) {
        if (strcmp(p, k_fillers[i]) == 0) return true;
    }
    return false;
}

/* Cuts long speech where it is quietest. Based on the idea in Hugging Face Transformers:
 * CohereAsrFeatureExtractor._find_split_point_energy (feature_extraction_cohere_asr.py). */
static int find_quiet_split(const float *pcm, int start, int end) {
    const int win = 1600;
    if (end - start <= win) return end;
    double best_e = 1e30;
    int best_pos = end;
    for (int p = start; p + win <= end; p += 400) {
        double s = 0.0;
        for (int k = 0; k < win; k++) s += (double)pcm[p + k] * (double)pcm[p + k];
        if (s < best_e) { best_e = s; best_pos = p + win / 2; }
    }
    return best_pos;
}

static double frame_rms_d(const float *pcm, int off, int len) {
    if (len <= 0) return 0.0;
    double e = 0.0;
    for (int i = 0; i < len; i++) {
        double v = (double)pcm[off + i];
        e += v * v;
    }
    return sqrt(e / (double)len);
}

/* ============================================================================
 * Dynamic JSON String Builder & Minimal Flat JSON Option Parser
 * ============================================================================ */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} sbuf_t;

static void sb_init(sbuf_t *b, size_t cap) {
    b->buf = (char *)malloc(cap);
    b->len = 0;
    b->cap = cap;
    if (b->buf) b->buf[0] = '\0';
}

static void sb_reset(sbuf_t *b) {
    b->len = 0;
    if (b->buf) b->buf[0] = '\0';
}

static void sb_free(sbuf_t *b) {
    free(b->buf);
    b->buf = NULL;
    b->len = 0;
    b->cap = 0;
}

static void sb_grow(sbuf_t *b, size_t need) {
    if (b->len + need + 1 <= b->cap) return;
    size_t nc = b->cap ? (b->cap * 2) : 4096;
    while (nc < b->len + need + 1) nc *= 2;
    char *nb = (char *)realloc(b->buf, nc);
    if (!nb) return;
    b->buf = nb;
    b->cap = nc;
}

static void sb_puts(sbuf_t *b, const char *s) {
    if (!s) return;
    size_t n = strlen(s);
    sb_grow(b, n);
    if (!b->buf || b->len + n + 1 > b->cap) return;
    memcpy(b->buf + b->len, s, n + 1);
    b->len += n;
}

static void sb_json_str(sbuf_t *b, const char *s) {
    sb_puts(b, "\"");
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            if (*p == '"') sb_puts(b, "\\\"");
            else if (*p == '\\') sb_puts(b, "\\\\");
            else if (*p == '\n') sb_puts(b, "\\n");
            else if (*p == '\r') sb_puts(b, "\\r");
            else if (*p == '\t') sb_puts(b, "\\t");
            else if (*p < 0x20) {
                char tmp[8];
                snprintf(tmp, sizeof(tmp), "\\u%04x", *p);
                sb_puts(b, tmp);
            } else {
                sb_grow(b, 1);
                if (b->buf && b->len + 2 <= b->cap) {
                    b->buf[b->len++] = (char)*p;
                    b->buf[b->len] = '\0';
                }
            }
        }
    }
    sb_puts(b, "\"");
}

static const char *json_find_val(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    size_t plen = strlen(pat);
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += plen;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == ':') {
            p++;
            while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
            return p;
        }
    }
    return NULL;
}

static bool json_get_bool_or_int(const char *json, const char *key, int *out) {
    const char *v = json_find_val(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0)  { *out = 1; return true; }
    if (strncmp(v, "false", 5) == 0) { *out = 0; return true; }
    if (*v == '-' || (*v >= '0' && *v <= '9')) {
        *out = (int)strtol(v, NULL, 10);
        return true;
    }
    return false;
}

static bool json_get_float(const char *json, const char *key, float *out) {
    const char *v = json_find_val(json, key);
    if (!v) return false;
    if (*v == '-' || (*v >= '0' && *v <= '9') || *v == '.') {
        *out = (float)strtod(v, NULL);
        return true;
    }
    return false;
}

/* ============================================================================
 * Cohere Token Decoding & Prompt Helpers
 * ============================================================================ */

static int decode_cohere_toks_spans(const c2af_tok_piece_t *pieces, int vocab_size,
                                    const char *pool, size_t pool_len,
                                    const int32_t *toks, int n_toks,
                                    char *out_buf, int out_cap,
                                    uint16_t *tok_bstart, uint16_t *tok_bend) {
    if (!pieces || !pool || !out_buf || out_cap <= 0) return 0;
    int pos = 0;
    bool stripped_lead = false;
    for (int i = 0; i < n_toks; i++) {
        if (tok_bstart) tok_bstart[i] = (uint16_t)pos;
        if (tok_bend)   tok_bend[i]   = (uint16_t)pos;
        int32_t tid = toks[i];
        if (tid < 0 || tid >= vocab_size) continue;
        c2af_tok_piece_t p = pieces[tid];
        if (p.flags & 1u) continue; /* skip special tokens */
        if ((size_t)p.str_off + (size_t)p.str_len > pool_len) continue;
        const char *s = pool + p.str_off;
        int len = (int)p.str_len;
        if (!stripped_lead && len > 0) {
            stripped_lead = true;
            if (s[0] == ' ') { s++; len--; }
        }
        if (len > 0 && pos + len < out_cap) {
            if (tok_bstart) tok_bstart[i] = (uint16_t)pos;
            memcpy(out_buf + pos, s, (size_t)len);
            pos += len;
            if (tok_bend)   tok_bend[i]   = (uint16_t)pos;
        }
    }
    out_buf[pos] = '\0';
    return pos;
}

static int decode_cohere_toks_impl(const c2af_tok_piece_t *pieces, int vocab_size,
                                   const char *pool, size_t pool_len,
                                   const int32_t *toks, int n_toks,
                                   char *out_buf, int out_cap) {
    return decode_cohere_toks_spans(pieces, vocab_size, pool, pool_len,
                                    toks, n_toks, out_buf, out_cap, NULL, NULL);
}

/* ============================================================================
 * Live Streaming Session State
 * ============================================================================ */

typedef enum {
    FIN_NONE = 0,
    FIN_VAD_SILENCE,
    FIN_SPK_SPLIT,
    FIN_MAX_UTT_SPLIT,
    FIN_MANUAL_FINISH,
} pending_fin_kind_t;

#define WASM_MAX_FIN_SEGS 64
#define LINE_CHARS 24         /* longest line in Japanese and Chinese */
#define LINE_CHARS_SPACED 62  /* and in languages with spaces between words */
#define WASM_MAX_VAD_FRAMES 1152 /* 36.8 s of 32 ms frames */

typedef struct {
    double start_sec;
    double end_sec;
    char   text[512];
} fin_seg_t;

typedef struct {
    char      committed[2048];   /* the open line: what no longer changes, and the rest */
    char      partial[2048];
    char      finalized_text[2048];
    double    finalized_start_sec;
    double    finalized_end_sec;
    fin_seg_t fin_segs[WASM_MAX_FIN_SEGS];
    int       n_fin_segs;
    float     vad_prob;
    bool      speech_active;
    bool      finalized_utt;
} step_view_t;

struct wasm_live_sess {
    /* Metadata (owned copies) */
    float            *mel_fb;        /* [128, 257] FP32 */
    c2af_tok_piece_t *tok_pieces;    /* [vocab_size] */
    int               vocab_size;
    char             *tok_pool;
    size_t            tok_pool_len;

    /* Silero VAD v5 (owned) */
    q3a_vad_model    *vad;
    q3a_vad_state     vad_st;

    /* Optional neural speaker-change diarizer (pyannote/segmentation-3.0 Q8).
     * diar_model is shared & owned by caller (wasm_diar_create/destroy);
     * diar_ctx is per-session and owned by this session. */
    const c2a_diar_model_t *diar_model;
    c2a_diar_ctx_t         *diar_ctx;

    /* Speaker changes in a look-ahead piece (absolute stream samples) */
    uint64_t turns[256];
    int      n_turns;

    /* Optional native Cohere aux_ctc forced alignment (shared map owned by caller) */
    const c2a_ctc_map_t *ctc_map;
    c2a_ctc_plan_t       ctc_plan;
    float                ctc_tok_start[C2A_CTC_MAX_TOKS];
    float                ctc_tok_end[C2A_CTC_MAX_TOKS];
    uint16_t             ctc_tok_bstart[C2A_CTC_MAX_TOKS];
    uint16_t             ctc_tok_bend[C2A_CTC_MAX_TOKS];
    int                  ctc_n_toks;
    bool                 has_ctc_align;

    /* Options */
    int   lang_tok;
    bool  clean_mode;
    int   agree_steps;
    int   kanji_backoff;
    float vad_thresh;
    int   vad_silence_ms;
    bool  music_filter;
    bool  spk_change;
    bool  punct_split;

    /* VAD framing + preroll */
    float    vad_rem[Q3A_VAD_FRAME_SAMPLES];
    int      vad_rem_len;
    float    last_vad_prob;
    float    preroll[PREROLL_SAMPLES];
    int      preroll_len;

    /* Active utterance PCM + reusable incremental mel & staging buffers */
    float   *utt_pcm;          /* [WASM_LIVE_MAX_UTT_SAMPLES] */
    int      utt_len;
    float   *raw_mel_buf;      /* [WASM_LIVE_MAX_MEL_FRAMES * 128] cached pre-norm log-mel */
    int      raw_mel_valid;    /* permanently valid prefix frames in raw_mel_buf */
    float   *mel_buf;          /* [WASM_LIVE_MAX_MEL_FRAMES * 128] normalized mel output */
    float   *pcm_staging;      /* [WASM_PCM_STAGING_CAP] */
    int32_t *out_toks_staging; /* [WASM_OUT_TOKS_CAP] */

    bool     in_speech;
    bool     speech_confirmed;
    float    utt_max_vad;
    int      vad_onset_run;
    int      trailing_sil_samples;
    uint64_t total_samples;
    uint64_t utt_start_sample;

    /* Speculative draft + locked-prefix token cache. The idea of keeping the earlier tokens and
     * writing only the last ones again is from Qwen3-ASR: Qwen3ASRModel.streaming_transcribe
     * (https://github.com/QwenLM/Qwen3-ASR, qwen_asr/inference/qwen3_asr.py). */
    int32_t  draft_toks[480];
    int      n_draft;
    int32_t  prev_toks[480];
    int      n_prev_toks;
    int      n_locked_toks;
    char     locked_str[2048];

    /* LA2/LA3 display stabilizer */
    char     prev2_raw[2048];
    char     prev_raw[2048];
    char     disp[2048];
    char     pending_rev[2048];
    int      raw_same_count;
    int      pending_rev_count;

    /* Punctuation early-finalization & mid-utterance text-flush */
    bool     punct_dirty_audio;
    char     prev_punct_text[2048];
    int      punct_stable_count;
    char     mid_punct_prefix[2048];
    int      mid_punct_stable_count;
    size_t   utt_emitted_bytes;
    char     utt_emitted_str[2048];
    uint64_t utt_seg_start_sample;
    int      utt_seg_audio_offset;

    /* Per-VAD-frame probability history */
    float    frame_vad[WASM_MAX_VAD_FRAMES];
    int      n_frame_vad;
    int      frame_vad_sample_off;

    /* The open utterance is a whole look-ahead piece (wasm_ahead_piece): speaker changes and
     * pauses split its text into lines, its audio is never cut. */
    bool     whole_piece;

    /* Two-phase pending GPU handoff state */
    wasm_gpu_plan_t    plan;
    pending_fin_kind_t pending_fin_kind;
    bool               awaiting_gpu;
    float              pending_chunk_max_vad;

    /* Early-finalized utterance captured mid-chunk before a subsequent RUN_GPU in same chunk */
    bool     pre_finalized_utt;
    char     pre_finalized_text[2048];
    double   pre_finalized_start_sec;
    double   pre_finalized_end_sec;

    /* Pending preroll frame saved when VAD silence finalize triggers mid-chunk */
    bool     has_pending_preroll_frame;
    float    pending_preroll_frame[Q3A_VAD_FRAME_SAMPLES];

    /* Pending Speaker B carry PCM + VAD history (speaker change or MAX_UTT_SAMPLES split) */
    float   *carry_pcm;
    int      carry_cap;
    int      carry_len;
    uint64_t carry_utt_start_sample;
    float    carry_vad[WASM_MAX_VAD_FRAMES];
    int      carry_n_vad;
    int      carry_vad_off;
    float    carry_prob;

    /* Deferred remaining PCM from current chunk when mid-chunk finalize fires */
    float   *deferred_pcm;
    int      deferred_cap;
    int      deferred_len;

    /* Reusable step view & JSON output buffer (kept off WASM stack!) */
    step_view_t step_scratch;
    sbuf_t      json;
};

static void reset_utterance(wasm_live_sess_t *s) {
    s->utt_len = 0;
    s->raw_mel_valid = 0;
    s->in_speech = false;
    s->speech_confirmed = false;
    s->utt_max_vad = 0.0f;
    s->vad_onset_run = 0;
    s->trailing_sil_samples = 0;
    s->n_draft = 0;
    s->n_prev_toks = 0;
    s->n_locked_toks = 0;
    s->locked_str[0] = '\0';
    s->prev2_raw[0] = '\0';
    s->prev_raw[0] = '\0';
    s->disp[0] = '\0';
    s->pending_rev[0] = '\0';
    s->raw_same_count = 0;
    s->pending_rev_count = 0;
    s->has_ctc_align = false;
    s->ctc_n_toks = 0;
    s->punct_dirty_audio = false;
    s->prev_punct_text[0] = '\0';
    s->punct_stable_count = 0;
    s->mid_punct_prefix[0] = '\0';
    s->mid_punct_stable_count = 0;
    s->utt_emitted_bytes = 0;
    s->utt_emitted_str[0] = '\0';
    s->utt_seg_start_sample = 0;
    s->utt_seg_audio_offset = 0;
    s->n_frame_vad = 0;
    s->frame_vad_sample_off = 0;
    s->whole_piece = false;
}

static void clear_pending_handoff(wasm_live_sess_t *s) {
    s->awaiting_gpu = false;
    s->pending_fin_kind = FIN_NONE;
    s->pending_chunk_max_vad = -1.0f;
    s->pre_finalized_utt = false;
    s->pre_finalized_text[0] = '\0';
    s->pre_finalized_start_sec = 0.0;
    s->pre_finalized_end_sec = 0.0;
    s->has_pending_preroll_frame = false;
    s->carry_len = 0;
    s->carry_n_vad = 0;
    s->carry_vad_off = 0;
    s->deferred_len = 0;
    memset(&s->plan, 0, sizeof(s->plan));
}

static void append_utt_pcm(wasm_live_sess_t *s, const float *src, int n) {
    if (n <= 0) return;
    int avail = WASM_LIVE_MAX_UTT_SAMPLES - s->utt_len;
    if (n > avail) n = avail;
    if (n > 0) {
        memcpy(s->utt_pcm + s->utt_len, src, (size_t)n * sizeof(float));
        s->utt_len += n;
    }
}

static void append_preroll(wasm_live_sess_t *s, const float *src, int n) {
    if (n <= 0) return;
    if (n >= PREROLL_SAMPLES) {
        memcpy(s->preroll, src + (n - PREROLL_SAMPLES), (size_t)PREROLL_SAMPLES * sizeof(float));
        s->preroll_len = PREROLL_SAMPLES;
        return;
    }
    int total = s->preroll_len + n;
    if (total > PREROLL_SAMPLES) {
        int drop = total - PREROLL_SAMPLES;
        memmove(s->preroll, s->preroll + drop, (size_t)(s->preroll_len - drop) * sizeof(float));
        s->preroll_len -= drop;
    }
    memcpy(s->preroll + s->preroll_len, src, (size_t)n * sizeof(float));
    s->preroll_len += n;
}

static bool ensure_float_buf(float **ptr, int *cap, int need) {
    if (need <= *cap) return true;
    int nc = (*cap > 0) ? (*cap * 2) : 4096;
    while (nc < need) nc *= 2;
    float *nb = (float *)realloc(*ptr, (size_t)nc * sizeof(float));
    if (!nb) return false;
    *ptr = nb;
    *cap = nc;
    return true;
}

static void save_deferred_pcm(wasm_live_sess_t *s, const float *src, int n) {
    s->deferred_len = 0;
    if (n <= 0 || !src) return;
    if (!ensure_float_buf(&s->deferred_pcm, &s->deferred_cap, n)) return;
    memcpy(s->deferred_pcm, src, (size_t)n * sizeof(float));
    s->deferred_len = n;
}

static void save_carry_pcm(wasm_live_sess_t *s, const float *src, int n) {
    s->carry_len = 0;
    if (n <= 0 || !src) return;
    if (!ensure_float_buf(&s->carry_pcm, &s->carry_cap, n)) return;
    memcpy(s->carry_pcm, src, (size_t)n * sizeof(float));
    s->carry_len = n;
}

static const char *slice_after_emitted(const wasm_live_sess_t *s, const char *text) {
    if (!text) return "";
    if (s->utt_emitted_bytes == 0 || !s->utt_emitted_str[0]) return text;
    if (strncmp(text, s->utt_emitted_str, s->utt_emitted_bytes) == 0) {
        return text + s->utt_emitted_bytes;
    }
    size_t pe = 0, pt = 0;
    size_t emit_content_left = lines_count(s->utt_emitted_str, 0, s->utt_emitted_bytes);
    size_t matched_content = 0;
    while (s->utt_emitted_str[pe] && text[pt]) {
        uint32_t ce = 0, ct = 0;
        size_t npe = utf8_next_cp(s->utt_emitted_str, pe, &ce);
        if (!lines_counts(ce)) { pe = npe; continue; }
        size_t npt = utf8_next_cp(text, pt, &ct);
        if (!lines_counts(ct)) { pt = npt; continue; }
        pe = npe;
        pt = npt;
        matched_content++;
        if (matched_content >= emit_content_left) break;
    }
    while (text[pt]) {
        uint32_t ct = 0;
        size_t npt = utf8_next_cp(text, pt, &ct);
        if (is_unambiguous_sent_punct(ct) || is_closing_quote_cp(ct) || ct == '.' || ct == 0x3001) {
            pt = npt;
            continue;
        }
        break;
    }
    return text + pt;
}

/* Punctuation-tolerant longest common prefix: compares only content codepoints
 * (ignoring commas, periods, spaces, quotes) so an earlier comma/period flip never
 * stalls new kanji at the growing tail. Returns byte offset in `b` right after the
 * last matching content codepoint, and sets *out_diverged iff both strings have a
 * remaining content codepoint that differs. */
static size_t utf8_content_lcp_in_b(const char *a, const char *b,
                                    size_t *out_matched, bool *out_diverged) {
    size_t pa = 0, pb = 0, last_b = 0, matched = 0;
    for (;;) {
        uint32_t ca = 0, cb = 0;
        while (a[pa]) {
            size_t npa = utf8_next_cp(a, pa, &ca);
            if (lines_counts(ca)) break;
            pa = npa;
        }
        while (b[pb]) {
            size_t npb = utf8_next_cp(b, pb, &cb);
            if (lines_counts(cb)) break;
            pb = npb;
        }
        if (!a[pa] || !b[pb]) {
            if (out_matched) *out_matched = matched;
            if (out_diverged) *out_diverged = false;
            return last_b;
        }
        if (ca != cb) {
            if (out_matched) *out_matched = matched;
            if (out_diverged) *out_diverged = true;
            return last_b;
        }
        pa = utf8_next_cp(a, pa, NULL);
        pb = utf8_next_cp(b, pb, NULL);
        last_b = pb;
        matched++;
    }
}

/* Returns true iff `full` begins with all content codepoints of `prefix`.
 * When true, sets *out_full_off to the byte offset in `full` right after the last
 * matched content codepoint (allowing monotonic suffix append without rewriting
 * earlier punctuation in `prefix`). */
static bool utf8_content_prefix_suffix(const char *prefix, const char *full,
                                       size_t *out_full_off) {
    size_t pp = 0, pf = 0;
    for (;;) {
        uint32_t cp = 0, cf = 0;
        while (prefix[pp]) {
            size_t npp = utf8_next_cp(prefix, pp, &cp);
            if (lines_counts(cp)) break;
            pp = npp;
        }
        if (!prefix[pp]) {
            if (out_full_off) *out_full_off = pf;
            return true;
        }
        while (full[pf]) {
            size_t npf = utf8_next_cp(full, pf, &cf);
            if (lines_counts(cf)) break;
            pf = npf;
        }
        if (!full[pf] || cp != cf) return false;
        pp = utf8_next_cp(prefix, pp, NULL);
        pf = utf8_next_cp(full, pf, NULL);
    }
}

/* Shows words once two results in a row agree on them: LocalAgreement-2, from Macháček, Dabre and
 * Bojar, "Turning Whisper into Real-Time Transcription System" (https://arxiv.org/abs/2307.14743). */
static void update_la2_display(wasm_live_sess_t *s, const char *raw) {
    const char *tail_raw = slice_after_emitted(s, raw);
    size_t emit_off = s->utt_emitted_bytes;
    if (emit_off >= sizeof(s->disp) - 1) return;
    char *disp_tail = s->disp + emit_off;
    size_t disp_cap = sizeof(s->disp) - emit_off;

    if (s->agree_steps < 2) {
        snprintf(disp_tail, disp_cap, "%s", tail_raw);
        return;
    }

    if (!s->prev_raw[0]) {
        if (tail_raw[0]) {
            snprintf(s->prev_raw, sizeof(s->prev_raw), "%s", tail_raw);
            s->raw_same_count = 1;
        }
        return;
    }

    size_t matched_c = 0;
    bool diverged = false;
    size_t lcp = utf8_content_lcp_in_b(s->prev_raw, tail_raw, &matched_c, &diverged);

    /* True LA-3 when agree_steps >= 3: also require agreement with prev2_raw */
    if (s->agree_steps >= 3) {
        if (!s->prev2_raw[0]) {
            snprintf(s->prev2_raw, sizeof(s->prev2_raw), "%s", s->prev_raw);
            snprintf(s->prev_raw, sizeof(s->prev_raw), "%s", tail_raw);
            return;
        }
        size_t matched_c2 = 0;
        bool div2 = false;
        size_t lcp2 = utf8_content_lcp_in_b(s->prev2_raw, tail_raw, &matched_c2, &div2);
        if (lcp2 < lcp) { lcp = lcp2; matched_c = matched_c2; }
        if (div2) diverged = true;
    }

    size_t prev_c = lines_count(s->prev_raw, 0, strlen(s->prev_raw));
    size_t curr_c = lines_count(tail_raw, 0, strlen(tail_raw));
    if (!diverged && matched_c == prev_c && matched_c == curr_c) s->raw_same_count++;
    else s->raw_same_count = 1;

    /* Configurable kanji/katakana backoff (0..3, default 1) on genuine content divergence */
    if (diverged && lcp > 0 && s->kanji_backoff > 0) {
        for (int bo = 0; bo < s->kanji_backoff && lcp > 0; bo++) {
            uint32_t last_cp = 0;
            size_t p2 = utf8_step_back(tail_raw, lcp, &last_cp);
            if (!is_kanji_or_katakana(last_cp)) break;
            lcp = p2;
        }
    }

    char cand[2048];
    if (lcp >= sizeof(cand)) lcp = sizeof(cand) - 1;
    if (lcp >= disp_cap) lcp = disp_cap - 1;
    memcpy(cand, tail_raw, lcp);
    cand[lcp] = '\0';
    strip_trailing_live_punct(cand);

    size_t cur_len  = strlen(disp_tail);
    size_t cand_len = strlen(cand);
    size_t suf_off  = 0;

    if (cand_len >= cur_len && strncmp(cand, disp_tail, cur_len) == 0) {
        if (cand_len > cur_len) memcpy(disp_tail, cand, cand_len + 1);
        s->pending_rev[0] = '\0';
        s->pending_rev_count = 0;
    } else if (cur_len > 0 && utf8_content_prefix_suffix(disp_tail, cand, &suf_off)) {
        /* Monotonic content growth despite earlier punctuation toggle: keep existing
         * prefix intact (0 flicker) and append only the new confirmed tail! */
        const char *suf = cand + suf_off;
        size_t suf_len = strlen(suf);
        if (suf_len > 0 && cur_len + suf_len < disp_cap) {
            memcpy(disp_tail + cur_len, suf, suf_len + 1);
        }
        s->pending_rev[0] = '\0';
        s->pending_rev_count = 0;
    } else if (cur_len > 0 && utf8_content_prefix_suffix(cand, disp_tail, NULL)) {
        /* Tail wobble (cand is a shorter content prefix of disp_tail): hold steady unless >= 3 ticks */
        if (!diverged && s->raw_same_count >= 3) {
            memcpy(disp_tail, cand, cand_len + 1);
            s->pending_rev[0] = '\0';
            s->pending_rev_count = 0;
        }
    } else {
        size_t cur_cps  = lines_count(disp_tail, 0, cur_len);
        size_t cand_cps = lines_count(cand, 0, cand_len);
        if (cand_cps >= cur_cps + 2) {
            memcpy(disp_tail, cand, cand_len + 1);
            s->pending_rev[0] = '\0';
            s->pending_rev_count = 0;
        } else {
            if (strcmp(s->pending_rev, cand) == 0) s->pending_rev_count++;
            else { memcpy(s->pending_rev, cand, cand_len + 1); s->pending_rev_count = 1; }
            if (s->pending_rev_count >= 2) {
                memcpy(disp_tail, cand, cand_len + 1);
                s->pending_rev[0] = '\0';
                s->pending_rev_count = 0;
            }
        }
    }

    snprintf(s->prev2_raw, sizeof(s->prev2_raw), "%s", s->prev_raw);
    snprintf(s->prev_raw, sizeof(s->prev_raw), "%s", tail_raw);
}

/* The open line as the screen shows it: what the decoder has locked, and the rest. */
static void fill_step_text(const wasm_live_sess_t *s, step_view_t *out) {
    out->committed[0] = '\0';
    out->partial[0]   = '\0';
    if (!s->in_speech) return;

    size_t emit_len = s->utt_emitted_bytes;
    size_t disp_len = strlen(s->disp);
    if (emit_len > disp_len) emit_len = disp_len;
    const char *tail = s->disp + emit_len;
    const char *shown = (emit_len > 0) ? skip_leading_ws(tail) : tail;

    size_t lock_len = strlen(s->locked_str);
    size_t locked = 0;
    if (lock_len > emit_len && disp_len >= lock_len && strncmp(s->disp, s->locked_str, lock_len) == 0) {
        size_t skipped = (size_t)(shown - tail);
        if (lock_len - emit_len > skipped) locked = lock_len - emit_len - skipped;
    }
    memcpy(out->committed, shown, locked);
    out->committed[locked] = '\0';
    snprintf(out->partial, sizeof(out->partial), "%s", shown + locked);
}

static void push_fin_seg(step_view_t *out, double s_sec, double e_sec, const char *txt, size_t len) {
    if (!out || out->n_fin_segs >= WASM_MAX_FIN_SEGS || !txt || len == 0) return;
    const char *p = txt;
    size_t rem = len;
    while (rem > 0) {
        uint32_t cp = 0;
        size_t adv = utf8_next_cp(p, 0, &cp);
        if (!is_ws_cp(cp)) break;
        p += adv;
        rem -= adv;
    }
    if (rem == 0) return;
    fin_seg_t *seg = &out->fin_segs[out->n_fin_segs++];
    seg->start_sec = s_sec;
    seg->end_sec   = (e_sec > s_sec) ? e_sec : (s_sec + 0.05);
    if (rem >= sizeof(seg->text)) rem = sizeof(seg->text) - 1;
    memcpy(seg->text, p, rem);
    seg->text[rem] = '\0';
}

static int estimate_mid_utt_split_sample(const wasm_live_sess_t *s,
                                         size_t punct_cp_pos, size_t total_cp_len);

/* Emit a finalized utterance into out->fin_segs[], cut into lines by lines_cut().
 * Times come from the native aux_ctc word timing (80 ms). Without it: Silero VAD onset and offset
 * (removes the preroll and the silence at the end) and the VAD dips nearest to the cuts. */
static void emit_finalized_segments(wasm_live_sess_t *s, const char *text,
                                    size_t tail_base_off, bool trim_end_vad,
                                    step_view_t *out) {
    if (!text || !text[0]) return;
    size_t len = strlen(text);

    /* Compute Silero VAD voiced bounds for clean preroll/trailing-silence trimming */
    float hold_thresh = s->music_filter ? (s->vad_thresh * 0.65f) : 0.22f;
    int first_voiced = -1;
    int last_voiced  = -1;
    for (int k = 0; k < s->n_frame_vad; k++) {
        int fs = s->frame_vad_sample_off + k * (int)Q3A_VAD_FRAME_SAMPLES;
        if (fs + (int)Q3A_VAD_FRAME_SAMPLES <= s->utt_seg_audio_offset) continue;
        if (s->frame_vad[k] >= hold_thresh) {
            if (first_voiced < 0) first_voiced = fs;
            last_voiced = fs + (int)Q3A_VAD_FRAME_SAMPLES;
        }
    }

    /* Suppress ultra-short <= 2-char SFX/gasp blips (<= 3 voiced 32 ms VAD frames = 96 ms) when music_filter is ON */
    if (s->music_filter && s->utt_emitted_bytes == 0 && s->n_frame_vad > 0 &&
        lines_count(text, 0, len) <= 2) {
        int voiced_frames = 0;
        for (int k = 0; k < s->n_frame_vad; k++) {
            if (s->frame_vad[k] >= hold_thresh) voiced_frames++;
        }
        if (voiced_frames <= 3) {
            out->finalized_text[0] = '\0';
            out->n_fin_segs = 0;
            return;
        }
    }

    uint64_t seg_start = (s->utt_emitted_bytes > 0) ? s->utt_seg_start_sample : s->utt_start_sample;
    if (s->utt_emitted_bytes == 0 && first_voiced > 0 && first_voiced < s->utt_len) {
        seg_start = s->utt_start_sample + (uint64_t)first_voiced;
    }
    uint64_t utt_end = s->utt_start_sample + (uint64_t)s->utt_len;
    if (trim_end_vad && last_voiced > 0 && last_voiced < s->utt_len) {
        uint64_t trimmed_end = s->utt_start_sample + (uint64_t)last_voiced;
        if (trimmed_end > seg_start + 800u) utt_end = trimmed_end;
    }

    double full_s = (double)seg_start / 16000.0;
    double full_e = (double)utt_end / 16000.0;
    if (full_e <= full_s) full_e = full_s + 0.05;

    snprintf(out->finalized_text, sizeof(out->finalized_text), "%s", text);
    out->finalized_start_sec = full_s;
    out->finalized_end_sec   = full_e;
    out->n_fin_segs = 0;

    lines_line_t lines[WASM_MAX_FIN_SEGS] = {{0, len, 0.0f, 0.0f, false}};
    lines_word_t words[C2A_CTC_MAX_TOKS];
    float turns[C2A_CTC_MAX_TOKS];
    int n_lines = 1, n_words = 0;
    lines_limits_t limits = {LINE_CHARS, LINE_CHARS_SPACED, (float)s->vad_silence_ms / 1000.0f, turns, 0};
    for (int i = 0; s->has_ctc_align && i < s->ctc_n_toks; i++) {
        if (s->ctc_tok_start[i] < 0.0f || s->ctc_tok_end[i] <= s->ctc_tok_start[i]) continue;
        size_t b0 = s->ctc_tok_bstart[i], b1 = s->ctc_tok_bend[i];
        if (b1 <= tail_base_off || b1 > tail_base_off + len) continue;
        b0 = (b0 > tail_base_off) ? b0 - tail_base_off : 0;
        words[n_words++] = (lines_word_t){b0, b1 - tail_base_off, s->ctc_tok_start[i], s->ctc_tok_end[i]};
    }
    for (int c = 0; s->whole_piece && c < s->n_turns; c++)
        turns[limits.n_turns++] = (float)((double)(s->turns[c] - s->utt_start_sample) / 16000.0);
    if (s->punct_split || s->whole_piece) n_lines = lines_cut(text, len, words, n_words, &limits, lines, WASM_MAX_FIN_SEGS);

    s->utt_seg_start_sample = seg_start;
    if (s->utt_emitted_bytes == 0 && first_voiced > 0) {
        s->utt_seg_audio_offset = first_voiced;
    }
    const double base = (double)s->utt_start_sample / 16000.0;
    double prev_end = full_s;
    for (int i = 0; i < n_lines; i++) {
        const lines_line_t *l = &lines[i];
        double s_sec, e_sec;
        if (l->timed) {
            s_sec = base + l->t0;
            e_sec = base + l->t1;
        } else {
            s_sec = (double)s->utt_seg_start_sample / 16000.0;
            e_sec = full_e;
            if (i + 1 < n_lines) {
                int est = estimate_mid_utt_split_sample(s, lines_count(text, l->b0, l->b1), lines_count(text, l->b0, len));
                e_sec = base + (double)est / 16000.0;
                s->utt_seg_audio_offset = est;
                s->utt_seg_start_sample = s->utt_start_sample + (uint64_t)est;
            }
        }
        if (i > 0 && s_sec < prev_end) s_sec = prev_end;
        if (e_sec <= s_sec) e_sec = s_sec + 0.05;
        push_fin_seg(out, s_sec, e_sec, text + l->b0, l->b1 - l->b0);
        prev_end = e_sec;
    }

    if (out->n_fin_segs > 0) {
        out->finalized_start_sec = out->fin_segs[0].start_sec;
        out->finalized_end_sec   = out->fin_segs[out->n_fin_segs - 1].end_sec;
    }
}

static void finalize_utterance_with_text(wasm_live_sess_t *s, const char *tail_text,
                                         step_view_t *out) {
    const char *clean = (s->utt_emitted_bytes > 0) ? skip_leading_ws(tail_text) : (tail_text ? tail_text : "");
    if (s->trailing_sil_samples > 0 && s->utt_len > 0) {
        int keep = s->trailing_sil_samples;
        if (keep > s->utt_len) keep = s->utt_len;
        if (keep > PREROLL_SAMPLES) keep = PREROLL_SAMPLES;
        if (keep > 0) {
            s->preroll_len = 0;
            append_preroll(s, s->utt_pcm + (s->utt_len - keep), keep);
        }
    }
    if (clean[0]) {
        emit_finalized_segments(s, clean, 0, true, out);
        out->finalized_utt = true;
    } else {
        out->finalized_utt = (s->utt_emitted_bytes == 0);
    }
    reset_utterance(s);
    out->speech_active = s->in_speech;
    fill_step_text(s, out);
}

static int estimate_mid_utt_split_sample(const wasm_live_sess_t *s,
                                         size_t punct_cp_pos, size_t total_cp_len) {
    float hold_thresh = s->music_filter ? (s->vad_thresh * 0.65f) : 0.22f;
    int first_voiced = -1;
    int last_voiced  = -1;
    for (int k = 0; k < s->n_frame_vad; k++) {
        int fs = s->frame_vad_sample_off + k * (int)Q3A_VAD_FRAME_SAMPLES;
        if (fs + (int)Q3A_VAD_FRAME_SAMPLES <= s->utt_seg_audio_offset) continue;
        if (s->frame_vad[k] >= hold_thresh) {
            if (first_voiced < 0) first_voiced = fs;
            last_voiced = fs + (int)Q3A_VAD_FRAME_SAMPLES;
        }
    }
    if (first_voiced < 0) first_voiced = s->utt_seg_audio_offset;
    if (last_voiced <= first_voiced) last_voiced = s->utt_len;
    if (last_voiced > s->utt_len) last_voiced = s->utt_len;

    double frac = (total_cp_len > 0) ? ((double)punct_cp_pos / (double)total_cp_len) : 0.5;
    if (frac < 0.05) frac = 0.05;
    if (frac > 0.95) frac = 0.95;
    int est = first_voiced + (int)((double)(last_voiced - first_voiced) * frac);

    /* Snap timestamp to nearest interior VAD dip (>= 96ms) within +-0.45s (conservative:
     * never hijack a pause 1-2 sentences away on rapid multi-sentence utterances). */
    int win_lo = est - (int)(0.45 * 16000.0);
    int win_hi = est + (int)(0.45 * 16000.0);
    if (win_lo < first_voiced + 5600) win_lo = first_voiced + 5600;
    if (win_hi > last_voiced - 3200)  win_hi = last_voiced - 3200;

    if (win_lo < win_hi) {
        int best_dip = -1;
        double best_score = 1e30;
        int k = 0;
        bool seen_voiced = false;
        while (k < s->n_frame_vad) {
            int fs = s->frame_vad_sample_off + k * (int)Q3A_VAD_FRAME_SAMPLES;
            if (fs + (int)Q3A_VAD_FRAME_SAMPLES <= s->utt_seg_audio_offset) { k++; continue; }
            if (s->frame_vad[k] >= 0.28f) { seen_voiced = true; k++; continue; }
            int r0 = k;
            while (k < s->n_frame_vad && s->frame_vad[k] < 0.28f) k++;
            int r1 = k;
            int run_frames = r1 - r0;
            bool voiced_after = false;
            for (int j = r1; j < s->n_frame_vad; j++) {
                if (s->frame_vad[j] >= hold_thresh) { voiced_after = true; break; }
            }
            if (seen_voiced && voiced_after && run_frames >= 3) {
                int best_f = r0 + run_frames / 2;
                double best_r = 1e30;
                int f_lo = (run_frames >= 5) ? (r0 + 1) : r0;
                int f_hi = (run_frames >= 5) ? (r1 - 1) : r1;
                for (int f = f_lo; f < f_hi; f++) {
                    int s_off = s->frame_vad_sample_off + f * (int)Q3A_VAD_FRAME_SAMPLES;
                    if (s_off + (int)Q3A_VAD_FRAME_SAMPLES <= s->utt_len) {
                        double r = frame_rms_d(s->utt_pcm, s_off, (int)Q3A_VAD_FRAME_SAMPLES);
                        if (r < best_r) { best_r = r; best_f = f; }
                    }
                }
                int dip_pos = s->frame_vad_sample_off + best_f * (int)Q3A_VAD_FRAME_SAMPLES +
                              (int)(Q3A_VAD_FRAME_SAMPLES / 2);
                if (dip_pos >= win_lo && dip_pos <= win_hi) {
                    double dist_sec = fabs((double)(dip_pos - est)) / 16000.0;
                    double dur_sec  = (double)(run_frames * 32) / 1000.0;
                    if (dur_sec > 0.40) dur_sec = 0.40;
                    double sc = dist_sec - 0.35 * dur_sec;
                    if (sc < best_score) { best_score = sc; best_dip = dip_pos; }
                }
            }
        }
        if (best_dip > 0) return best_dip;
    }

    if (est < s->utt_seg_audio_offset) est = s->utt_seg_audio_offset;
    if (est > s->utt_len) est = s->utt_len;
    return est;
}

static void handle_mid_utt_text_flush(wasm_live_sess_t *s, size_t punct_end,
                                      const char *raw_text, step_view_t *out) {
    size_t emit_off = s->utt_emitted_bytes;
    if (punct_end <= emit_off || punct_end > strlen(s->disp)) return;

    char raw_seg[2048];
    size_t seg_len = punct_end - emit_off;
    if (seg_len >= sizeof(raw_seg)) seg_len = sizeof(raw_seg) - 1;
    memcpy(raw_seg, s->disp + emit_off, seg_len);
    raw_seg[seg_len] = '\0';
    const char *sent_clean = (emit_off > 0) ? skip_leading_ws(raw_seg) : raw_seg;

    size_t punct_cp_pos = lines_count(s->disp, emit_off, punct_end);
    size_t total_cp_len = lines_count(s->disp, emit_off, strlen(s->disp));
    int est_sample = estimate_mid_utt_split_sample(s, punct_cp_pos, total_cp_len);

    snprintf(out->finalized_text, sizeof(out->finalized_text), "%s", sent_clean);
    out->finalized_start_sec = (double)s->utt_seg_start_sample / 16000.0;
    out->finalized_end_sec   = (double)(s->utt_start_sample + (uint64_t)est_sample) / 16000.0;
    out->finalized_utt = true;

    /* No word times yet: a long sentence is cut by its letters, and its time is shared out by length. */
    const size_t sent_len = strlen(sent_clean), sent_chars = lines_count(sent_clean, 0, sent_len);
    const double from = out->finalized_start_sec, dur = out->finalized_end_sec - from;
    lines_line_t lines[WASM_MAX_FIN_SEGS];
    lines_limits_t limits = {LINE_CHARS, LINE_CHARS_SPACED, (float)s->vad_silence_ms / 1000.0f, NULL, 0};
    int n_lines = lines_cut(sent_clean, sent_len, NULL, 0, &limits, lines, WASM_MAX_FIN_SEGS);
    out->n_fin_segs = 0;
    for (int i = 0; n_lines > 1 && dur > 0.0 && i < n_lines; i++)
        push_fin_seg(out, from + dur * (double)lines_count(sent_clean, 0, lines[i].b0) / (double)sent_chars,
                     from + dur * (double)lines_count(sent_clean, 0, lines[i].b1) / (double)sent_chars,
                     sent_clean + lines[i].b0, lines[i].b1 - lines[i].b0);

    s->utt_emitted_bytes = punct_end;
    if (punct_end < sizeof(s->utt_emitted_str)) {
        memcpy(s->utt_emitted_str, s->disp, punct_end);
        s->utt_emitted_str[punct_end] = '\0';
    }
    s->utt_seg_start_sample = s->utt_start_sample + (uint64_t)est_sample;
    s->utt_seg_audio_offset = est_sample;

    /* Lock decoder prefix tokens up to s->utt_emitted_str if aligned cleanly */
    if (s->n_prev_toks > s->n_locked_toks) {
        for (int k = s->n_locked_toks + 1; k <= s->n_prev_toks; k++) {
            char tmp[2048];
            int w = decode_cohere_toks_impl(s->tok_pieces, s->vocab_size, s->tok_pool, s->tok_pool_len,
                                            s->prev_toks, k, tmp, (int)sizeof(tmp));
            if (w == (int)punct_end && utf8_ends_complete(tmp, (size_t)w) &&
                memcmp(tmp, s->utt_emitted_str, punct_end) == 0) {
                s->n_locked_toks = k;
                memcpy(s->locked_str, tmp, (size_t)w + 1);
                break;
            }
            if (w > (int)punct_end) break;
        }
    }

    snprintf(s->prev_raw, sizeof(s->prev_raw), "%s", s->disp + punct_end);
    s->raw_same_count = 1;
    s->pending_rev[0] = '\0';
    s->pending_rev_count = 0;
    s->mid_punct_prefix[0] = '\0';
    s->mid_punct_stable_count = 0;

    const char *new_tail_raw = raw_text ? skip_leading_ws(slice_after_emitted(s, raw_text)) : "";
    if (new_tail_raw[0] && lines_ends_sentence(new_tail_raw, strlen(new_tail_raw))) {
        snprintf(s->prev_punct_text, sizeof(s->prev_punct_text), "%s", new_tail_raw);
        if (s->punct_stable_count < 1) s->punct_stable_count = 1;
    } else {
        s->prev_punct_text[0] = '\0';
        s->punct_stable_count = 0;
    }
}

/* ============================================================================
 * What JavaScript gets back
 * ============================================================================ */

static const char *format_live_response_json(wasm_live_sess_t *s, const step_view_t *st, bool force_final) {
    char num[384];
    bool has_pre  = s->pre_finalized_utt && s->pre_finalized_text[0] != '\0';
    bool has_cur  = st->finalized_utt && st->finalized_text[0] != '\0';
    bool eff_final = force_final || st->finalized_utt || s->pre_finalized_utt;

    sb_reset(&s->json);
    sb_puts(&s->json, "{\"action\":0,\"committed\":"); sb_json_str(&s->json, st->committed);
    sb_puts(&s->json, ",\"partial\":");                sb_json_str(&s->json, st->partial);
    sb_puts(&s->json, ",\"finalized\":[");
    bool wrote_fin = false;
    if (has_pre) {
        snprintf(num, sizeof(num), "{\"start\":%.3f,\"end\":%.3f,\"text\":",
                 s->pre_finalized_start_sec, s->pre_finalized_end_sec);
        sb_puts(&s->json, num);
        sb_json_str(&s->json, s->pre_finalized_text);
        sb_puts(&s->json, "}");
        wrote_fin = true;
    }
    if (has_cur) {
        if (st->n_fin_segs > 0) {
            for (int i = 0; i < st->n_fin_segs; i++) {
                if (wrote_fin) sb_puts(&s->json, ",");
                snprintf(num, sizeof(num), "{\"start\":%.3f,\"end\":%.3f,\"text\":",
                         st->fin_segs[i].start_sec, st->fin_segs[i].end_sec);
                sb_puts(&s->json, num);
                sb_json_str(&s->json, st->fin_segs[i].text);
                sb_puts(&s->json, "}");
                wrote_fin = true;
            }
        } else {
            if (wrote_fin) sb_puts(&s->json, ",");
            snprintf(num, sizeof(num), "{\"start\":%.3f,\"end\":%.3f,\"text\":",
                     st->finalized_start_sec, st->finalized_end_sec);
            sb_puts(&s->json, num);
            sb_json_str(&s->json, st->finalized_text);
            sb_puts(&s->json, "}");
            wrote_fin = true;
        }
    }
    snprintf(num, sizeof(num), "],\"is_speech\":%s,\"is_final\":%s,\"vad_prob\":%.3f,\"stream_sec\":%.3f}",
             st->speech_active ? "true" : "false", eff_final ? "true" : "false",
             st->vad_prob, (double)s->total_samples / 16000.0);
    sb_puts(&s->json, num);
    return s->json.buf;
}

static const char *prepare_gpu_plan(wasm_live_sess_t *s, wasm_live_action_t action,
                                    pending_fin_kind_t fin_kind) {
    int L0 = c2a_compute_mel_incremental(s->utt_pcm, s->utt_len, s->mel_fb,
                                         s->raw_mel_buf, &s->raw_mel_valid, s->mel_buf);
    if (L0 <= 0) {
        /* Fallback if somehow too short */
        step_view_t *st = &s->step_scratch;
        memset(st, 0, sizeof(*st));
        st->speech_active = s->in_speech;
        st->vad_prob = s->last_vad_prob;
        fill_step_text(s, st);
        clear_pending_handoff(s);
        return format_live_response_json(s, st, fin_kind == FIN_MANUAL_FINISH);
    }

    s->plan.action         = (int32_t)action;
    s->plan.mel_ptr        = (uint32_t)(uintptr_t)s->mel_buf;
    s->plan.T_mel          = (int32_t)L0;
    s->plan.draft_toks_ptr = (uint32_t)(uintptr_t)s->draft_toks;
    s->plan.n_draft        = (int32_t)s->n_draft;
    s->plan.n_locked       = (int32_t)s->n_locked_toks;
    s->plan.lang_tok       = (int32_t)s->lang_tok;
    s->plan.clean_mode     = s->clean_mode ? 1 : 0;
    s->plan.vad_prob       = s->last_vad_prob;

    s->pending_fin_kind = fin_kind;
    s->awaiting_gpu     = true;
    return (action == WASM_ACT_RUN_GPU) ? "{\"action\":1}" : "{\"action\":2}";
}

/* One 32 ms frame (vad_rem), ending at frame_end, for the detector of speaker changes.
 * True if the speaker changed at *cut (absolute sample). */
static bool push_speaker_frame(wasm_live_sess_t *s, uint64_t frame_end, int active, uint64_t *cut) {
    if (!s->spk_change || !s->diar_ctx) return false;
    const uint64_t n = Q3A_VAD_FRAME_SAMPLES;
    return c2a_diar_stream_push(s->diar_ctx, s->vad_rem, (int)n, (frame_end >= n) ? frame_end - n : 0, active,
                                s->utt_start_sample, s->utt_len, cut) != 0;
}

/* One frame (vad_rem) outside of speech: it opens an utterance, with the sound just before it, or
 * becomes part of that earlier sound. */
static void idle_frame(wasm_live_sess_t *s, float prob, float enter_thresh, uint64_t frame_end) {
    if (prob >= enter_thresh) s->vad_onset_run++;
    else s->vad_onset_run = 0;
    bool enter_now = s->music_filter ? (s->vad_onset_run >= 2 || prob >= 0.75f)
                                     : (prob >= enter_thresh);
    if (enter_now) {
        s->in_speech = true;
        s->utt_max_vad = prob;
        s->vad_onset_run = 0;
        s->trailing_sil_samples = 0;
        s->punct_dirty_audio = true;
        uint64_t back = (uint64_t)(s->preroll_len + (int)Q3A_VAD_FRAME_SAMPLES);
        s->utt_start_sample = (frame_end > back) ? (frame_end - back) : 0;
        s->utt_seg_start_sample = s->utt_start_sample;
        s->utt_seg_audio_offset = 0;
        s->frame_vad_sample_off = s->preroll_len;
        s->n_frame_vad = 0;
        append_utt_pcm(s, s->preroll, s->preroll_len);
        append_utt_pcm(s, s->vad_rem, (int)Q3A_VAD_FRAME_SAMPLES);
        if (s->n_frame_vad < WASM_MAX_VAD_FRAMES) s->frame_vad[s->n_frame_vad++] = prob;
        s->preroll_len = 0;
    } else {
        append_preroll(s, s->vad_rem, (int)Q3A_VAD_FRAME_SAMPLES);
    }
    push_speaker_frame(s, frame_end, 0, NULL);
}

/* Replay deferred tail PCM of the current chunk after a mid-chunk VAD silence or speaker-change finalize */
static void replay_deferred_pcm(wasm_live_sess_t *s) {
    if (s->deferred_len <= 0 || !s->deferred_pcm) return;

    const float *pcm = s->deferred_pcm;
    const int n_samples = s->deferred_len;
    float chunk_max_vad = s->pending_chunk_max_vad;

    int off = 0;
    while (off < n_samples) {
        int need = (int)Q3A_VAD_FRAME_SAMPLES - s->vad_rem_len;
        int take = (n_samples - off < need) ? (n_samples - off) : need;
        memcpy(s->vad_rem + s->vad_rem_len, pcm + off, (size_t)take * sizeof(float));
        s->vad_rem_len += take;
        off += take;

        if (s->vad_rem_len == (int)Q3A_VAD_FRAME_SAMPLES) {
            float prob = q3a_vad_step(s->vad, &s->vad_st, s->vad_rem);
            if (prob > chunk_max_vad) chunk_max_vad = prob;
            float enter_thresh = s->music_filter ? s->vad_thresh : 0.22f;
            float hold_thresh  = s->music_filter ? (s->vad_thresh * 0.65f) : 0.22f;

            if (!s->in_speech) {
                idle_frame(s, prob, enter_thresh, s->total_samples - (uint64_t)(n_samples - off));
            } else {
                if (prob > s->utt_max_vad) s->utt_max_vad = prob;
                append_utt_pcm(s, s->vad_rem, (int)Q3A_VAD_FRAME_SAMPLES);
                if (s->n_frame_vad < WASM_MAX_VAD_FRAMES) s->frame_vad[s->n_frame_vad++] = prob;
                if (prob >= hold_thresh) {
                    s->trailing_sil_samples = 0;
                    s->punct_dirty_audio = true;
                } else {
                    s->trailing_sil_samples += (int)Q3A_VAD_FRAME_SAMPLES;
                }
                push_speaker_frame(s, s->total_samples - (uint64_t)(n_samples - off), 0, NULL);
            }
            s->vad_rem_len = 0;
        }
    }

    if (chunk_max_vad >= 0.0f) s->last_vad_prob = chunk_max_vad;
    s->deferred_len = 0;
}

/* ============================================================================
 * Metadata loader ("C2WM" v1 meta.bin, see engine/pack/web_format.md)
 * ============================================================================ */

static bool load_meta_into_session(wasm_live_sess_t *s, const uint8_t *meta, size_t len) {
    if (!meta || len < 64) return false;

    _Static_assert(sizeof(c2wm_header_t) == 64u, "c2wm_header_t must be 64 bytes");
    c2wm_header_t mh;
    memcpy(&mh, meta, sizeof(mh));
    const size_t pieces_bytes = (size_t)mh.vocab_size * sizeof(c2af_tok_piece_t);
    const size_t pool_len     = (size_t)mh.tok_pool_bytes;
    if (mh.magic != WASM_META_MAGIC || mh.version != 1u ||
        mh.mel_bins != C2AF_MEL_BINS || mh.fft_bins != C2AF_FFT_BINS || mh.mel_fb_bytes != WASM_MEL_FB_BYTES ||
        mh.vocab_size == 0 || mh.vocab_size > 65536u || mh.tok_pieces_bytes != pieces_bytes ||
        (size_t)mh.mel_fb_off + (size_t)mh.mel_fb_bytes > len ||
        (size_t)mh.tok_pieces_off + pieces_bytes > len ||
        (size_t)mh.tok_pool_off + pool_len > len) {
        return false;
    }

    s->mel_fb     = (float *)malloc(WASM_MEL_FB_BYTES);
    s->tok_pieces = (c2af_tok_piece_t *)malloc(pieces_bytes);
    s->tok_pool   = (char *)malloc(pool_len + 1u);
    if (!s->mel_fb || !s->tok_pieces || !s->tok_pool) return false;

    memcpy(s->mel_fb,     meta + mh.mel_fb_off,     WASM_MEL_FB_BYTES);
    memcpy(s->tok_pieces, meta + mh.tok_pieces_off, pieces_bytes);
    memcpy(s->tok_pool,   meta + mh.tok_pool_off,   pool_len);
    s->tok_pool[pool_len] = '\0';
    s->vocab_size   = (int)mh.vocab_size;
    s->tok_pool_len = pool_len;
    return true;
}

/* ============================================================================
 * Exported Public WASM API
 * ============================================================================ */

WASM_EXPORT void *wasm_alloc(size_t bytes) {
    return malloc(bytes > 0 ? bytes : 1u);
}

WASM_EXPORT void wasm_free(void *ptr) {
    free(ptr);
}

WASM_EXPORT wasm_live_sess_t *wasm_session_create(const uint8_t *vad_ptr, size_t vad_len,
                                                  const uint8_t *meta_ptr, size_t meta_len,
                                                  const char *opts_json) {
    wasm_live_sess_t *s = (wasm_live_sess_t *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    s->lang_tok       = C2AF_TOK_JA;
    s->agree_steps    = 2;
    s->kanji_backoff  = 1;
    s->vad_thresh     = 0.35f;
    s->vad_silence_ms = 650;
    s->music_filter   = true;
    s->spk_change     = true;
    wasm_session_set_opts_json(s, opts_json);

    s->vad              = q3a_vad_model_load_mem(vad_ptr, vad_len);
    s->utt_pcm          = (float *)malloc((size_t)WASM_LIVE_MAX_UTT_SAMPLES * sizeof(float));
    s->raw_mel_buf      = (float *)malloc((size_t)WASM_LIVE_MAX_MEL_FRAMES * C2AF_MEL_BINS * sizeof(float));
    s->mel_buf          = (float *)malloc((size_t)WASM_LIVE_MAX_MEL_FRAMES * C2AF_MEL_BINS * sizeof(float));
    s->pcm_staging      = (float *)malloc((size_t)WASM_PCM_STAGING_CAP * sizeof(float));
    s->out_toks_staging = (int32_t *)malloc((size_t)WASM_OUT_TOKS_CAP * sizeof(int32_t));
    sb_init(&s->json, 16384);
    if (!load_meta_into_session(s, meta_ptr, meta_len) || !s->vad || !s->utt_pcm || !s->raw_mel_buf ||
        !s->mel_buf || !s->pcm_staging || !s->out_toks_staging || !s->json.buf) {
        wasm_session_destroy(s);
        return NULL;
    }
    wasm_session_reset(s);
    return s;
}

WASM_EXPORT void wasm_session_set_opts_json(wasm_live_sess_t *s, const char *opts_json) {
    if (!s || !opts_json) return;
    int iv = 0;
    float fv = 0.0f;
    if (json_get_bool_or_int(opts_json, "music_filter", &iv)) s->music_filter = (iv > 0);
    if (json_get_bool_or_int(opts_json, "spk_change", &iv))   s->spk_change = (iv > 0);
    if (json_get_bool_or_int(opts_json, "punct_split", &iv)) {
        s->punct_split = (iv > 0);
        if (!s->punct_split) {
            s->prev_punct_text[0] = '\0';
            s->punct_stable_count = 0;
            s->mid_punct_prefix[0] = '\0';
            s->mid_punct_stable_count = 0;
        }
    }
    if (json_get_bool_or_int(opts_json, "vad_silence_ms", &iv) && iv > 0) s->vad_silence_ms = iv;
    if (json_get_float(opts_json, "vad_thresh", &fv) && fv > 0.0f && fv < 1.0f) s->vad_thresh = fv;
    if (json_get_bool_or_int(opts_json, "agree_steps", &iv) && iv > 0) s->agree_steps = (iv > 4) ? 4 : iv;
    if (json_get_bool_or_int(opts_json, "kanji_backoff", &iv)) s->kanji_backoff = (iv < 0) ? 0 : (iv > 3) ? 3 : iv;

    const int  old_lang = s->lang_tok;
    const bool old_clean = s->clean_mode;
    if (json_get_bool_or_int(opts_json, "lang_tok", &iv) && iv > 0) s->lang_tok = iv;
    if (json_get_bool_or_int(opts_json, "clean_mode", &iv)) s->clean_mode = (iv > 0);
    if (s->lang_tok != old_lang || s->clean_mode != old_clean) { /* another prompt: the draft no longer fits */
        s->n_draft = 0;
        s->n_prev_toks = 0;
        s->n_locked_toks = 0;
        s->locked_str[0] = '\0';
    }
}

WASM_EXPORT void wasm_session_reset(wasm_live_sess_t *s) {
    if (!s) return;
    q3a_vad_state_reset(&s->vad_st);
    s->vad_rem_len = 0;
    s->last_vad_prob = 0.0f;
    s->preroll_len = 0;
    s->total_samples = 0;
    s->utt_start_sample = 0;
    if (s->diar_ctx) c2a_diar_ctx_reset(s->diar_ctx);
    reset_utterance(s);
    clear_pending_handoff(s);
}

WASM_EXPORT void wasm_session_destroy(wasm_live_sess_t *s) {
    if (!s) return;
    q3a_vad_model_free(s->vad);
    c2a_diar_ctx_destroy(s->diar_ctx);
    free(s->mel_fb);
    free(s->tok_pieces);
    free(s->tok_pool);
    free(s->utt_pcm);
    free(s->raw_mel_buf);
    free(s->mel_buf);
    free(s->pcm_staging);
    free(s->out_toks_staging);
    free(s->carry_pcm);
    free(s->deferred_pcm);
    sb_free(&s->json);
    free(s);
}

WASM_EXPORT float *wasm_session_pcm_buf(wasm_live_sess_t *s) {
    return s ? s->pcm_staging : NULL;
}

WASM_EXPORT int wasm_session_pcm_cap(const wasm_live_sess_t *s) {
    return s ? WASM_PCM_STAGING_CAP : 0;
}

WASM_EXPORT int32_t *wasm_session_out_toks_buf(wasm_live_sess_t *s) {
    return s ? s->out_toks_staging : NULL;
}

WASM_EXPORT int wasm_session_out_toks_cap(const wasm_live_sess_t *s) {
    return s ? WASM_OUT_TOKS_CAP : 0;
}

/* ---- Two-Phase Live Streaming Loop ---- */

WASM_EXPORT const char *wasm_live_ingest(wasm_live_sess_t *s, const float *pcm, int n_samples) {
    if (!s) return "{\"action\":0,\"error\":\"null_session\"}";

    clear_pending_handoff(s);

    step_view_t *st = &s->step_scratch;
    memset(st, 0, sizeof(*st));

    const int sil_limit = (s->vad_silence_ms * 16000) / 1000;

    if (pcm && n_samples > 0) s->total_samples += (uint64_t)n_samples;

    if (pcm && n_samples > 0) {
        float chunk_max_vad = -1.0f;
        int off = 0;
        while (off < n_samples) {
            int need = (int)Q3A_VAD_FRAME_SAMPLES - s->vad_rem_len;
            int take = (n_samples - off < need) ? (n_samples - off) : need;
            memcpy(s->vad_rem + s->vad_rem_len, pcm + off, (size_t)take * sizeof(float));
            s->vad_rem_len += take;
            off += take;

            if (s->vad_rem_len == (int)Q3A_VAD_FRAME_SAMPLES) {
                float prob = q3a_vad_step(s->vad, &s->vad_st, s->vad_rem);
                if (prob > chunk_max_vad) chunk_max_vad = prob;
                float enter_thresh = s->music_filter ? s->vad_thresh : 0.22f;
                float hold_thresh  = s->music_filter ? (s->vad_thresh * 0.65f) : 0.22f;

                if (!s->in_speech) {
                    idle_frame(s, prob, enter_thresh, s->total_samples - (uint64_t)(n_samples - off));
                } else {
                    if (prob > s->utt_max_vad) s->utt_max_vad = prob;
                    append_utt_pcm(s, s->vad_rem, (int)Q3A_VAD_FRAME_SAMPLES);
                    if (s->n_frame_vad < WASM_MAX_VAD_FRAMES) s->frame_vad[s->n_frame_vad++] = prob;

                    if (prob >= hold_thresh) {
                        s->trailing_sil_samples = 0;
                        s->punct_dirty_audio = true;
                    } else {
                        s->trailing_sil_samples += (int)Q3A_VAD_FRAME_SAMPLES;
                        if (s->punct_split &&
                            !st->finalized_utt &&
                            !s->punct_dirty_audio &&
                            s->punct_stable_count >= 2 &&
                            s->prev_punct_text[0] &&
                            s->utt_len >= 16000 &&
                            s->trailing_sil_samples >= PUNCT_SILENCE_SAMPLES) {
                            /* Mechanism (A) early-finalize with ZERO extra GPU pass! */
                            finalize_utterance_with_text(s, s->prev_punct_text, st);
                            if (st->finalized_utt && st->finalized_text[0]) {
                                s->pre_finalized_utt = true;
                                snprintf(s->pre_finalized_text, sizeof(s->pre_finalized_text), "%s", st->finalized_text);
                                s->pre_finalized_start_sec = st->finalized_start_sec;
                                s->pre_finalized_end_sec   = st->finalized_end_sec;
                            }
                            append_preroll(s, s->vad_rem, (int)Q3A_VAD_FRAME_SAMPLES);
                            s->vad_rem_len = 0;
                            continue;
                        } else if (s->trailing_sil_samples >= sil_limit) {
                            /* VAD silence finalize: hand off to GPU Phase 2, deferring chunk tail */
                            if (s->utt_len >= 320) {
                                if (chunk_max_vad >= 0.0f) s->last_vad_prob = chunk_max_vad;
                                s->pending_chunk_max_vad = chunk_max_vad;
                                memcpy(s->pending_preroll_frame, s->vad_rem,
                                       Q3A_VAD_FRAME_SAMPLES * sizeof(float));
                                s->has_pending_preroll_frame = true;
                                s->vad_rem_len = 0;
                                save_deferred_pcm(s, pcm + off, n_samples - off);
                                return prepare_gpu_plan(s, WASM_ACT_RUN_GPU_FINALIZE, FIN_VAD_SILENCE);
                            } else {
                                reset_utterance(s);
                                append_preroll(s, s->vad_rem, (int)Q3A_VAD_FRAME_SAMPLES);
                                s->vad_rem_len = 0;
                                continue;
                            }
                        }
                    }

                    int split = 0;
                    uint64_t cut = 0;
                    if (push_speaker_frame(s, s->total_samples - (uint64_t)(n_samples - off), 1, &cut) &&
                        cut > s->utt_start_sample + 3500u && cut < s->utt_start_sample + (uint64_t)s->utt_len)
                        split = (int)(cut - s->utt_start_sample);
                    if (!st->finalized_utt && split > 0 && split < s->utt_len) {
                        /* Retroactive speaker-change split! Save Speaker B carry + chunk tail. */
                        int carry_len = s->utt_len - split;
                        save_carry_pcm(s, s->utt_pcm + split, carry_len);
                        s->carry_utt_start_sample = s->utt_start_sample + (uint64_t)split;
                        s->carry_prob = prob;
                        s->carry_n_vad = 0;
                        s->carry_vad_off = 0;
                        for (int k = 0; k < s->n_frame_vad; k++) {
                            int fpos = s->frame_vad_sample_off + k * (int)Q3A_VAD_FRAME_SAMPLES;
                            if (fpos >= split) {
                                if (s->carry_n_vad == 0) s->carry_vad_off = fpos - split;
                                if (s->carry_n_vad < WASM_MAX_VAD_FRAMES) s->carry_vad[s->carry_n_vad++] = s->frame_vad[k];
                            }
                        }
                        /* Truncate Speaker A and clamp incremental mel cache safely */
                        s->utt_len = split;
                        {
                            int keep_f = (split > 256) ? ((split - 256 - 1) / 160 + 1) : 0;
                            if (s->raw_mel_valid > keep_f) s->raw_mel_valid = keep_f;
                        }
                        s->n_locked_toks = 0;
                        s->n_draft = 0;
                        s->n_prev_toks = 0;
                        s->locked_str[0] = '\0';

                        if (chunk_max_vad >= 0.0f) s->last_vad_prob = chunk_max_vad;
                        s->pending_chunk_max_vad = chunk_max_vad;
                        s->vad_rem_len = 0;
                        save_deferred_pcm(s, pcm + off, n_samples - off);
                        return prepare_gpu_plan(s, WASM_ACT_RUN_GPU_FINALIZE, FIN_SPK_SPLIT);
                    }
                }
                s->vad_rem_len = 0;
            }
        }
        if (chunk_max_vad >= 0.0f) s->last_vad_prob = chunk_max_vad;
        st->vad_prob = s->last_vad_prob;
    } else {
        st->vad_prob = s->last_vad_prob;
    }

    /* Forced energy-minimum split if utterance gets too long */
    if (s->in_speech && s->utt_len >= MAX_UTT_SAMPLES) {
        int split = find_quiet_split(s->utt_pcm, s->utt_len - 3 * 16000, s->utt_len);
        int carry_len = s->utt_len - split;
        if (carry_len > 0) {
            save_carry_pcm(s, s->utt_pcm + split, carry_len);
            s->carry_utt_start_sample = s->utt_start_sample + (uint64_t)split;
            s->carry_prob = 0.85f;
            s->carry_n_vad = 0;
            s->carry_vad_off = 0;
        }
        s->utt_len = split;
        {
            int keep_f = (split > 256) ? ((split - 256 - 1) / 160 + 1) : 0;
            if (s->raw_mel_valid > keep_f) s->raw_mel_valid = keep_f;
        }
        s->n_locked_toks = 0;
        s->n_draft = 0;
        s->n_prev_toks = 0;
        s->locked_str[0] = '\0';
        return prepare_gpu_plan(s, WASM_ACT_RUN_GPU_FINALIZE, FIN_MAX_UTT_SPLIT);
    }

    if (s->in_speech && s->utt_len >= 320) {
        return prepare_gpu_plan(s, WASM_ACT_RUN_GPU, FIN_NONE);
    }

    /* VAD idle or early-finalized with no open speech */
    if (!st->finalized_utt) {
        fill_step_text(s, st);
    } else {
        /* Early-finalized already filled st; avoid duplicating in pre_finalized */
        s->pre_finalized_utt = false;
        s->pre_finalized_text[0] = '\0';
    }
    st->speech_active = s->in_speech;
    st->vad_prob = s->last_vad_prob;
    return format_live_response_json(s, st, false);
}

WASM_EXPORT const char *wasm_live_commit_gpu(wasm_live_sess_t *s,
                                             const int32_t *out_toks_ptr, int n_gen,
                                             float tok0_prob, float tok0_ent) {
    if (!s) return "{\"action\":0,\"error\":\"null_session\"}";

    step_view_t *st = &s->step_scratch;
    memset(st, 0, sizeof(*st));

    if (!s->awaiting_gpu) {
        st->speech_active = s->in_speech;
        st->vad_prob = s->last_vad_prob;
        fill_step_text(s, st);
        return format_live_response_json(s, st, false);
    }

    pending_fin_kind_t fin_kind = s->pending_fin_kind;
    bool finalize = (fin_kind != FIN_NONE);

    if (n_gen < 0) n_gen = 0;
    if (n_gen > WASM_OUT_TOKS_CAP) n_gen = WASM_OUT_TOKS_CAP;

    /* Neutral defaults if caller didn't supply step-0 logit stats */
    if (tok0_prob < 0.0f) tok0_prob = 1.0f;
    if (tok0_ent  < 0.0f) tok0_ent  = 0.0f;

    char raw_text[2048];
    raw_text[0] = '\0';

    if (n_gen > 0 && out_toks_ptr) {
        int n_span = (finalize && s->has_ctc_align && n_gen <= C2A_CTC_MAX_TOKS) ? n_gen : 0;
        decode_cohere_toks_spans(s->tok_pieces, s->vocab_size, s->tok_pool, s->tok_pool_len,
                                 out_toks_ptr, n_gen, raw_text, (int)sizeof(raw_text),
                                 n_span > 0 ? s->ctc_tok_bstart : NULL,
                                 n_span > 0 ? s->ctc_tok_bend   : NULL);
        if (n_span > 0 && n_span != s->ctc_n_toks) s->has_ctc_align = false;

        /* Music / noise hallucination filter + ultra-short SFX blip guard */
        bool music_halluc = false;
        if (s->music_filter && !s->speech_confirmed && raw_text[0]) {
            bool filler = is_music_filler_text(raw_text);
            if (tok0_ent >= 0.95f && tok0_prob < 0.78f && n_gen <= 8) {
                music_halluc = true;
            } else if (filler) {
                if (s->utt_max_vad >= 0.80f && tok0_ent < 0.50f && tok0_prob >= 0.88f) {
                    s->speech_confirmed = true;
                } else {
                    music_halluc = true;
                }
            } else if (tok0_ent < 0.90f || n_gen >= 9) {
                s->speech_confirmed = true;
            }
        }
        if (!music_halluc && finalize && s->music_filter && s->utt_emitted_bytes == 0 && raw_text[0] &&
            s->n_frame_vad > 0) {
            size_t content_cps = lines_count(raw_text, 0, strlen(raw_text));
            if (content_cps <= 2) {
                float hold_t = s->vad_thresh * 0.65f;
                int voiced_frames = 0;
                for (int k = 0; k < s->n_frame_vad; k++) {
                    if (s->frame_vad[k] >= hold_t) voiced_frames++;
                }
                if (voiced_frames <= 3) {
                    music_halluc = true;
                }
            }
        }

        if (music_halluc) {
            raw_text[0] = '\0';
            s->n_draft = 0;
            if (!s->speech_confirmed) {
                s->disp[0] = '\0';
                s->prev_raw[0] = '\0';
            }
        } else {
            /* Advance token-level locked prefix via LA2 with 6-token safety margin,
             * snapping back to a complete UTF-8 codepoint boundary! */
            if (!finalize && s->agree_steps >= 2 && s->n_prev_toks > 0 && n_gen > 8) {
                int lcp_t = s->n_locked_toks;
                int lim = (n_gen < s->n_prev_toks) ? n_gen : s->n_prev_toks;
                while (lcp_t < lim && out_toks_ptr[lcp_t] == s->prev_toks[lcp_t]) lcp_t++;
                int cand = lcp_t - 6;
                while (cand > s->n_locked_toks) {
                    char tmp_lock[2048];
                    int w = decode_cohere_toks_impl(s->tok_pieces, s->vocab_size, s->tok_pool, s->tok_pool_len,
                                                    out_toks_ptr, cand, tmp_lock, (int)sizeof(tmp_lock));
                    if (w >= 0 && utf8_ends_complete(tmp_lock, (size_t)w)) {
                        s->n_locked_toks = cand;
                        memcpy(s->locked_str, tmp_lock, (size_t)w + 1);
                        break;
                    }
                    cand--;
                }
            }
            memcpy(s->prev_toks, out_toks_ptr, (size_t)n_gen * sizeof(int32_t));
            s->n_prev_toks = n_gen;
            memcpy(s->draft_toks, out_toks_ptr, (size_t)n_gen * sizeof(int32_t));
            s->n_draft = n_gen;
        }
    } else {
        s->n_draft = 0;
        raw_text[0] = '\0';
    }

    s->punct_dirty_audio = false;

    if (finalize) {
        const char *final_tail = (s->utt_emitted_bytes > 0)
                                 ? skip_leading_ws(slice_after_emitted(s, raw_text))
                                 : raw_text;
        size_t tail_base_off = (size_t)(final_tail - raw_text);
        if (final_tail[0]) {
            emit_finalized_segments(s, final_tail, tail_base_off,
                                    (fin_kind == FIN_VAD_SILENCE), st);
        }
        s->has_ctc_align = false;
        bool had_emitted = (s->utt_emitted_bytes > 0);
        reset_utterance(s);
        st->finalized_utt = had_emitted ? (final_tail[0] != '\0') : true;
        st->speech_active = s->in_speech;
        fill_step_text(s, st);

        if (fin_kind == FIN_VAD_SILENCE) {
            if (s->has_pending_preroll_frame) {
                append_preroll(s, s->pending_preroll_frame, (int)Q3A_VAD_FRAME_SAMPLES);
                s->has_pending_preroll_frame = false;
            }
            replay_deferred_pcm(s);
            st->speech_active = s->in_speech;
            st->vad_prob      = s->last_vad_prob;
        } else if (fin_kind == FIN_SPK_SPLIT || fin_kind == FIN_MAX_UTT_SPLIT) {
            /* Automatically re-seed Speaker B's carry PCM into the fresh utterance! */
            if (s->carry_len > 0 && s->carry_pcm) {
                s->in_speech = true;
                s->utt_start_sample = s->carry_utt_start_sample;
                s->utt_seg_start_sample = s->utt_start_sample;
                s->utt_seg_audio_offset = 0;
                s->frame_vad_sample_off = s->carry_vad_off;
                s->n_frame_vad = s->carry_n_vad;
                if (s->carry_n_vad > 0) {
                    memcpy(s->frame_vad, s->carry_vad, (size_t)s->carry_n_vad * sizeof(float));
                }
                s->utt_max_vad = (s->carry_prob > 0.85f) ? s->carry_prob : 0.85f;
                s->trailing_sil_samples = 0;
                s->punct_dirty_audio = true;
                append_utt_pcm(s, s->carry_pcm, s->carry_len);
            }
            if (fin_kind == FIN_SPK_SPLIT) {
                replay_deferred_pcm(s);
            }
            st->speech_active = s->in_speech;
            st->vad_prob      = s->last_vad_prob;
        } else {
            st->vad_prob = s->last_vad_prob;
        }
    } else {
        bool early_fin_done = false;
        if (s->punct_split) {
            const char *tail_raw = (s->utt_emitted_bytes > 0)
                                   ? skip_leading_ws(slice_after_emitted(s, raw_text))
                                   : raw_text;
            if (tail_raw[0] && lines_ends_sentence(tail_raw, strlen(tail_raw))) {
                if (strcmp(s->prev_punct_text, tail_raw) == 0) {
                    s->punct_stable_count++;
                } else {
                    snprintf(s->prev_punct_text, sizeof(s->prev_punct_text), "%s", tail_raw);
                    s->punct_stable_count = 1;
                }
            } else {
                s->prev_punct_text[0] = '\0';
                s->punct_stable_count = 0;
            }

            if (!st->finalized_utt &&
                s->punct_stable_count >= 2 &&
                s->prev_punct_text[0] &&
                s->utt_len >= 16000 &&
                s->trailing_sil_samples >= PUNCT_SILENCE_SAMPLES) {
                finalize_utterance_with_text(s, tail_raw, st);
                early_fin_done = true;
            }
        }

        if (!early_fin_done) {
            update_la2_display(s, raw_text);

            if (s->punct_split && !st->finalized_utt) {
                size_t punct_end = lines_sentence_end(s->disp, s->utt_emitted_bytes, strlen(s->disp), 4, 2);
                if (punct_end > s->utt_emitted_bytes) {
                    size_t plen = punct_end - s->utt_emitted_bytes;
                    char pref[2048];
                    if (plen >= sizeof(pref)) plen = sizeof(pref) - 1;
                    memcpy(pref, s->disp + s->utt_emitted_bytes, plen);
                    pref[plen] = '\0';
                    if (strcmp(s->mid_punct_prefix, pref) == 0) {
                        s->mid_punct_stable_count++;
                    } else {
                        snprintf(s->mid_punct_prefix, sizeof(s->mid_punct_prefix), "%s", pref);
                        s->mid_punct_stable_count = 1;
                    }
                    int need_mid_ticks = (s->agree_steps >= 2) ? 1 : 2;
                    if (s->mid_punct_stable_count >= need_mid_ticks) {
                        handle_mid_utt_text_flush(s, punct_end, raw_text, st);
                    }
                } else {
                    s->mid_punct_prefix[0] = '\0';
                    s->mid_punct_stable_count = 0;
                }
            }
            fill_step_text(s, st);
        }
        st->speech_active = s->in_speech;
        st->vad_prob      = s->last_vad_prob;
    }

    const char *res = format_live_response_json(s, st, fin_kind == FIN_MANUAL_FINISH);
    clear_pending_handoff(s);
    return res;
}

WASM_EXPORT const char *wasm_live_finish(wasm_live_sess_t *s) {
    if (!s) return "{\"action\":0,\"is_final\":true,\"error\":\"null_session\"}";

    clear_pending_handoff(s);

    if (s->vad_rem_len > 0 && s->in_speech) {
        append_utt_pcm(s, s->vad_rem, s->vad_rem_len);
        s->vad_rem_len = 0;
    }
    if (s->in_speech && s->utt_len >= 320) {
        return prepare_gpu_plan(s, WASM_ACT_RUN_GPU_FINALIZE, FIN_MANUAL_FINISH);
    }

    if (s->in_speech) {
        reset_utterance(s);
    }
    step_view_t *st = &s->step_scratch;
    memset(st, 0, sizeof(*st));
    st->speech_active = false;
    st->vad_prob      = s->last_vad_prob;
    fill_step_text(s, st);
    return format_live_response_json(s, st, true);
}

/* Look-ahead: transcribe one whole piece of audio (up to 36 s) in one go, as the original model
 * does, instead of feeding it through the live loop. start_sample is the piece's place in the
 * stream; cuts[] are its speaker changes (samples from its start, from wasm_diar_find_cuts).
 * Returns a finalize plan like wasm_live_finish() (then the usual CTC + commit), or
 * action 0 when the piece holds no voice at all. */
WASM_EXPORT const char *wasm_ahead_piece(wasm_live_sess_t *s, const float *pcm, int n_samples,
                                         double start_sample, const int32_t *cuts, int n_cuts) {
    if (!s || !pcm || n_samples <= 0) return "{\"action\":0,\"error\":\"null_session\"}";
    if (n_samples > WASM_LIVE_MAX_UTT_SAMPLES) n_samples = WASM_LIVE_MAX_UTT_SAMPLES;

    clear_pending_handoff(s);
    reset_utterance(s);
    s->preroll_len      = 0;
    s->vad_rem_len      = 0;
    s->utt_start_sample = (start_sample > 0.0) ? (uint64_t)start_sample : 0;
    s->total_samples    = s->utt_start_sample + (uint64_t)n_samples;
    s->utt_seg_start_sample = s->utt_start_sample;

    int voiced = 0;
    {
        q3a_vad_state_reset(&s->vad_st);
        const int fr = (int)Q3A_VAD_FRAME_SAMPLES;
        for (int off = 0; off + fr <= n_samples && s->n_frame_vad < WASM_MAX_VAD_FRAMES; off += fr) {
            float prob = q3a_vad_step(s->vad, &s->vad_st, pcm + off);
            s->frame_vad[s->n_frame_vad++] = prob;
            if (prob > s->utt_max_vad) s->utt_max_vad = prob;
            if (prob >= 0.2f) voiced++;
        }
        s->last_vad_prob = s->utt_max_vad;
    }
    if (n_samples < 1600 || voiced < 3) {
        step_view_t *st = &s->step_scratch;
        memset(st, 0, sizeof(*st));
        reset_utterance(s);
        return format_live_response_json(s, st, true);
    }

    s->n_turns = 0;
    for (int i = 0; s->spk_change && cuts && i < n_cuts && s->n_turns < 256; i++)
        if (cuts[i] > 0 && cuts[i] < n_samples) s->turns[s->n_turns++] = s->utt_start_sample + (uint64_t)cuts[i];

    append_utt_pcm(s, pcm, n_samples);
    s->in_speech        = true;
    s->speech_confirmed = true; /* the live loop's filters for music and noise need short clips */
    s->whole_piece      = true;
    return prepare_gpu_plan(s, WASM_ACT_RUN_GPU_FINALIZE, FIN_MANUAL_FINISH);
}

WASM_EXPORT const wasm_gpu_plan_t *wasm_live_get_plan(const wasm_live_sess_t *s) {
    return s ? &s->plan : NULL;
}

WASM_EXPORT void *wasm_diar_create(const uint8_t *bin_ptr, size_t bin_len) {
    return (void *)c2a_diar_load_mem(bin_ptr, bin_len);
}

WASM_EXPORT void wasm_diar_destroy(void *diar_model) {
    c2a_diar_free_model((c2a_diar_model_t *)diar_model);
}

WASM_EXPORT int wasm_session_attach_diar(wasm_live_sess_t *sess, void *diar_model) {
    if (!sess) return -1;
    c2a_diar_ctx_destroy(sess->diar_ctx);
    sess->diar_ctx = NULL;
    sess->diar_model = (const c2a_diar_model_t *)diar_model;
    if (!diar_model) return 0;
    sess->diar_ctx = c2a_diar_ctx_create(sess->diar_model);
    return sess->diar_ctx ? 0 : -1;
}

WASM_EXPORT int wasm_diar_find_cuts(void *diar_model, const float *pcm, int n_samples,
                                    int32_t *out_cut_samples, int max_cuts) {
    if (!diar_model || !pcm || n_samples <= 0 || !out_cut_samples || max_cuts <= 0) return -1;
    c2a_diar_ctx_t *tmp = c2a_diar_ctx_create((const c2a_diar_model_t *)diar_model);
    if (!tmp) return -1;
    int cap = max_cuts < 256 ? max_cuts : 256;
    int cuts[256];
    int nc = c2a_diar_find_cuts_pcm(tmp, pcm, n_samples, cuts, cap);
    c2a_diar_ctx_destroy(tmp);
    if (nc < 0) return nc;
    for (int i = 0; i < nc; i++) out_cut_samples[i] = (int32_t)cuts[i];
    return nc;
}

WASM_EXPORT void *wasm_ctc_create(const uint8_t *tok_map_ptr, size_t tok_map_len,
                                  int dec_vocab_size, int blank_id) {
    return (void *)c2a_ctc_load_map_raw(tok_map_ptr, tok_map_len, dec_vocab_size, blank_id);
}

WASM_EXPORT void wasm_ctc_destroy(void *ctc_map) {
    c2a_ctc_free_map((c2a_ctc_map_t *)ctc_map);
}

WASM_EXPORT int wasm_session_attach_ctc(wasm_live_sess_t *sess, void *ctc_map) {
    if (!sess) return -1;
    sess->ctc_map = (const c2a_ctc_map_t *)ctc_map;
    sess->has_ctc_align = false;
    sess->ctc_n_toks = 0;
    return 0;
}

WASM_EXPORT int wasm_live_prepare_ctc(wasm_live_sess_t *sess,
                                      const int32_t *out_toks_ptr, int n_gen,
                                      int32_t *out_unique_classes, int max_unique) {
    if (!sess || !sess->ctc_map || !out_toks_ptr || n_gen <= 0 || !out_unique_classes) return 0;
    sess->has_ctc_align = false;
    sess->ctc_n_toks = 0;
    int u = c2a_ctc_prepare(sess->ctc_map, out_toks_ptr, n_gen,
                            &sess->ctc_plan, out_unique_classes, max_unique);
    if (u >= 2) sess->ctc_n_toks = sess->ctc_plan.n_toks;
    return u;
}

WASM_EXPORT int wasm_live_align_ctc(wasm_live_sess_t *sess, const float *log_probs_ptr, int T_enc) {
    if (!sess || !sess->ctc_map || !log_probs_ptr || T_enc <= 0 || sess->ctc_n_toks <= 0) {
        if (sess) sess->has_ctc_align = false;
        return -1;
    }
    int T_mel = sess->plan.T_mel > 0 ? sess->plan.T_mel : (T_enc * 8);
    int rc = c2a_ctc_align(&sess->ctc_plan, log_probs_ptr, T_enc, T_mel,
                           sess->ctc_tok_start, sess->ctc_tok_end);
    sess->has_ctc_align = (rc == 0);
    return rc;
}

/* ============================================================================
 * For tool/measure.html: the model alone, without the live or look-ahead logic
 * ============================================================================ */

WASM_EXPORT int wasm_cohere_mel(const float *pcm, int n_samples, const float *mel_fb, float *out_mel) {
    if (n_samples < 160) return 0;
    float *raw = (float *)malloc((size_t)(n_samples / 160) * C2AF_MEL_BINS * sizeof(float));
    int cached = 0;
    int frames = raw ? c2a_compute_mel_incremental(pcm, n_samples, mel_fb, raw, &cached, out_mel) : 0;
    free(raw);
    return frames;
}

WASM_EXPORT int wasm_decode_cohere_toks(const wasm_live_sess_t *sess, const int32_t *toks, int n_toks,
                                        char *out_buf, int out_cap) {
    if (!sess) return 0;
    return decode_cohere_toks_impl(sess->tok_pieces, sess->vocab_size, sess->tok_pool, sess->tok_pool_len,
                                   toks, n_toks, out_buf, out_cap);
}
