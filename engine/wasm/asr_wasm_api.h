#ifndef ASR_WASM_API_H
#define ASR_WASM_API_H

#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Cohere Transcribe 2 Nano — WebAssembly CPU Core API
 *
 * Self-contained CPU side of the live ASR engine for Chrome MV3 / Web Workers:
 *  - Cohere Slaney 128-bin Mel spectrogram (c2a_mel.c)
 *  - Silero VAD v5 16 kHz (q3a_vad.c, in-memory weight loading)
 *  - Speaker changes (c2a_diar.c) and word timing (c2a_ctc.c)
 *  - Cohere SentencePiece token decoder
 *  - Two-phase live streaming state machine (zero double-copy CPU <-> WebGPU):
 *      Phase 1: wasm_live_ingest()     -> VAD + speaker changes + Mel -> what to do next
 *      Phase 2: wasm_live_commit_gpu() -> music filter + token lock + LA2 -> JSON response
 * ============================================================================ */

/* Action codes returned by wasm_live_ingest() and wasm_live_finish() */
typedef enum {
    WASM_ACT_SKIP_GPU         = 0, /* VAD idle / early-finalized without GPU; response JSON ready */
    WASM_ACT_RUN_GPU          = 1, /* Active speech; run WebGPU encoder+decoder on mel_ptr */
    WASM_ACT_RUN_GPU_FINALIZE = 2, /* Finalize pass (silence, another speaker, too long, or finish) */
} wasm_live_action_t;

/* Header of the model's meta.bin ("C2WM" v1, 64 bytes, little-endian; engine/pack/web_format.md):
 * mel filterbank and token table. */
#define WASM_META_MAGIC 0x4D573243u /* "C2WM" */

typedef struct {
    uint32_t magic;            /*  0: 0x4D573243 ("C2WM") */
    uint32_t version;          /*  4: 1 */
    uint32_t vocab_size;       /*  8: 16384 */
    uint32_t mel_bins;         /* 12: 128 */
    uint32_t fft_bins;         /* 16: 257 */
    uint32_t reserved0;        /* 20: 0 */
    uint32_t mel_fb_off;       /* 24: 256 */
    uint32_t mel_fb_bytes;     /* 28: 131584 (128 * 257 * 4) */
    uint32_t tok_pieces_off;   /* 32: 131840 */
    uint32_t tok_pieces_bytes; /* 36: 131072 (16384 * 8) */
    uint32_t tok_pool_off;     /* 40: 262912 */
    uint32_t tok_pool_bytes;   /* 44: exact UTF-8 pool length (84532) */
    float    preemphasis;      /* 48: 0.97f */
    float    log_zero_guard;   /* 52: 2^-24 */
    float    rms_eps;          /* 56: 2.44140625e-10f */
    float    rope_theta;       /* 60: 10000.0f */
} c2wm_header_t;

/* The latest plan, read by JavaScript straight from memory (engine_bridge.js: keep the order) */
typedef struct {
    int32_t  action;         /* wasm_live_action_t */
    uint32_t mel_ptr;        /* float[T_mel * 128] */
    int32_t  T_mel;          /* number of 10 ms mel frames */
    uint32_t draft_toks_ptr; /* int32_t[n_draft], the tokens the decoder will probably write again */
    int32_t  n_draft;
    int32_t  n_locked;       /* of these, the ones that are certain */
    int32_t  lang_tok;       /* language token (98 = ja, 62 = en, 21 = auto) */
    int32_t  clean_mode;     /* 0 = verbatim, 1 = clean */
    float    vad_prob;       /* highest speech probability in the latest sound */
} wasm_gpu_plan_t;

typedef struct wasm_live_sess wasm_live_sess_t;

/* ---- Heap allocation helpers ---- */
void *wasm_alloc(size_t bytes);
void  wasm_free(void *ptr);

/* ---- Live Session Lifecycle & Options ---- */

/* Create a Cohere Transcribe 2 Nano live streaming session.
 *   vad_ptr/vad_len:   Silero VAD v5 weights (silero_vad_v5_16k.bin, 1,238,540 B)
 *   meta_ptr/meta_len: meta.bin ("C2WM" v1)
 *   opts_json:         as for wasm_session_set_opts_json
 */
wasm_live_sess_t *wasm_session_create(const uint8_t *vad_ptr, size_t vad_len,
                                      const uint8_t *meta_ptr, size_t meta_len,
                                      const char *opts_json);

/* Change any of these options, given as a flat JSON object: lang_tok, clean_mode, music_filter, spk_change,
 * punct_split, vad_silence_ms, vad_thresh, agree_steps, kanji_backoff. */
void wasm_session_set_opts_json(wasm_live_sess_t *sess, const char *opts_json);

void wasm_session_reset(wasm_live_sess_t *sess);
void wasm_session_destroy(wasm_live_sess_t *sess);

/* Reusable zero-alloc staging buffers owned by the session */
float   *wasm_session_pcm_buf(wasm_live_sess_t *sess);
int      wasm_session_pcm_cap(const wasm_live_sess_t *sess);
int32_t *wasm_session_out_toks_buf(wasm_live_sess_t *sess);
int      wasm_session_out_toks_cap(const wasm_live_sess_t *sess);

/* ---- Two-Phase Live Streaming Loop ---- */

/* Phase 1: Ingest 16 kHz mono float32 PCM chunk -> speech, speaker changes, mel.
 * Returns {"action":1} or {"action":2} when the plan needs the GPU, else the response JSON (valid until
 * the next call on `sess`). */
const char *wasm_live_ingest(wasm_live_sess_t *sess, const float *pcm_f32_ptr, int n_samples);

/* Phase 2: Commit WebGPU decoded token IDs -> music filter + UTF-8 token lock + LA2 + punct_split.
 * Pass tok0_prob < 0 or tok0_ent < 0 if step-0 logit stats are unavailable.
 * Returns pointer to NUL-terminated UTF-8 JSON live response string. */
const char *wasm_live_commit_gpu(wasm_live_sess_t *sess,
                                 const int32_t *out_toks_ptr, int n_gen,
                                 float tok0_prob, float tok0_ent);

/* Flush any open utterance at end of stream.
 * Returns JSON descriptor with action=2 (RUN_GPU_FINALIZE) if speech open, or action=0 (SKIP_GPU). */
const char *wasm_live_finish(wasm_live_sess_t *sess);

/* Look-ahead: transcribe one whole piece of audio (up to 36 s) in one go instead of through the
 * live loop. Speaker changes (cuts[], samples from the
 * piece's start) and pauses split its text into lines; the audio is never cut.
 * Returns a finalize plan like wasm_live_finish(), or action=0 when the piece holds no voice. */
const char *wasm_ahead_piece(wasm_live_sess_t *sess, const float *pcm, int n_samples, double start_sample,
                             const int32_t *cuts, int n_cuts);

/* The latest plan, read without parsing JSON */
const wasm_gpu_plan_t *wasm_live_get_plan(const wasm_live_sess_t *sess);

/* ---- Neural Speaker-Change Diarization (pyannote/segmentation-3.0 Q8, "PYN3" v1) ---- */

/* Load immutable shared PYN3 v1 model weights (1.53 MiB) from WASM heap. */
void *wasm_diar_create(const uint8_t *bin_ptr, size_t bin_len);
void  wasm_diar_destroy(void *diar_model);

/* Attach/detach shared neural diarizer to a live/look-ahead session (without it: no split at a change of speaker).
 * Returns 0 on success, <0 on error. */
int   wasm_session_attach_diar(wasm_live_sess_t *sess, void *diar_model);

/* Standalone look-ahead / offline cut finder on PCM[n_samples]. Returns cut count (>=0). */
int   wasm_diar_find_cuts(void *diar_model, const float *pcm, int n_samples,
                          int32_t *out_cut_samples, int max_cuts);

/* ---- Native Cohere aux_ctc (80 ms CTC Viterbi Forced Alignment, "C2CT" v1) ---- */

/* Load shared decoder-token -> CTC-label table from raw tok_map slice (~103 KiB). */
void *wasm_ctc_create(const uint8_t *tok_map_ptr, size_t tok_map_len,
                      int dec_vocab_size, int blank_id);
void  wasm_ctc_destroy(void *ctc_map);

/* Attach/detach shared CTC token map to a session (0 on success). */
int   wasm_session_attach_ctc(wasm_live_sess_t *sess, void *ctc_map);

/* Prepare deduplicated CTC classes (with blank_id last) for a finalized utterance's decoder tokens.
 * Returns number of unique classes U (>= 2), or 0 if no CTC map attached / no alignable tokens. */
int   wasm_live_prepare_ctc(wasm_live_sess_t *sess,
                            const int32_t *out_toks_ptr, int n_gen,
                            int32_t *out_unique_classes, int max_unique);

/* Run exact CTC Viterbi alignment on GPU-gathered log_probs[T_enc * U].
 * Results are consumed automatically by the immediately following wasm_live_commit_gpu() call.
 * Returns 0 on success, <0 on infeasible alignment (falls back cleanly to VAD bounds). */
int   wasm_live_align_ctc(wasm_live_sess_t *sess, const float *log_probs_ptr, int T_enc);

/* ---- For tool/measure.html: the model alone ---- */

/* Mel of a whole piece: [n_samples / 160, 128] into out_mel. Returns the number of frames. */
int wasm_cohere_mel(const float *pcm, int n_samples, const float *mel_fb, float *out_mel);

/* The text of n_toks tokens, NUL-terminated. Returns its length in bytes. */
int wasm_decode_cohere_toks(const wasm_live_sess_t *sess, const int32_t *toks, int n_toks,
                            char *out_buf, int out_cap);

#endif /* ASR_WASM_API_H */
