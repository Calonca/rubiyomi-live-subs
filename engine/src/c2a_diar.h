#ifndef C2A_DIAR_H
#define C2A_DIAR_H

#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Pure-C + WASM-SIMD Neural Speaker-Change Segmentation
 * Model: pyannote/segmentation-3.0 (MIT), packed as "PYN3" v1 (~1.53 MiB Q8).
 *
 * Frame geometry at 16 kHz:
 *   step   = 270 samples (16.875 ms / frame)
 *   offset = 990 samples (61.875 ms center of frame 0)
 * Output per frame: 3 marginal speaker-activity probabilities in [0, 1]
 * decoded from the 7-class powerset posterior.
 * ============================================================================ */

#define C2A_DIAR_MAGIC          0x334E5950u /* "PYN3" */
#define C2A_DIAR_VERSION        1u
#define C2A_DIAR_SR             16000
#define C2A_DIAR_STEP_SAMPLES   270
#define C2A_DIAR_OFFSET_SAMPLES 990

typedef struct c2a_diar_model c2a_diar_model_t;
typedef struct c2a_diar_ctx   c2a_diar_ctx_t;

/* Load/free immutable PYN3 v1 model weights (shared across contexts). */
c2a_diar_model_t *c2a_diar_load_mem(const void *data, size_t size);
void              c2a_diar_free_model(c2a_diar_model_t *m);

/* Per-session runtime state (scratch activations + 4s live ring + Conv0 cache). */
c2a_diar_ctx_t   *c2a_diar_ctx_create(const c2a_diar_model_t *m);
void              c2a_diar_ctx_reset(c2a_diar_ctx_t *ctx);
void              c2a_diar_ctx_destroy(c2a_diar_ctx_t *ctx);

/* Batch / Look-Ahead speaker-change extractor:
 * Runs overlapping 10s chunks (5s hop), extracting deduplicated speaker-switch
 * sample offsets (relative to pcm[0]) into out_cut_samples[max_cuts].
 * Returns number of speaker cuts found (>= 0), or < 0 on error. */
int c2a_diar_find_cuts_pcm(c2a_diar_ctx_t *ctx,
                           const float *pcm, int n_samples,
                           int *out_cut_samples, int max_cuts);

/* Streaming Live speaker-change detector:
 * Feeds mono 16 kHz PCM starting at abs_start_sample into a 4.0s rolling ring
 * with bit-exact Conv0 feature caching. Every 0.30s hop while active_speech != 0
 * and utt_len_samples >= 12000 (0.75s), evaluates speaker transitions and requires
 * 2-hop confirmation (conf >= 0.72, min_dur >= 0.35s).
 * Returns 1 and sets *out_cut_abs_sample when a confirmed speaker cut lies inside
 * the current utterance (utt_start_sample + 3500 .. abs_end - 4800), else 0. */
int c2a_diar_stream_push(c2a_diar_ctx_t *ctx,
                         const float *pcm, int n_samples,
                         uint64_t abs_start_sample,
                         int active_speech,
                         uint64_t utt_start_sample,
                         int utt_len_samples,
                         uint64_t *out_cut_abs_sample);

#endif /* C2A_DIAR_H */
