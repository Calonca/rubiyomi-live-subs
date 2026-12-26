#ifndef Q3A_VAD_H
#define Q3A_VAD_H

#include <stddef.h>
#include <stdint.h>

/* Pure-C Silero VAD v5 (16 kHz, 512-sample = 32 ms hop, 64-sample context).
 * Zero external dependencies, 1.24 MB shared immutable weights, ~0.04 ms/frame on CPU. */

#define Q3A_VAD_FRAME_SAMPLES 512u
#define Q3A_VAD_CTX_SAMPLES   64u

typedef struct q3a_vad_model q3a_vad_model;

typedef struct {
    float h[128];
    float c[128];
    float ctx[Q3A_VAD_CTX_SAMPLES];
} q3a_vad_state;

/* Load packed Silero VAD v5 16kHz weights (magic "SV5F", 1,238,540 bytes).
 * Immutable and thread-safe across any number of sessions. */
q3a_vad_model *q3a_vad_model_load_mem(const uint8_t *buf, size_t len);
void           q3a_vad_model_free(q3a_vad_model *m);

/* Reset per-session RNN hidden/cell/context state. */
void q3a_vad_state_reset(q3a_vad_state *st);

/* Score one 512-sample (32 ms) 16 kHz mono float32 frame in [-1, 1].
 * Returns speech probability in [0.0f, 1.0f] and updates `st` in place. */
float q3a_vad_step(const q3a_vad_model *m, q3a_vad_state *st, const float pcm512[Q3A_VAD_FRAME_SAMPLES]);

#endif /* Q3A_VAD_H */
