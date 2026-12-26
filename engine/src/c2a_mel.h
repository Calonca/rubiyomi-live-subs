#ifndef C2A_MEL_H
#define C2A_MEL_H

/* Log-mel spectrogram [L0, 128] of 16 kHz mono sound, the same numbers as Cohere's own front end.
 *   mel_fb:         [128, 257] Slaney filterbank from meta.bin.
 *   raw_mel_cache:  [L0, 128], the frames before normalization. Only frames from *cached_frames on are
 *                   computed, so a growing utterance costs only its new sound. Set *cached_frames to 0 for
 *                   a new utterance; lower it when the utterance is cut.
 *   out_mel:        [L0, 128], normalized over the whole utterance.
 * Returns L0 = n_samples / 160, or 0 if too short. */
int c2a_compute_mel_incremental(
    const float *pcm,
    int          n_samples,
    const float *mel_fb,
    float       *raw_mel_cache,
    int         *cached_frames,
    float       *out_mel);

#endif /* C2A_MEL_H */
