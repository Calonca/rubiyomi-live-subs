#ifndef C2A_CTC_H
#define C2A_CTC_H

#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * Pure-C CTC Forced Aligner for Cohere Transcribe 2 Nano (`aux_ctc.heads.8`)
 * Matches CohereAsrV2Processor._align_row() (80 ms encoder frames, 40 ms split
 * fallback for rapid speech) with zero external dependencies (~103 KiB tok_map).
 * ============================================================================ */

#define C2A_CTC_MAX_TOKS    512
#define C2A_CTC_MAX_LABELS  1024
#define C2A_CTC_MAX_UNIQUE  512

typedef struct c2a_ctc_map c2a_ctc_map_t;

typedef struct {
    int      n_toks;
    int      n_labels;
    int      n_unique;   /* includes blank as index n_unique - 1 */
    int      repeats;
    int      blank_id;
    uint16_t tok_lbl_start[C2A_CTC_MAX_TOKS];
    uint16_t tok_lbl_end[C2A_CTC_MAX_TOKS];
    uint16_t targets_local[C2A_CTC_MAX_LABELS]; /* 0 .. n_unique - 2 */
} c2a_ctc_plan_t;

/* Load precomputed decoder-token -> CTC-label table from raw tok_map slice
 * (u32 entries[dec_vocab_size] + u16 pool[...]) of the C2CT v1 file. */
c2a_ctc_map_t *c2a_ctc_load_map_raw(const void *tok_map_ptr, size_t tok_map_bytes,
                                    int dec_vocab_size, int blank_id);
void           c2a_ctc_free_map(c2a_ctc_map_t *m);

/* Build deduplicated CTC class list for GPU log-softmax gather.
 * out_unique_classes[0 .. U-1] holds global CTC class IDs with blank_id at U-1.
 * Returns U (>= 2 if alignable), or 0 if no alignable labels. */
int c2a_ctc_prepare(const c2a_ctc_map_t *m,
                    const int32_t *dec_toks, int n_toks,
                    c2a_ctc_plan_t *plan,
                    int32_t *out_unique_classes, int max_unique);

/* Run exact CTC Viterbi forced alignment on gathered log_probs[T_enc, n_unique].
 * Writes per-decoder-token start/end seconds (relative to utterance audio start;
 * -1.0f for punctuation/special tokens with 0 CTC labels).
 * Returns 0 on success, <0 if infeasible (caller falls back to VAD bounds). */
int c2a_ctc_align(const c2a_ctc_plan_t *plan,
                  const float *log_probs, int T_enc, int T_mel,
                  float *out_tok_start_sec, float *out_tok_end_sec);

#endif /* C2A_CTC_H */
