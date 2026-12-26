/* Cuts recognised text into subtitle lines.
 *
 * Used by the extension (engine/wasm) and by other programs that have a text and the times of its
 * words. Plain C: no memory is allocated, nothing is kept between calls, and the text is only
 * read. The lines cover the whole text, in order: nothing is lost, added or changed.
 */
#ifndef LINES_H
#define LINES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* A word, or a part of one, as it was timed. In order; b0 and b1 are bytes of the text. */
typedef struct {
    size_t b0, b1;
    float  t0, t1;   /* seconds */
} lines_word_t;

typedef struct {
    int   max_chars;        /* a longer line is cut; letters and signs are counted, not spaces or punctuation */
    int   max_chars_spaced; /* the same for languages with spaces between words */
    float pause;            /* seconds of silence that always end a line */
    const float *turns;     /* times when another voice begins, if known */
    int   n_turns;
} lines_limits_t;

/* A line: bytes b0 to b1 of the text without spaces around it, spoken from t0 to t1.
 * timed is false if no word in it has a time. */
typedef struct {
    size_t b0, b1;
    float  t0, t1;
    bool   timed;
} lines_line_t;

/* Writes the lines and returns how many. With more than max_lines the last one holds the rest. */
int lines_cut(const char *text, size_t len, const lines_word_t *words, int n_words,
              const lines_limits_t *limits, lines_line_t *out, int max_lines);

/* Where the first sentence after start ends (after its punctuation and closing quotes), if at
 * least min_before characters stand before that place and min_after after it. Otherwise 0. */
size_t lines_sentence_end(const char *text, size_t start, size_t len, size_t min_before, size_t min_after);

/* Does the text end with a whole sentence? */
bool lines_ends_sentence(const char *text, size_t len);

/* Characters between two bytes, without spaces and punctuation; and whether one character is counted. */
size_t lines_count(const char *text, size_t from, size_t to);
bool lines_counts(uint32_t c);

#ifdef __cplusplus
}
#endif
#endif
