#ifndef C2AF_FORMAT_H
#define C2AF_FORMAT_H

#include <stdint.h>

/* Constants of Cohere Transcribe 2 Nano used on the CPU side. */
#define C2AF_MEL_BINS     128u
#define C2AF_FFT_BINS     257u

/* The language token for Japanese, the default */
#define C2AF_TOK_JA        98

/* Tokenizer piece descriptor (8 bytes/token) */
typedef struct {
    uint32_t str_off;    /* byte offset into tok_str_pool */
    uint16_t str_len;    /* byte length (pre-decoded: '▁' -> ' ', <0xHH> -> byte) */
    uint16_t flags;      /* bit 0: is_special */
} c2af_tok_piece_t;

#endif /* C2AF_FORMAT_H */
