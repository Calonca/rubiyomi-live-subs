/* Cuts recognised text into subtitle lines. See lines.h.
 *
 * A place between two characters gets a rank: the end of a sentence, a comma, a good place inside
 * a clause, or a place that is only used for a long silence or a change of voice. Lines end at
 * every sentence, long silence and change of voice. In fast Japanese talk the model often writes no
 * marks at all: there, pauses and the endings of words show where a sentence ends. What is still too long is cut at its best
 * place, again and again. In languages with spaces a line never ends inside a word.
 */
#include "lines.h"

#include <math.h>
#include <string.h>

/* ---------------- Characters ---------------- */

static size_t next_char(const char *s, size_t pos, size_t len, uint32_t *c) {
    const unsigned char *p = (const unsigned char *)s + pos;
    size_t n = p[0] < 0x80 ? 1 : (p[0] & 0xE0) == 0xC0 ? 2 : (p[0] & 0xF0) == 0xE0 ? 3 : (p[0] & 0xF8) == 0xF0 ? 4 : 1;
    if (pos + n > len) n = 1;
    *c = n == 1 ? p[0] : (uint32_t)(p[0] & (0x7F >> n));
    for (size_t i = 1; i < n; i++) *c = (*c << 6) | (p[i] & 0x3F);
    return pos + n;
}

static size_t prev_char(const char *s, size_t pos, size_t len, uint32_t *c) {
    if (pos == 0) { *c = 0; return 0; }
    do pos--; while (pos > 0 && ((unsigned char)s[pos] & 0xC0) == 0x80);
    next_char(s, pos, len, c);
    return pos;
}

static bool one_of(uint32_t c, const char *set) {
    size_t len = strlen(set);
    for (size_t p = 0; p < len;) {
        uint32_t x;
        p = next_char(set, p, len, &x);
        if (x == c) return true;
    }
    return false;
}

static bool is_space(uint32_t c)    { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0xA0 || c == 0x3000; }
static bool is_closing(uint32_t c)  { return one_of(c, "」』》〉”’\"')）】］"); }
static bool is_opening(uint32_t c)  { return one_of(c, "「『《〈“‘(（【［"); }
static bool is_comma(uint32_t c)    { return one_of(c, "、，,;:；：…"); }
static bool is_mark(uint32_t c)     { return is_comma(c) || one_of(c, ".!?。！？．"); }
static bool is_kanji(uint32_t c)    { return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || c == 0x3005; }
static bool is_hiragana(uint32_t c) { return c >= 0x3041 && c <= 0x3096; }
static bool is_katakana(uint32_t c) { return c >= 0x30A1 && c <= 0x30FC; }

bool lines_counts(uint32_t c) {
    return c > 0x20 && !is_space(c) && !(c >= 0x200B && c <= 0x200F) && !(c >= 0x202A && c <= 0x202E) &&
           !(c >= 0x2066 && c <= 0x2069) && c != 0xFEFF && !is_closing(c) && !is_opening(c) && !is_comma(c) &&
           !one_of(c, ".!?-_[]/\\。！？．・");
}

/* Letters and digits of languages that write spaces between words. */
static bool is_spaced(uint32_t c) { return (c > 0x20 && c < 0x2E80 && !is_space(c)) || (c >= 0xAC00 && c <= 0xD7A3); }

size_t lines_count(const char *text, size_t from, size_t to) {
    size_t n = 0;
    while (from < to && text[from]) {
        uint32_t c;
        from = next_char(text, from, to, &c);
        n += lines_counts(c);
    }
    return n;
}

/* ---------------- Sentences ---------------- */

/* Is the full stop at dot the end of a sentence, and not part of a number or of "Dr."? */
static bool stop_ends_sentence(const char *s, size_t dot, size_t len) {
    static const char *const SHORT[] = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig", "inc", "ltd", "co", "dept",
        "approx", "eg", "ie", "vol", "ch", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
        "nov", "dec"};
    if (dot == 0 || s[dot - 1] == '.' || (dot + 1 < len && s[dot + 1] == '.')) return false;
    if (s[dot - 1] >= '0' && s[dot - 1] <= '9') return false;
    for (size_t p = dot + 1; p < len;) {
        uint32_t c;
        p = next_char(s, p, len, &c);
        if (is_space(c)) break;
        if (!is_closing(c)) return false;
    }
    char word[8];
    size_t n = 0, b = dot;
    while (b > 0 && ((s[b - 1] | 32) >= 'a' && (s[b - 1] | 32) <= 'z')) b--;
    n = dot - b;
    if (n == 1 || (n > 0 && b > 0 && s[b - 1] == '.')) return false; /* initials */
    if (n == 0 || n >= sizeof(word)) return true;
    for (size_t i = 0; i < n; i++) word[i] = (char)(s[b + i] | 32);
    word[n] = 0;
    if (!strcmp(word, "no")) { /* "No. 5", but not "No. I don't." */
        size_t p = dot + 1;
        while (p < len && s[p] == ' ') p++;
        return p >= len || s[p] < '0' || s[p] > '9';
    }
    for (size_t i = 0; i < sizeof(SHORT) / sizeof(SHORT[0]); i++) if (!strcmp(word, SHORT[i])) return false;
    return true;
}

static bool ends_sentence(const char *s, size_t pos, uint32_t c, size_t len) {
    return one_of(c, "。！？!?") || (c == '.' && stop_ends_sentence(s, pos, len));
}

size_t lines_sentence_end(const char *text, size_t start, size_t len, size_t min_before, size_t min_after) {
    size_t before = 0;
    for (size_t p = start; p < len;) {
        uint32_t c, d;
        size_t q = next_char(text, p, len, &c);
        if (!ends_sentence(text, p, c, len)) {
            before += lines_counts(c);
            p = q;
            continue;
        }
        for (size_t n; q < len && (n = next_char(text, q, len, &d), one_of(d, "。！？!?")); q = n) {}
        for (size_t n; q < len && (n = next_char(text, q, len, &d), is_closing(d)); q = n) {}
        if (before >= min_before && lines_count(text, q, len) >= min_after) return q;
        p = q;
    }
    return 0;
}

bool lines_ends_sentence(const char *text, size_t len) {
    uint32_t c = 0;
    size_t p = prev_char(text, len, len, &c);
    while (p > 0 && (is_space(c) || is_closing(c))) p = prev_char(text, p, len, &c);
    return ends_sentence(text, p, c, len) && lines_count(text, 0, p) > 0;
}

/* ---------------- Places ---------------- */

typedef struct {
    const char *text;
    size_t len;
    const lines_word_t *words;
    int n_words;
    const lines_limits_t *limits;
    lines_line_t *out;
    int n_out, max_out;
    float char_time;
    bool few_marks; /* fast talk: the model left most of the punctuation out */
} job_t;

/* IF_SILENT: only where it is silent. LAST: another kind of letter begins; for lines that are too long and have no better place. */
enum { NEVER, IF_SILENT, LAST, WEAK, GOOD, COMMA, SENTENCE };

/* Is the word before p at most three letters long, as most articles and prepositions are (the, of, dei, un)?
 * They belong to the word after them. Not in Korean, where many whole words are that short. */
static bool is_short_word(const char *text, size_t p, size_t len) {
    uint32_t c;
    int n = 0;
    while (p > 0 && (p = prev_char(text, p, len, &c), is_space(c))) {}
    for (;; p = prev_char(text, p, len, &c)) {
        if (is_space(c) || !lines_counts(c)) return n > 0;
        if ((c >= 0xAC00 && c <= 0xD7A3) || (c >= '0' && c <= '9') || ++n > 3) return false;
        if (p == 0) return true;
    }
}

/* How good it is to end a line before the character at p. */
static int rank_of(const job_t *j, size_t p) {
    uint32_t before, next, last;
    size_t at = prev_char(j->text, p, j->len, &before);
    next_char(j->text, p, j->len, &next);
    if (is_space(next) || is_closing(next) || is_comma(next) || one_of(next, ".!?。！？．・")) return NEVER; /* stays on the line before */
    if (is_opening(before) || (is_spaced(before) && is_spaced(next))) return NEVER;
    last = before;
    while (at > 0 && (is_space(last) || is_closing(last))) at = prev_char(j->text, at, j->len, &last);
    if (ends_sentence(j->text, at, last, j->len)) return SENTENCE;
    if (is_comma(last)) return COMMA;
    if (is_opening(next)) return GOOD;
    if (is_space(before)) return is_short_word(j->text, p, j->len) ? WEAK : GOOD;
    /* Japanese and Chinese. No line begins with a small letter, a long vowel or a particle. */
    if (one_of(next, "ーぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ々")) return NEVER;
    if (one_of(next, "にをがはへでとものやばて") && !is_opening(before)) return NEVER;
    if (is_kanji(before) && is_hiragana(next)) return NEVER;                 /* 植|える */
    if (one_of(before, "てで") && one_of(next, "い")) return NEVER;           /* なって|います */
    if ((is_kanji(before) && is_kanji(next)) || (is_katakana(before) && is_katakana(next))) return NEVER;
    if (is_hiragana(before) && (is_kanji(next) || is_katakana(next))) {
        if (one_of(before, "はがでて")) return GOOD;
        if (one_of(before, "をにともへのやかなよねさただるすいんう")) return WEAK;
    }
    if (is_spaced(before)) return IF_SILENT;                                 /* 3|階 */
    return is_hiragana(next) ? IF_SILENT : LAST;
}

/* The silence at p, 0 if there is none or it is not known, below 0 if p lies inside a timed word. */
static float silence_at(const job_t *j, size_t p, float *from, float *to) {
    const lines_word_t *a = NULL, *b = NULL;
    int i = 0, end = j->n_words;
    while (i < end) { /* the first word that ends after p; they are in the order of the text */
        int mid = (i + end) / 2;
        if (j->words[mid].b1 <= p) i = mid + 1; else end = mid;
    }
    for (int k = i - 1; k >= 0 && !a; k--)
        if (lines_count(j->text, j->words[k].b0, j->words[k].b1)) a = &j->words[k];
    for (; i < j->n_words && !b; i++) {
        const lines_word_t *w = &j->words[i];
        if (!lines_count(j->text, w->b0, w->b1)) continue;
        if (w->b0 >= p || !lines_count(j->text, w->b0, p)) { b = w; break; } /* may begin with a space */
        if (lines_count(j->text, p, w->b1)) return -1.0f;
        a = w;
    }
    if (!a || !b) return 0.0f;
    *from = a->t1;
    *to = b->t0;
    return b->t0 > a->t1 ? b->t0 - a->t1 : 0.0f;
}

/* How a Japanese clause ends before p: 2 as only a whole sentence does (です, だよ, か), 1 as sentences
 * do but also words before a noun (た, る, い), 0 otherwise. */
static int ending_of(const job_t *j, size_t p) {
    static const char *const WHOLE[] = {"です", "ます", "ました", "でした", "ません", "ましょう", "だろう", "だろ", "でしょう",
        "じゃない", "じゃねえ", "だ", "よ", "ね", "ぞ", "ぜ", "か", "かな", "よな", "だな", "るな", "いな", "わ", "ろ", "くれ", "けよ", "ください"};
    static const char *const OPEN[] = {"う", "く", "ぐ", "す", "つ", "ぬ", "ぶ", "む", "る", "い", "た", "ん", "な", "さ", "え", "れ", "って"};
    if (p >= 6 && !memcmp(j->text + p - 6, "んだ", 6)) return 1; /* 飛んだ */
    for (size_t i = 0; i < sizeof WHOLE / sizeof *WHOLE; i++) {
        size_t n = strlen(WHOLE[i]);
        if (p >= n && !memcmp(j->text + p - n, WHOLE[i], n)) return 2;
    }
    for (size_t i = 0; i < sizeof OPEN / sizeof *OPEN; i++) {
        size_t n = strlen(OPEN[i]);
        if (p >= n && !memcmp(j->text + p - n, OPEN[i], n)) return 1;
    }
    return 0;
}

/* Seconds per character while someone speaks: the middle one of the timed words. */
static float char_time(const job_t *j) {
    int bins[40] = {0}, n = 0; /* steps of 20 ms */
    for (int i = 0; i + 1 < j->n_words; i++) {
        size_t chars = lines_count(j->text, j->words[i].b0, j->words[i].b1);
        float d = j->words[i + 1].t0 - j->words[i].t0;
        if (!chars || d <= 0.0f) continue;
        int b = (int)(d / (float)chars / 0.02f);
        bins[b > 39 ? 39 : b]++;
        n++;
    }
    for (int b = 0, sum = 0; b < 40 && n; b++)
        if (2 * (sum += bins[b]) >= n) return ((float)b + 0.5f) * 0.02f;
    return 0.15f;
}

/* The place where the voice changes at time t: the nearest one, better the end of a sentence. */
static size_t place_of_turn(const job_t *j, float t) {
    size_t best = 0;
    float best_d = 0.6f;
    uint32_t c;
    for (size_t p = next_char(j->text, 0, j->len, &c); p < j->len; p = next_char(j->text, p, j->len, &c)) {
        float from = -1.0f, to = -1.0f;
        int rank = rank_of(j, p);
        if (rank == NEVER || silence_at(j, p, &from, &to) < 0.0f || to < 0.0f) continue;
        float d = t < from ? from - t : t > to ? t - to : 0.0f;
        if (rank < COMMA) d += 0.15f;
        if (d < best_d) { best_d = d; best = p; }
    }
    return best;
}

/* ---------------- Lines ---------------- */

/* How many times the usual pause ends a line here, between two Japanese or Chinese letters, however short the
 * line: はい|どうぞ, 切符|私は. 0: not here. Word times are not exact enough to trust a pause after a single
 * kanji (港|町), inside katakana, or before hiragana that may belong to the word before it (印刷|されて). */
static float long_silence(const job_t *j, size_t p) {
    uint32_t before, next, last;
    size_t at = prev_char(j->text, p, j->len, &before);
    next_char(j->text, p, j->len, &next);
    if (!lines_counts(before) || !lines_counts(next) || is_spaced(before) || is_spaced(next)) return 0.0f;
    if (one_of(next, "ーぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ々") || (is_katakana(before) && is_katakana(next))) return 0.0f;
    if (is_kanji(before)) {
        if (at == 0) return 0.0f;
        prev_char(j->text, at, j->len, &last);
        if (!is_kanji(last)) return 0.0f;
    }
    if (is_hiragana(next)) return ending_of(j, p) && !(one_of(before, "てで") && one_of(next, "い")) ? 1.5f : 0.0f;
    return 1.0f;
}

/* Is this text without marks? In fast talk the model leaves them out for whole stretches; between two
 * commas of ordinary speech there are fewer than MARKLESS characters. */
enum { MARKLESS = 20 };
static bool is_bare(const job_t *j, size_t lo, size_t hi) {
    uint32_t c;
    size_t p, a = lo, b = hi;
    while (a > 0 && (p = prev_char(j->text, a, j->len, &c), !is_mark(c))) a = p;
    while (b < j->len && (p = next_char(j->text, b, j->len, &c), !is_mark(c))) b = p;
    for (p = lo; p < hi;) {
        p = next_char(j->text, p, hi, &c);
        if (is_mark(c) && p < hi) return false;
    }
    return lines_count(j->text, a, b) >= MARKLESS || (a == 0 && b == j->len && (hi < b || !is_mark(c)));
}

/* Fewer than one mark in 30 characters? In clear speech there is one in about 18. */
static bool has_few_marks(const job_t *j) {
    size_t marks = 0, total = lines_count(j->text, 0, j->len);
    uint32_t c;
    for (size_t p = 0; p < j->len;) {
        p = next_char(j->text, p, j->len, &c);
        marks += is_mark(c);
    }
    return total >= 30 * (marks ? marks : 1);
}

/* Does the pause at p end a sentence or clause? How long it must be depends on how fast the talk is, on what
 * stands before it (です, or the middle of a clause), and on whether punctuation is missing everywhere. */
static bool ends_by_pause(const job_t *j, size_t p, int rank, size_t shorter_side) {
    float from, to;
    int ending = ending_of(j, p);
    if (rank == NEVER) return false;
    if ((rank <= LAST && ending == 1) || (rank == IF_SILENT && ending == 2)) ending--; /* い|ません, よ|く */
    if (shorter_side < (ending == 2 || !j->few_marks ? 2u : 4u)) return false;
    float chars = ending == 2 ? 0.5f : j->few_marks ? (ending == 1 ? 0.5f : 1.5f) : (ending == 1 ? 1.5f : 3.0f);
    return silence_at(j, p, &from, &to) >= j->char_time * chars;
}

static void add_line(job_t *j, size_t lo, size_t hi) {
    uint32_t c;
    for (size_t p; lo < hi && (p = next_char(j->text, lo, hi, &c), is_space(c)); lo = p) {}
    for (size_t p; hi > lo && (p = prev_char(j->text, hi, j->len, &c), is_space(c)); hi = p) {}
    if (lo == hi) return;
    if (j->n_out == j->max_out) { /* no room: the last line holds the rest */
        lines_line_t *l = &j->out[j->n_out - 1];
        l->b1 = hi;
        for (int i = 0; i < j->n_words; i++)
            if (l->timed && j->words[i].b0 < hi && j->words[i].b1 > l->b0 && j->words[i].t1 > l->t1) l->t1 = j->words[i].t1;
        return;
    }
    lines_line_t *l = &j->out[j->n_out++];
    *l = (lines_line_t){lo, hi, 0.0f, 0.0f, false};
    for (int i = 0; i < j->n_words; i++) {
        const lines_word_t *w = &j->words[i];
        if (w->b1 <= lo || w->b0 >= hi) continue;
        if (!l->timed || w->t0 < l->t0) l->t0 = w->t0;
        if (!l->timed || w->t1 > l->t1) l->t1 = w->t1;
        l->timed = true;
    }
}

static void cut(job_t *j, size_t lo, size_t hi) {
    const lines_limits_t *lim = j->limits;
    const size_t total = lines_count(j->text, lo, hi);
    size_t in_spaced = 0;
    size_t best = 0, before = 0;
    float best_score = -1e9f;
    uint32_t c;

    for (size_t p = lo; p < hi;) {
        size_t q = next_char(j->text, p, hi, &c);
        if (lines_counts(c) && is_spaced(c)) in_spaced++;
        p = q;
    }
    const size_t limit = (size_t)(2 * in_spaced > total ? lim->max_chars_spaced : lim->max_chars);
    const size_t least = limit / 6;

    /* Text without marks: fast talk, where the model often leaves them out. Pauses and endings tell the sentences. */
    const bool spaced = 2 * in_spaced > total;
    const bool bare = !spaced && (j->few_marks || is_bare(j, lo, hi));

    for (int i = 0; i < lim->n_turns && !best; i++) {
        size_t p = place_of_turn(j, lim->turns[i]);
        if (p > lo && p < hi && lines_count(j->text, lo, p) && lines_count(j->text, p, hi)) best = p;
    }
    for (size_t p = next_char(j->text, lo, hi, &c); !best && p < hi; p = next_char(j->text, p, hi, &c)) {
        before += lines_counts(c);
        int rank = rank_of(j, p);
        float from, to;
        if (!before || before == total) continue;
        const float times = long_silence(j, p);
        if (times > 0.0f && silence_at(j, p, &from, &to) >= lim->pause * times) { best = p; continue; }
        if (rank == NEVER) continue;
        if (rank == SENTENCE && before >= 2 && total - before >= 2) best = p;
        else if (bare && ends_by_pause(j, p, rank, before < total - before ? before : total - before)) best = p;
        else if (!spaced && rank == COMMA && before >= 3 && total - before >= 3 && silence_at(j, p, &from, &to) >= j->char_time) best = p;
        else if ((rank >= COMMA || (before >= 3 && total - before >= 3)) && silence_at(j, p, &from, &to) >= lim->pause * (rank <= LAST || (rank == WEAK && is_space(c)) ? 1.5f : 1.0f)) best = p;
    }
    if (!best && total > limit) {
        before = 0;
        for (size_t p = next_char(j->text, lo, hi, &c); p < hi; p = next_char(j->text, p, hi, &c)) {
            before += lines_counts(c);
            int rank = rank_of(j, p);
            float from, to;
            if (rank == NEVER || before < least || total - before < least) continue;
            float silence = silence_at(j, p, &from, &to);
            if (silence < 0.0f || (rank == IF_SILENT && silence < 0.2f)) continue;
            float score = 0.35f * (float)(rank - WEAK) * (rank == GOOD ? 0.8f : 1.0f) + fminf(silence, 0.6f) / 1.2f -
                          2.0f * fabsf((float)before / (float)total - 0.5f);
            if (score > best_score) { best_score = score; best = p; }
        }
    }
    if (!best) { add_line(j, lo, hi); return; }
    cut(j, lo, best);
    cut(j, best, hi);
}

int lines_cut(const char *text, size_t len, const lines_word_t *words, int n_words,
              const lines_limits_t *limits, lines_line_t *out, int max_lines) {
    job_t j = {text, len, words, n_words, limits, out, 0, max_lines, 0.0f, false};
    j.char_time = char_time(&j);
    j.few_marks = has_few_marks(&j);
    if (len > 0 && max_lines > 0) cut(&j, 0, len);
    return j.n_out;
}
