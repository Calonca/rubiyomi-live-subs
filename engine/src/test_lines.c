/* Checks where lines.c ends a line.
 *
 *     gcc -o /tmp/test_lines engine/src/test_lines.c engine/src/lines.c -lm && /tmp/test_lines
 *
 * The sentences about Australia and 1,400 people, about the song (バジャン) and about 技術決定論 are
 * from Google FLEURS (Conneau et al., 2022, https://huggingface.co/datasets/google/fleurs, CC BY 4.0),
 * shortened or changed. The others were written for this test.
 */
#include "lines.h"

#include <stdio.h>
#include <string.h>

static int failed;

/* tokens: the parts of a sentence as they were timed, separated by |, with 0.3 s of silence
 * after each. want: the lines, separated by |. */
static void check(const char *name, const char *tokens, lines_limits_t limits, const char *want) {
    char text[1024], got[2048] = "", joined[1024] = "";
    lines_word_t words[128];
    lines_line_t lines[64];
    size_t len = 0;
    int n = 0;
    words[0].b0 = 0;
    for (const char *p = tokens;; p++) {
        if (*p && *p != '|') { text[len++] = *p; continue; }
        words[n].b1 = len;
        words[n].t0 = 0.5f * (float)n;
        words[n].t1 = 0.5f * (float)n + 0.2f;
        n++;
        if (!*p) break;
        words[n].b0 = len;
    }
    text[len] = 0;
    int k = lines_cut(text, len, words, n, &limits, lines, 64);
    size_t at = 0;
    for (int i = 0; i < k; i++) {
        if (i) strcat(got, "|");
        strncat(got, text + lines[i].b0, lines[i].b1 - lines[i].b0);
        strncat(joined, text + at, lines[i].b1 - at); /* with the spaces between the lines */
        at = lines[i].b1;
        if (!lines[i].timed || lines[i].t1 <= lines[i].t0 || (i && lines[i].t0 < lines[i - 1].t1)) { printf("wrong times in line %d: ", i); failed++; }
    }
    bool same = !strcmp(joined, text), right = !strcmp(got, want);
    printf("%s %s: %s\n", same && right ? "ok   " : "WRONG", name, got);
    if (!right) printf("      expected: %s\n", want);
    failed += !same || !right;
}

int main(void) {
    const lines_limits_t PAUSES = {24, 62, 0.25f, NULL, 0}; /* every silence ends a line */
    const lines_limits_t SHORT = {12, 24, 5.0f, NULL, 0};   /* only the length does */
    const lines_limits_t LONG = {24, 62, 5.0f, NULL, 0};    /* only the ends of sentences do */
    const float at[] = {1.8f};
    const lines_limits_t TURN = {24, 62, 5.0f, at, 1};

    /* As the model's tokens came for a sentence that was once shown as "opp ose" and "rep ublic". */
    const char *en = "those| who| opp|ose| Australia| becoming| a| rep|ublic| grew| by| 8|%| since| 2|008|.";
    check("a silence inside a word", en, PAUSES, "those|who oppose|Australia|becoming|a republic|grew|by 8%|since|2008.");
    check("English, too long", en, SHORT, "those who oppose|Australia becoming|a republic grew|by 8% since 2008.");
    check("Italian", "contr|arie| al| pass|aggio| dell|'|Australia| sono| aument|ate", PAUSES, "contrarie|al passaggio|dell'Australia|sono|aumentate");
    check("the comma of a number", "around| twelve| thousand| and| 1|,|400| people| were| asked", SHORT, "around twelve thousand|and 1,400 people were asked");
    check("another voice", "we| could| do| that| yes| exactly", TURN, "we could do that|yes exactly");
    check("Dr. and No.", "Dr|.| Smith| has| No|.| 5| here|.| No|.| Really|.", LONG, "Dr. Smith has No. 5 here.|No.|Really.");
    check("Japanese, silence", "その後|落下シーンが|先頭に立って|バジャンを|歌いました", PAUSES, "その後落下シーンが|先頭に立って|バジャンを|歌いました");
    check("Japanese, no particle first", "技術決定論|の|解釈|は|二つの|一般論|を|共有して|います", SHORT, "技術決定論の解釈は|二つの一般論を|共有しています");
    check("Japanese sentences", "パン|が|焼けた|。|「|まだ|熱い|です|。|」|姉|は|笑った|。", LONG, "パンが焼けた。|「まだ熱いです。」|姉は笑った。");
    check("no marks, endings and pauses", "洗濯物|は|乾きました|庭|の|トマト|も|赤い|です|籠|を|取って|きましょう", LONG, "洗濯物は乾きました|庭のトマトも赤いです|籠を取ってきましょう");
    check("too long, no particles", "市立|図書館|ロビー|写真|パネル|展示", SHORT, "市立図書館ロビー|写真パネル展示");
    check("a pause after a single kanji", "週末|は|港|町|の|朝市|で|魚|を|買いました|新鮮|でした", PAUSES, "週末は|港町の|朝市で|魚を|買いました|新鮮でした");
    check("double angle brackets", "夕方|に|なると|《|閉店|します|》|と|放送|が|流れます", PAUSES, "夕方になると|《閉店します》と|放送が|流れます");
    printf(failed ? "%d WRONG\n" : "ALL LINE CHECKS PASSED\n", failed);
    return failed != 0;
}
