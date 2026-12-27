// japanese.js — which subtitle lines are Japanese and get words. With Japanese chosen, every line
// with Japanese letters is. On "Automatic" the text of each line tells. In the page, in the
// offscreen document and in the service worker.
(() => {
  const LETTERS = /[\u3040-\u30ff\u3400-\u9fff]/;
  const KANA = /[ぁ-ゖァ-ヺｦ-ﾝ]/; // Chinese has none
  const KANJI = /[\u3400-\u9fff]/g;
  // A Japanese sentence of this many kanji has kana between them.
  const CHINESE_FROM = 10;

  /** Japanese for certain: only these lines may go to an online dictionary. */
  const sure = (text, lang) => (lang === 'ja' ? LETTERS.test(text) : lang === 'auto' && KANA.test(text));

  /**
   * A judge for the lines of one session, in their order: `(text, lang) => boolean`. A line with
   * only kanji can be Japanese or Chinese: on "Automatic" it is what the lines before it were.
   */
  function judge() {
    let before = false;
    return (text, lang) => {
      if (lang !== 'auto') return sure(text, lang);
      if (KANA.test(text)) before = true;
      else if ((text.match(KANJI) || []).length >= CHINESE_FROM) before = false;
      return before && LETTERS.test(text);
    };
  }

  globalThis.__rubiyomiJapanese = { LETTERS, sure, judge, chosen: (lang) => lang === 'ja' || lang === 'auto' };
})();
