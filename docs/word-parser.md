# The word finder

`crates/word-parser` finds the words of a Japanese text: for each its place, dictionary form, reading in
this sentence, JMdict entry and inflection. It works offline, in Rust without dependencies, and compiles
to WebAssembly.

It took the place of an earlier finder, which used [lindera](https://github.com/lindera/lindera) with IPADIC and
JMdict in SQLite. Before that was removed, both were measured on the same data. The tables below keep those
results of December 2026, under "Earlier"; they can't be measured again from this repository.

## How it works

1. **Normalising** (`normal.rs`). Drawn-out sounds, small vowels, doubled vowels and a final っ are tried
   with and without, and the cheapest cut decides. A map leads every place back to the original text.
2. **Morphemes** (`morph.rs`). SudachiDict's small lexicon and connection costs, run forwards and
   backwards. This gives, for every place, how much more a cut there costs than the best one.
3. **Words** (`words.rs`). Candidates are JMdict's spellings, inflected forms taken back to JMdict verbs and
   adjectives (`deconjugate.rs`), する verbs, numbers with counters, names and stutters. The cheapest
   way through wins. The cost adds up the morphemes' verdict, how usual the word is, and its reading.

The rules for inflected forms are those of [JL](https://github.com/rampaa/JL), based on
[Nazeka](https://github.com/wareya/nazeka), unchanged. How usual a word is comes from JMdict's own marks
and from counts in the Tanaka corpus.

In the captions every word with a JMdict entry can be clicked and takes the colour of its card, particles
(の, には) and endings (です, だろう) included. What has no entry stays plain text: punctuation, names, plain
numbers, stutters and unknown words. A な before a noun (綺麗な花) opens だ, whose form it is, and not the
particle of 行くな: the morphemes tell the two apart.

## Sizes

Downloads of the dictionaries, and unpacked, in MB:

| | Download | Unpacked |
|---|---|---|
| **This finder**: SudachiDict small, JMdict with meanings, rules | **10** | **37** |
| Earlier finder: IPADIC and JMdict | 21 | 95 |
| SudachiDict small, as published, without JMdict | 42 | 123 |
| SudachiDict core, as published, without JMdict | 72 | 217 |
| SudachiDict full, as published, without JMdict | 127 | 360 |

The connection costs alone are 71.5 MB in every published size. That ruled out Sudachi itself. This
finder keeps the small lexicon without classical inflections, and merges near-equal rows and columns of the
costs from 5981 × 5981 to 736 × 1070, in one byte each. How much accuracy the merging costs was not
measured, nor were the speed and memory of Sudachi itself: size decided before that.

## Speed, load time and memory

One core of an 8-core desktop, 20,000 sentences of the Tanaka corpus, one call per line:

| | Now | Earlier |
|---|---|---|
| Native, lines per second | 5,000 to 6,800 | 6,700 |
| WebAssembly in Node, lines per second | 3,800 to 5,000 | 5,000 |
| Native, load / memory | 20 ms / 39 MB | 44 ms / 50 MB |
| Chrome, first load with unpacking | 1.2 s | 2.0 s |
| Chrome, later loads | 0.04 s | 0.09 s |
| Chrome, WebAssembly memory | 42 MB | 141 MB |

The rules for inflected forms are looked up by the last letter of their ending, as nearly all of them fail
at that letter. Trying every rule gives the same words at a third of the speed natively, and about 15 % slower
as WebAssembly. The earlier finder's native memory leaves out what SQLite reads from the file as needed.

## Accuracy

Costs were set on tuning data only: the training part of UD Japanese GSD, a part of the Tanaka corpus, the
tests of ichiran and half of Jiten's tests. The test data below was run after that, and once more when the
earlier finder had gone, with the same marks. Sentences of the
Tanaka test part that nearly repeat a tuning sentence were taken out. Both finders were marked by the same
program. Where two cuts are both defensible (食べて|いる), either counts as right.

| Test data | Measure | Now | Earlier |
|---|---|---|---|
| UD GSD, news and blogs (543 sentences) | Boundaries, P / R / F1 | 99.4 / 94.4 / 96.8 | 98.2 / 98.7 / **98.5** |
| | Words, F1 | 93.3 | **96.1** |
| | Dictionary form | 98.0 % | **98.9 %** |
| | Reading | 97.5 % | 97.3 % |
| UD PUD, news and Wikipedia (1,000) | Boundaries, P / R / F1 | 99.0 / 95.3 / 97.1 | 99.2 / 99.2 / **99.2** |
| | Words, F1 | 93.7 | **97.3** |
| | Dictionary form | 98.0 % | **99.3 %** |
| | Reading | **98.8 %** | 97.2 % |
| Tanaka corpus (7,881) | JMdict entry | **88.7 %** | 66.3 % |
| | Entry, spelling shared by several | **95.8 %** | 62.0 % |
| Jiten's tests, other half (561) | Boundaries, F1 | **90.8** | 82.6 |
| | Words, F1 | **69.0** | 61.7 |
| Jiten's entry tests, other half (537) | JMdict entry | **67.0 %** | 44.9 % |

How to read this:

- This finder is much better at the entry a word belongs to and at casual speech. The earlier one cut
  written text closer to the UD convention. On the tuning data about a third of its differences are
  hiragana only, mostly grammar that JMdict lists as one word (には, とは), which it keeps together and UD cuts.
- The counts of this finder come from other sentences of the Tanaka corpus. Its result there profits
  from that, and is the least neutral of the table.
- Jiten's tests are sentences that once went wrong there. They follow Jiten's own way of joining words, which
  this finder does not copy, so the F1 of whole words is low for both.
- No open corpus of casual speech with words and readings was found; the known ones hide their text.

85 spoken lines written for this project (`crates/word-parser-tools/data/spoken.txt`) are kept apart,
because their author also wrote the finder and looked at the results while working on it: words F1 84.9 now, 87.2 earlier;
dictionary form 98.2 % and 97.1 %; reading 100 % and 96.4 % (56 words or fewer).

### Weak points

With JL's rules as they are, these come out wrong:

- たって after a past form: 謝ったって is 謝った + って. たろう: 見たろう is 見 + たろう.
- たげる: 読んだげる is 読んだ + げる ("gel"). んだ for ている: 行ってんだ is 行って + んだ.

Others: phrases of JMdict are sometimes joined where a learner would expect two words (お腹すいた); common
names are found, but not unusual ones (炭治郎, 禰豆子); a word with a voiced first sound (会社 as がいしゃ) keeps its plain
reading.

## How Jiten's parser works

Studied in [Sirush/Jiten](https://github.com/Sirush/Jiten), commit `3183c9f`, by reading. Nothing of it was run.

1. **Cleaning.** Removes furigana but keeps it as a hint, joins subtitle lines into sentences with a
   tree model, and rewrites casual spelling. About 134 replacements, many for one phrase, force or
   prevent a cut. The text changes, so places are searched for again later.
2. **Sudachi**, a build of its own, in mode B, with the full dictionary and a user dictionary of 216,000 rows
   made mostly from JMdict and JMnedict.
3. **65 stages over the tokens**: 13 split, 31 repair, 15 combine, 4 clean up, 2 choose readings. Inflected
   words grow token by token, as long as the deconjugator leads the joined text back to the base form.
4. **Joins from the dictionary**: nouns up to 8 tokens, verbs up to 5, phrases up to 8. Then 10
   hard rules about neighbours.
5. **Cutting again** where nothing was found: a small search over dictionary words, without connection costs.
6. **Lookup and points**: each candidate entry gets points for spelling, priority, frequency, part of speech,
   Sudachi's lemma and reading. An exact spelling counts most.
7. **Second pass with neighbours**: 46 rules, 34,000 noun and verb pairs, and a model of word senses.
8. **Filters** delete short kana words that look like noise. Unknown words and punctuation are left out.

It needs a Postgres database, whose word frequencies are not in the repository.

Taken over as ideas, not code: the deconjugator decides what may be joined; exact spelling and usual words come first;
unknown words stay whole. Not taken over: changing the text before parsing, and the many repairs of single
Sudachi errors.

### What Jiten uses, and its licence

| Part | Licence | Here |
|---|---|---|
| Jiten's code | Apache-2.0 | Not used |
| sudachi.rs | Apache-2.0 | Unknown-word costs taken from its `unk.def` |
| Sudachi library in Jiten's folder | None stated | Not used |
| SudachiDict | Apache-2.0, with UniDic's BSD notice; core and full also NEologd | Small, from its makers |
| Deconjugation rules (JL, Nazeka) | Apache-2.0 | Used, from JL |
| JMdict, JMnedict | CC BY-SA 4.0 (EDRDG), needs credit and regular updates | JMdict, from EDRDG |
| `user_dic` | None stated, made from JMdict | Not used |
| `wsd_model.bin` (56 MB), `noun_verb_collocations.tsv`, name models | CC BY-SA 4.0; the texts they were trained on are not fully named | Not used |
| Sentence-end models | None stated | Not used |
| `kanji_scale_groups.tsv` | Partly AGPL-3.0 (Kanji Grid) | Not for parsing, not used |
| `lapis.apkg` | GPL-3.0 (Lapis) | Not for parsing, not used |

The licences of the NuGet packages Jiten names were not checked.

## Licences

The code is MIT. JMdict and everything made from it stay under CC BY-SA 4.0 as separate data; EDRDG also asks
for regular updates, so every build takes the newest JMdict. The rules, SudachiDict and the Tanaka
corpus (CC BY 2.0 FR) are credited in `THIRD_PARTY_NOTICES.txt`.

### GPL and AGPL

None is used, and none is needed. What was found, and would mean offering the whole extension under that licence:

| | Licence | What it would give |
|---|---|---|
| [Yomitan](https://github.com/yomidevs/yomitan) | GPL-3.0-or-later | More rules for inflected and casual forms |
| [10ten Japanese Reader](https://github.com/birchill/10ten-ja-reader) | GPL-3.0-or-later | The same |
| [pykakasi](https://github.com/miurahr/pykakasi) | GPL-3.0-or-later | Readings; SudachiDict has them |
| [SKK dictionaries](https://github.com/skk-dev/dict) | GPL-2.0-or-later (small file; others not checked) | Spellings; JMdict has them |
| [UniDic](https://clrd.ninjal.ac.jp/unidic/), [MeCab](https://github.com/taku910/mecab) | GPL, LGPL or BSD, at choice | With BSD chosen, no GPL duty |

### Left out for their terms

The word lists of BCCWJ and CEJC (no redistribution), wordfreq (its authors exclude AI tools), the JPDB list (no licence)
and the Leeds list (licence not found). [TUBELEX-ja](https://github.com/naist-nlp/tubelex) (BSD, counts from
YouTube subtitles) is the best candidate for better counts of spoken words.

## Trying and measuring

```sh
tool/build.sh words dict             # the finder and its dictionary
python3 tool/word_page.py            # a page to try it, at http://localhost:8791
cargo run --release -p word-parser-tools --bin words target/dict/words.pack 食べさせられなかった
python3 tool/test_finder.py          # in the extension: words, cards, load time, memory
node tool/word_speed.mjs             # as WebAssembly in Node
cargo run --release -p word-parser-tools --bin speed target/dict

tool/word_parser_data.sh target/dict/data tests                               # also fetches the test data, at fixed commits
cargo run --release -p word-parser-tools --bin measure target/dict tune       # marks on the tuning data, and can list the errors
cargo run --release -p word-parser-tools --bin measure target/dict test       # only the marks
```
