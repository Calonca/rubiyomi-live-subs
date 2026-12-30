# The word finder

The words of a Japanese line are found by `word-parser` of
[rubiyomi-core](https://github.com/Calonca/rubiyomi-core), which the extension runs as WebAssembly.
[Its documentation](https://github.com/Calonca/rubiyomi-core/blob/v0.1.0/docs/word-parser.md) says how it works, how
accurate it is, and which licences its parts have. This page is about its use here.

`crates/words-wasm/Cargo.toml` names the version by its tag. `tool/build.sh dict` builds the dictionary with the program
of the same commit, taken from `Cargo.lock`, because that program writes what the parser reads. For another version:
change the tag, run `cargo update -p word-parser`, then `tool/build.sh words dict`.

## In the captions

Every word with a JMdict entry can be clicked and takes the colour of its card, particles (の, には) and endings
(です, だろう) included. What has no entry stays plain text: punctuation, names, plain numbers, stutters and unknown words.
A な before a noun (綺麗な花) opens だ, whose form it is, and not the particle of 行くな.

## The dictionary

`tool/build.sh dict` takes the newest JMdict, at most a day old, as its licence asks for regular updates. When its server
does not answer, the last good download in `target/dict/data` is used. On GitHub that folder's downloads are kept in the
cache. A build for a tag reads the cache of the main branch.

## Load time and memory

One core of an 8-core desktop, December 2026. "Earlier" is the finder used before, lindera with IPADIC and JMdict in SQLite.

| | Now | Earlier |
|---|---|---|
| WebAssembly in Node, lines per second | 3,800 to 5,000 | 5,000 |
| Chrome, first load with unpacking | 1.2 s | 2.0 s |
| Chrome, later loads | 0.04 s | 0.09 s |
| Chrome, WebAssembly memory | 42 MB | 141 MB |

## Trying and measuring

```sh
tool/build.sh words dict             # the finder and its dictionary
python3 tool/word_page.py            # a page to try it, at http://localhost:8791
python3 tool/test_finder.py          # in the extension: words, cards, load time, memory
node tool/word_speed.mjs             # as WebAssembly in Node
```

The parser's accuracy is measured in rubiyomi-core.
