# Rubiyomi Live Subs

A Chrome extension that writes live subtitles for the sound of any tab. The speech recognition
runs on your own graphics card; no sound is sent to a server. Captions stay on your computer too,
unless you connect jpdb.io or jiten.moe for Japanese words.

- **Japanese captions are for learning.** Click a word for its reading and meanings. Words are
  coloured by your cards in Anki, jpdb.io or jiten.moe, or by their stage on WaniKani, and you can
  grade or add cards from the video.
- **Fourteen languages**, or automatic detection: Arabic, Chinese, Dutch, English, French, German,
  Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.
- **Look-ahead.** Where a video player has already loaded the next seconds, the extension
  transcribes them early. Lines then appear in time with the speech, with fewer mistakes.

## Folders

| Folder | What it holds |
|---|---|
| `engine/` | the speech engine: C and WebGPU, and the scripts that make the model files |
| `extension/` | the Chrome extension |
| `crates/` | the Japanese word finder, in Rust |
| `tool/` | build script, tests and measurements |
| `model/` | the text of the model's page |

## Licence

The code is under the [MIT licence](LICENSE). The models and dictionaries have their own licences,
listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt):

- Speech model: [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), Apache 2.0, made smaller for the browser.
- [JMdict](https://www.edrdg.org/wiki/index.php/JMdict-EDICT_Dictionary_Project), the property of the
  [Electronic Dictionary Research and Development Group](https://www.edrdg.org/), used in conformance
  with the Group's [licence](https://www.edrdg.org/edrdg/licence.html), CC BY-SA 4.0. Every build takes its newest version.
- The word finder, word card and services come from [Rubiyomi](https://github.com/Calonca/rubiyomi) (MIT).
  Kevin Hermann contributed its jiten.moe support.
- mecab-ipadic (NAIST), lindera, Silero VAD, pyannote segmentation.

This project is not affiliated with Cohere, jpdb.io, jiten.moe, WaniKani, Anki or any of the others.
