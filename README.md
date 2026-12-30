<div align="center">

<img src="extension/icons/logo.svg" alt="" width="88">

# Rubiyomi Live Subs

**Live subtitles for any tab in Chrome, with a Japanese dictionary one click away**

[Install](#install) · [Try it in the browser](https://calonca.github.io/rubiyomi-live-subs/) · [Releases](https://github.com/Calonca/rubiyomi-live-subs/releases) · [Privacy](PRIVACY.md)

[![CI](https://github.com/Calonca/rubiyomi-live-subs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Calonca/rubiyomi-live-subs/actions/workflows/ci.yml)

<img src="docs/images/word-card.webp" alt="A video of snow monkeys in a hot spring with a coloured Japanese subtitle and an open word card with the reading and meaning of a word" width="820">

</div>

A Chrome extension that writes live subtitles for the sound of any tab. The speech recognition
runs on your own graphics card; no sound is sent to a server. The subtitles stay on your computer
too. Only with an online flashcard service, after you agree, words from them are sent, and the line
of a word you add or mark.

- **Japanese subtitles are for learning.** Click a word for its reading and meanings. Words are
  coloured by your cards in Anki, jpdb.io or jiten.moe, or by their stage on WaniKani, and you can
  grade or add cards from the video. The video pauses while a word is open; **Pause the video while a
  word is open** under **Words and flashcards** turns that off.
- **Fourteen languages**, or automatic detection: Arabic, Chinese, Dutch, English, French, German,
  Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.
- **Look-ahead.** Where a video player has already loaded the next seconds, the extension
  transcribes them early. Lines then appear in time with the speech, with fewer mistakes.

| Press Start in the tab with the video | Colours from your flashcards |
|---|---|
| <img src="docs/images/start.webp" alt="The popup of the extension with the button Start subtitles"> | <img src="docs/images/flashcards.webp" alt="The settings for words and flashcards"> |

<sub>Clip in the first picture: [【長野1泊2日】サルの入浴する温泉に行ってきた（地獄谷野猿公苑） 3/10-101](https://www.youtube.com/watch?v=2YHJa3ixJ5k)
by Suit Travel, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/); a still from it, colours adjusted, with subtitles and a word card added.</sub>

## Install

You need Chrome 116 or newer, a graphics card that Chrome can use through WebGPU (see "WebGPU" in
`chrome://gpu`), and about 300 MB of disk space.

1. Download `rubiyomi-live-subs-VERSION.zip` from the releases and unpack it.
2. Open `chrome://extensions`, turn on **Developer mode**, press **Load unpacked** and choose the
   unpacked folder.
3. Open a tab with a video, click the extension's icon and press **Start subtitles**.

The first start downloads the speech model (293 MB) from
[Hugging Face](https://huggingface.co/Calonca/cohere-transcribe-2.0-nano-gguf) and checks it.
Chrome keeps it, and updates of the extension do not download it again. To install without a
connection, put the GGUF file from the model's page in a folder and use **Load model from folder** in the settings.

The model is a GGUF file, which [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
opens too. [How it is made](engine/pack/GGUF.md), step by step.

On Linux, WebGPU is often turned off in Chrome. Open `chrome://flags/#enable-vulkan`, choose
**Enabled** and restart Chrome. This is needed only once, and the popup has a button for it. It also
shows a terminal command that does the same for one start of Chrome.

## What leaves your computer

The sound never does. The first start downloads the speech model from Hugging Face. The words of
Japanese subtitles are found on your computer. If you choose jpdb.io or jiten.moe as the flashcard app
and agree in the popup, a word you grade, add or mark is sent, some with their line. jiten.moe also
gets the words of the subtitles as dictionary numbers, for their colours, but not those of videos with
copy protection. WaniKani gets your reviews, and Anki on your own computer the cards you add, if you
choose them. Nothing is collected by us.
[PRIVACY.md](PRIVACY.md) says exactly what goes where, what is stored and how to delete it.

## Permissions

| Permission | Why |
|---|---|
| `tabCapture` | To hear the tab you press Start on. It keeps playing. |
| `activeTab`, `scripting` | To draw the subtitles in that tab. |
| `offscreen` | A hidden page of the extension holds the sound and the speech engine. It is closed a minute after Stop. |
| `storage` | Your settings, and the words of your cards for their colours. |
| `*.youtube.com` | YouTube loads sound early. A small script has to be there before the player, so look-ahead can start at once. Until you press Start it only keeps the last few MB of loaded sound in that page's memory, and sends nothing anywhere. |
| `jpdb.io`, `api.jiten.moe`, `api.wanikani.com` | Optional: Chrome asks you when you save the key of one of them. Removing the key takes the permission back. |
| `127.0.0.1`, `localhost` | Optional: for AnkiConnect on your own computer. Chrome asks you when you first use Anki. Choosing another flashcard app takes the permission back. |

## How many mistakes

All on Japanese sentences from [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC BY 4.0), joined into recordings of about 3 minutes.

**Look-ahead subtitles: 3.29% of characters wrong** (216 of 6,556), single recordings 1.1% to 8.0%.
Measured on 25 December 2026, with pieces of 10 to 20 s, on 11 recordings (30 minutes, dev part) that
no setting was chosen on.

The rows below come from other recordings, so do not compare them with the figure above: 34 minutes
from the test part, 142 different sentences in 12 recordings, a woman and a man in turn, measured with
`tool/measure.py`.

| | Characters wrong |
|---|---|
| Cohere's original model, whole recording | 8.9% (639) |
| Our small model, whole recording | 9.9% (708) |
| Live subtitles | 11.0% (793) |

Single recordings range from 2% to 22%. About half of the mistakes in the first two rows are whole
sentences that the model skips in a long recording. The original model does this too. In these
recordings the women are about 40 dB quieter than the men, and the model often skips a quiet voice
after a loud one.

A mistake is a character to insert, delete or replace to get from the subtitles to the reference
text, divided by the length of that text (7,179 characters for the table). Spaces, punctuation, letter
case and full-width forms are ignored. A correct word in another spelling (三 for 3) counts as a
mistake, everywhere alike.

**These numbers say little about films and series.** FLEURS is clear, read speech without music.
Expect more mistakes with music, noise, people talking at once, slang and names.

## Limits

- Look-ahead needs a site that loads sound early. Everything else, such as live streams, gets live
  subtitles.
- Look-ahead stays off for videos with copy protection, also if their sound is not encrypted. They
  get live subtitles, and jiten.moe is not asked for the colours of their words. This lasts until the page is loaded again. An
  embedded player from another website that may be protected is treated as protected.
  [PRIVACY.md](PRIVACY.md) names what is not noticed.
- A live stream paused for a word plays on from there, so it is then behind the live moment. The
  player's own button goes back to it. Calls and players inside a frame of another website are not
  paused.
- Live subtitles run a little behind the speech and correct themselves while a sentence is spoken.
- Word cards, colours and the dictionary are for Japanese only, with English meanings. On
  **Automatic**, every line is judged by its own text: a line with kana is Japanese.
- With Chrome's own Live Caption on as well, its text jumps, because it hears the sound twice. **Use
  with Chrome's Live Caption** in the settings stops that; the sound then comes slightly later.
- The model can invent text on singing or noise. **Skip music** hides most of it, and
  sometimes a real short line too.
- Only the tab you started is heard, one at a time. Tested mainly with Japanese, in Chrome on Linux
  with an AMD graphics card.

## Build

Needs podman, Python 3 and curl; nothing is installed on your computer.

```sh
tool/build.sh          # all steps, then dist/rubiyomi-live-subs-VERSION.zip
tool/build.sh files    # only copy changed shaders and scripts; its header lists the steps
```

Then load the `extension/` folder unpacked. [`engine/`](engine/README.md) explains the speech engine
and how the model files are made.

The website is in [`site/`](site). It runs the engine of the built extension:

```sh
tool/build.sh engine files        # the engine only
python3 tool/make_site.py --serve # builds dist/site and serves it at http://localhost:8790/rubiyomi-live-subs/
```

## Test

```sh
cargo test                                    # word finder
python3 tool/test_menu.py                     # word card, Anki, popup
python3 tool/test_services.py                 # jpdb.io, jiten.moe, WaniKani, the agreement and copy protection, with stand-ins
python3 tool/test_access.py                   # what Chrome is asked to allow, and the messages without it
python3 tool/test_finder.py                   # word finder: words, cards, old dictionaries deleted, load time and memory
python3 tool/test_cache.py                    # subtitles when seeking
python3 tool/test_ahead.py                    # look-ahead timing
python3 tool/test_pause.py                    # the video stands still while a word is open
python3 tool/test_fullscreen.py               # full screen and the player's keys with subtitles on
python3 tool/test_gguf.py                     # download of the model (needs its GGUF)
python3 tool/test_close.py                    # the memory is free again a minute after Stop
python3 tool/test_site.py                     # website without a graphics card
node tool/test_ahead_queue.mjs                # look-ahead loses no sound (no browser)
node tool/test_skipped.mjs                    # look-ahead skips and cuts no sentence (no browser)
node tool/test_switch.mjs                     # look-ahead writes every language it hears (no browser)
node tool/test_offscreen_page.mjs             # order of Start, Stop and freeing the memory (no browser)
python3 tool/fleurs.py                        # downloads FLEURS into ~/.cache (450 MB)
python3 tool/measure.py run && python3 tool/measure.py show
```

The Python tests start a headless Chrome of their own with a temporary profile and no sound.

GitHub builds the extension and runs these tests for every pull request, without a graphics card and
without `test_gguf.py`. A tag such as `v0.1.0` does the same and attaches the zip to a draft release.

## Licence

The code is under the [MIT licence](LICENSE). The models and dictionaries have their own licences,
listed in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt):

- Speech model: [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), Apache 2.0, made smaller for the browser.
- [JMdict](https://www.edrdg.org/wiki/index.php/JMdict-EDICT_Dictionary_Project), the property of the
  [Electronic Dictionary Research and Development Group](https://www.edrdg.org/), used in conformance
  with the Group's [licence](https://www.edrdg.org/edrdg/licence.html), CC BY-SA 4.0. Every build takes its newest version,
  or the last one downloaded if its server does not answer.
- The word card and flashcard services come from [Rubiyomi](https://github.com/Calonca/rubiyomi) (MIT).
  Kevin Hermann contributed its jiten.moe support.
- [SudachiDict](https://github.com/WorksApplications/SudachiDict) (Works Applications), the rules of
  [JL](https://github.com/rampaa/JL) and [Nazeka](https://github.com/wareya/nazeka), the Tanaka corpus,
  Silero VAD, pyannote segmentation.

This project is not affiliated with Cohere, jpdb.io, jiten.moe, WaniKani, Anki or any of the others.
