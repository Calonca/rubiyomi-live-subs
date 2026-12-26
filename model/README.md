---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
base_model_relation: quantized
pipeline_tag: automatic-speech-recognition
language: [ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh]
tags: [gguf, transcribe.cpp, webgpu, browser, speech-recognition]
---

# Cohere Transcribe 2 Nano, 4-bit GGUF

[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), made smaller:
347 MB in one GGUF file. This is not an official Cohere release, and Cohere does not endorse it.

`cohere-transcribe-2.0-nano-Q4_1.gguf` holds everything:

| Inside | Size | Numbers |
|---|---|---|
| Encoder and decoder layers | 263 MB | 4 bits (`Q4_1`) |
| Embedding, and the bridge from encoder to decoder | 19 MB | 8 bits (`Q8_0`) |
| First linear layer of the encoder | 6 MB | 16 bits (`BF16`) |
| Word timing | 54 MB | 32 bits |
| Settings, tokenizer, mel filters and all small weights | 5 MB | |

It is the model of [Rubiyomi Live Subs](https://github.com/Calonca/rubiyomi-live-subs), a Chrome extension
for live subtitles, which downloads the first 293 MB (all but the word timing) when first started.
`SHA256SUMS` has the checksums.

## Use it

The GGUF has the names and settings of [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp):

```sh
transcribe-cli -m cohere-transcribe-2.0-nano-Q4_1.gguf -l ja recording.wav    # 16 kHz, one channel
```

Tested with its commit fcdf11c on the processor. llama.cpp and CrispASR do not open it, going by their
source code of December 2026: they expect other names. For most uses transcribe.cpp's
[own files](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf) are as good, in more
sizes. This one exists because the extension reads it directly: its engine gets exactly its own numbers
back, without rounding them again.
[How the file is made](https://github.com/Calonca/rubiyomi-live-subs/blob/main/engine/pack/GGUF.md).

## Mistakes, compared with the original

Japanese, 34 minutes from the test part of [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC BY 4.0), 7,179 characters. Character error rate without spaces, punctuation and letter case.

| | Characters wrong |
|---|---|
| Original, 32-bit | 8.9% (639) |
| This model, in the extension's engine | 9.9% (708) |

Both heard the recordings in pieces of up to 35 seconds. The extension now uses shorter ones.
Both skip some whole sentences in long recordings, which is about half of these mistakes.
In these recordings the women are about 40 dB quieter than the men, and the model often skips a quiet voice after a loud one.

FLEURS is clear, read speech; expect more mistakes with music, noise or several people talking.

In transcribe.cpp, on 222 single sentences from FLEURS (Japanese in characters, the others in words):

| | Japanese (142) | English (40) | Italian (40) |
|---|---|---|---|
| This file | 4.14% | 4.02% | 1.68% |
| transcribe.cpp's Q4_K_M (335 MB) | 3.97% | 4.02% | 1.57% |

These differences are within chance: this file is not more accurate than theirs, nor clearly worse. The other languages were not tested.

## Licence

Apache 2.0, as the original. `NOTICE` lists the changes.
