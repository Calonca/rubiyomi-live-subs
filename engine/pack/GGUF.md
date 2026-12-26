# How our GGUF file is made

GGUF is a file format for models. One file holds everything a program needs to run the model: its
settings, its tokenizer and its weights (the numbers the model learned). `pack_gguf.py` writes ours.
This page follows 64 weights through it, with the real numbers.

## What is in the file

| Part | Where | What |
|---|---|---|
| Header | bytes 0 to 23 | the letters `GGUF`, version 3, 915 weights, 130 settings |
| Metadata | from byte 24 | the settings: name = value, such as the sizes of the layers and the list of tokens |
| List of weights | after it | for each: name, shape, kind of number, and where its numbers begin |
| Numbers | the rest | one weight after the other, each at a multiple of 32 bytes |

GGUF only fixes how this is written. Every program expects its own names for settings and weights.
Ours are those of [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), so that program
opens the file. We did not write the metadata ourselves: it is copied from the file that project
publishes, and only `general.file_type` is changed.

"Weight" also means a whole matrix here, with a name such as `enc.blocks.0.attn.linear_q.weight`.
We follow its first 64 numbers.

## 1. The original numbers

Cohere stores every number in 16 bits. The first eight:

    +0.001152  +0.001457  +0.001076  +0.003326  -0.000599  +0.001396  -0.003113  -0.002213

## 2. Our group of 64

We keep only 4 bits per number, so each can be one of 16 values, 0 to 15. A group of 64 numbers
shares two more: a scale (how far apart the 16 steps are) and an offset (what 0 stands for).

    number = scale x value + offset

For this group `pack_web_cohere.py` chose scale 0.00055456 and offset -0.00350761. The first eight
values are

    8  9  8  12  5  9  1  2

and the first number comes back as 8 x 0.00055456 - 0.00350761 = +0.000929. It was +0.001152: this
difference is the price of 4 bits.

In our engine's own file two values share a byte, the first one in the lower half. 8 and 9 make the
byte `98`, then 8 and 12 make `c8`:

    98 c8 95 21 93 c7 30 20 ...

## 3. The same as two Q4_1 blocks of 32

GGUF's kind `Q4_1` uses the same formula, but for 32 numbers. So our group becomes two blocks, each
with the same scale and offset. **Nothing is rounded again.** Scale and offset are now there twice, so
a number costs 5 bits instead of 4.5, and the whole file grows by about 26 MB.

A block is 20 bytes. These are the two, at byte 14292512 of the file:

    8b 10  2f 9b  48 c9 98 3c 85 e9 91 02 93 39 17 5c 50 33 80 82
    8b 10  2f 9b  94 1f b9 95 0b 7a 0a 50 1b a9 7a 4c 42 96 6c 25
    scale  offset 16 bytes with 32 values

The values are in another order than ours: byte 1 holds numbers 1 and 17, byte 2 holds 2 and 18, and so
on. The number from the first half of the block is in the lower half of the byte.

## 4. Reading them back

- `8b 10` is the scale. The lower byte comes first, so the 16 bits are `108b`. As a half-precision
  number that is (1 + 139/1024) x 2^-11 = 0.00055456.
- `2f 9b` is the offset, in the same way: -0.00350761.
- `48` is the first of the 16 bytes. Lower half 8: number 1 is 8 x scale + offset = +0.000929, as in step 2.
  Upper half 4: number 17 is 4 x scale + offset = -0.001289. The original was -0.001198.

The extension does step 3 backwards while it downloads (`extension/gguf.js`) and gets our engine's
files back, byte for byte.

## What does not fit directly

- **Batch normalisation.** Our engine has these numbers already multiplied into the convolution before
  them. Other programs expect them apart, so the file has the original ones and the extension does the
  multiplication.
- **One matrix with another order of columns** (`enc.pre_encode.out.weight`). Our engine sorted its
  columns differently, so 32 neighbours there are not 32 neighbours here, and the groups cannot be copied.
  The file has the original 16-bit numbers, and the extension makes the 8-bit groups itself.
- **The word-timing heads** (`ts.*`, 54 MB). transcribe.cpp finds the times of words with them and wants
  them in full precision. They are at the end of the file, and the extension never downloads them: it has
  a small 8-bit copy of the part it uses.

The embedding and the bridge between the two halves of the model have 8 bits. Our 8-bit groups of 32
are the same as GGUF's `Q8_0`.

## Look at it yourself

In this folder, with `FILE=cohere-transcribe-2.0-nano-Q4_1.gguf`:

```sh
xxd -l 64 "$FILE"                    # the header, and the start of the first setting
python3 show_gguf.py "$FILE" | less  # all settings and weights
python3 show_gguf.py "$FILE" enc.blocks.0.attn.linear_q.weight    # the 64 numbers above
xxd -s 14292512 -l 40 "$FILE"        # their 40 bytes
```

With Cohere's `model.safetensors` as a third argument, `show_gguf.py` puts the original numbers next
to them. This one needs numpy, torch and safetensors:

```sh
python3 show_gguf.py "$FILE" enc.blocks.0.attn.linear_q.weight model.safetensors
```

Two programs that are not ours:

```sh
pip install gguf && gguf-dump --no-tensors "$FILE"      # the official library
transcribe-cli -m "$FILE" -l ja recording.wav           # transcribe.cpp: 16 kHz, one channel
```
