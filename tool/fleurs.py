#!/usr/bin/env python3
"""Makes the test recordings from Google FLEURS (Japanese, test part), outside the repository.

    python3 tool/fleurs.py        needs ffmpeg; downloads 450 MB once

FLEURS: Conneau et al., 2022, https://huggingface.co/datasets/google/fleurs, CC BY 4.0. The
recordings join its sentences with half a second of silence between them. FLEURS does not say
who speaks, only "male" or "female": the two alternate, so every join is a change of speaker.
All different sentences read by women are used, with as many others read by men.
"""
import json
import os
import subprocess
import tarfile
import urllib.request
import wave

URL = 'https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp/'
DIR = os.path.expanduser('~/.cache/rubiyomi-live-subs/fleurs')
PER_RECORDING = 12  # sentences, about 3 minutes
GAP = bytes(2 * 8000)


def get(name, to):
    if not os.path.exists(to):
        print('downloading', name, flush=True)
        urllib.request.urlretrieve(URL + name, to + '.part')
        os.rename(to + '.part', to)


def main():
    os.makedirs(os.path.join(DIR, 'clips'), exist_ok=True)
    get('test.tsv', os.path.join(DIR, 'ja_test.tsv'))
    get('audio/test.tar.gz', os.path.join(DIR, 'ja_test.tar.gz'))
    if not os.path.isdir(os.path.join(DIR, 'src', 'test')):
        with tarfile.open(os.path.join(DIR, 'ja_test.tar.gz')) as t:
            t.extractall(os.path.join(DIR, 'src'), filter='data')

    # id, file, text as written, normalized text, characters, samples, gender
    rows = [line.rstrip('\n').split('\t') for line in open(os.path.join(DIR, 'ja_test.tsv'), encoding='utf-8')]
    used, chosen = set(), {}
    for gender in ('FEMALE', 'MALE'):
        chosen[gender] = []
        for r in rows:
            if r[6] == gender and r[0] not in used and len(chosen[gender]) < len(chosen.get('FEMALE') if gender == 'MALE' else rows):
                used.add(r[0])
                chosen[gender].append(r)
    order = [r for pair in zip(chosen['FEMALE'], chosen['MALE']) for r in pair]

    clips = []
    for i in range(0, len(order), PER_RECORDING):
        part, name = order[i:i + PER_RECORDING], f'fleurs{i // PER_RECORDING + 1:02d}'
        wav = os.path.join(DIR, 'clips', name + '.wav')
        pcm = []
        for r in part:
            src = os.path.join(DIR, 'src', 'test', r[1])
            pcm.append(subprocess.run(['ffmpeg', '-v', 'error', '-i', src, '-ar', '16000', '-ac', '1', '-f', 's16le', '-'],
                                      check=True, stdout=subprocess.PIPE).stdout)
        with wave.open(wav, 'wb') as w:
            w.setparams((1, 2, 16000, 0, 'NONE', ''))
            w.writeframes(GAP.join(pcm))
        # As a video site sends it, for look-ahead.
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', wav, '-c:a', 'libopus', '-b:a', '128k', wav[:-3] + 'ogg'], check=True)
        clips.append({'name': name, 'ref': ''.join(r[2] for r in part), 'sentences': len(part), 'sec': len(GAP.join(pcm)) / 32000})
    with open(os.path.join(DIR, 'clips.json'), 'w', encoding='utf-8') as f:
        json.dump(clips, f, ensure_ascii=False, indent=1)
    print(f"{len(clips)} recordings, {len(order)} sentences, {sum(c['sec'] for c in clips) / 60:.1f} minutes, in {DIR}")


if __name__ == '__main__':
    main()
