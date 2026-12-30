#!/usr/bin/env bash
# Downloads what the word finder's dictionary is made from, each from its own makers:
#
#   tool/word_parser_data.sh FOLDER         JMdict, the Tanaka corpus, SudachiDict small
#   tool/word_parser_data.sh FOLDER tests   and the datasets it is measured on (not distributed)
#
# JMdict and the corpus change every day and are always the newest; the others are fixed. Files
# already there are kept. FOLDER/kept holds the last good downloads: a fixed file is taken from there,
# and the newest JMdict or corpus only when its server does not answer. docs/word-parser.md names the licences.
set -euo pipefail
sudachi=20261015
mkdir -p "$1/kept"
cd "$1"

good() { # file, SHA-256; without one, the checksum inside the .gz
    [ -f "$1" ] || return 1
    if [ -n "${2:-}" ]; then echo "$2  $1" | sha256sum -c --status; else gzip -tq "$1"; fi
}
get() { # name, address, SHA-256 of a fixed file
    [ -f "$1" ] && return
    if [ -n "${3:-}" ] && good "kept/$1" "$3"; then
        cp -p "kept/$1" "$1"
        return
    fi
    if curl -fsSL --connect-timeout 30 --speed-limit 1000 --speed-time 30 --retry 5 --retry-all-errors -C - -o "$1.part" "$2" && good "$1.part" "${3:-}"; then
        mv "$1.part" "$1"
        cp -p "$1" "kept/$1"
        return
    fi
    rm -f "$1.part"
    if [ -z "${3:-}" ] && good "kept/$1"; then
        echo "$1: no good download from $2, so the last one is used, of $(date -r "kept/$1" +%F)" >&2
        cp -p "kept/$1" "$1"
        return
    fi
    echo "$1: no good download from $2" >&2
    return 1
}
repo() { # folder, repository, commit
    [ -d "$1" ] && return
    git init -q "$1.part"
    git -C "$1.part" fetch -q --depth 1 "https://github.com/$2" "$3"
    git -C "$1.part" -c advice.detachedHead=false checkout -q FETCH_HEAD
    mv "$1.part" "$1"
}
s3=https://sudachi.s3.amazonaws.com
get small_lex.zip $s3/sudachidict-raw/$sudachi/small_lex.zip e14eb78decd7b059218735738a626c618388da3f1faedb62e5509a1ca1657041 &
get sudachi-small.zip $s3/sudachidict/sudachi-dictionary-$sudachi-small.zip 3206f779eb18f36907211dd106db931a91f23b65d73310360b5de5cbf051c3c5 &
get JMdict_e.gz https://www.edrdg.org/pub/Nihongo/JMdict_e.gz &
get examples.utf.gz https://www.edrdg.org/pub/Nihongo/examples.utf.gz &
failed=
for _ in 1 2 3 4; do wait -n || failed=1; done
[ -z "$failed" ]
[ -f JMdict_e ] || gunzip -k JMdict_e.gz
[ -f examples.utf ] || gunzip -k examples.utf.gz
python3 - <<'PY'
import os, shutil, zipfile
for archive, name in (('small_lex.zip', 'small_lex.csv'), ('sudachi-small.zip', 'system_small.dic')):
    if not os.path.exists(name):
        with zipfile.ZipFile(archive) as z, z.open(next(n for n in z.namelist() if n.endswith(name))) as a, open(name + '.part', 'wb') as b:
            shutil.copyfileobj(a, b)
        os.rename(name + '.part', name)
PY
echo $sudachi >sudachi_version

if [ "${2:-}" = tests ]; then
    repo ud-GSD UniversalDependencies/UD_Japanese-GSD c662dc96ed5ee5ac0fc8b5e44261557e431f50e6
    repo ud-PUD UniversalDependencies/UD_Japanese-PUD cf69c5c100e8dfd2439f6e97924188db83ae39d7
    repo ichiran tshatrov/ichiran 1106cb6768b8d743ff093e7261e7ce31ce9f0c6d
    repo jiten Sirush/Jiten 3183c9fd88f8f17f79c3e4246fb0e2d103b045f7
fi
