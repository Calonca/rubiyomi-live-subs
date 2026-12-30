#!/usr/bin/env bash
# Puts together the extension: compiles what is compiled and copies the rest into extension/.
#
#   tool/build.sh            everything, then dist/rubiyomi-live-subs-VERSION.zip
#   tool/build.sh STEP ...   only these steps: engine words dict files zip store
#
# engine  the speech engine's WebAssembly (podman, Emscripten)
# words   the word finder's WebAssembly (podman, Rust)
# dict    the newest JMdict, and SudachiDict, as the word finder reads them (podman, Rust)
# files   shaders, small models, notices
# zip     the package to load, for a release
# store   the same package for the Chrome Web Store, made from the zip in dist/ (not part of "everything")
#
# Nothing is installed on this computer. The Rust steps keep a container named live-subs-build
# (remove it with: podman rm -f live-subs-build). It belongs to the folder it was made in: for
# another checkout set BUILD_BOX to another name.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
box=${BUILD_BOX:-live-subs-build}

rust() {
    if ! podman container exists "$box"; then
        podman run -d --name "$box" --security-opt label=disable -v "$root:/src" -w /src docker.io/library/rust:1-trixie sleep infinity >/dev/null
        podman exec "$box" sh -c 'apt-get update -qq && apt-get install -y -qq clang lld >/dev/null && rustup target add wasm32-unknown-unknown'
    fi
    podman start "$box" >/dev/null
    podman exec -e CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}" -e RUSTFLAGS="--remap-path-prefix=/usr/local/cargo/registry/src=crates --remap-path-prefix=/usr/local/cargo/git/checkouts=crates --remap-path-prefix=/src=." "$box" bash -euo pipefail -c "$1"
}

engine() { engine/wasm/build.sh; }

words() {
    rust '
        cargo build --locked --release --target wasm32-unknown-unknown -p words-wasm
        v=$(grep -A1 "name = \"wasm-bindgen\"" Cargo.lock | sed -n "s/version = \"\(.*\)\"/\1/p")
        [ "$(wasm-bindgen --version 2>/dev/null | cut -d" " -f2)" = "$v" ] || cargo install -q wasm-bindgen-cli --version "$v" --locked
        wasm-bindgen --target web --no-typescript --out-dir extension/vendor/words target/wasm32-unknown-unknown/release/words_wasm.wasm
        cargo tree --locked -q -e normal,no-proc-macro --target wasm32-unknown-unknown -p words-wasm --prefix none --format "{p}|{l}" \
            | grep -vE "\(/src|/rubiyomi-core" | sed "s/ (.*)//; s/ v/-/" | sort -u | while IFS="|" read -r crate licence; do
                printf "\n==== %s (%s)\n\n" "$crate" "$licence"
                cd /usr/local/cargo/registry/src/*/"$crate"
                if [ -f LICENSE-MIT ]; then cat LICENSE-MIT; else cat LICEN[CS]E* COPYING* 2>/dev/null || true; fi
            done >extension/LICENCES-RUST.txt'
}

# JMdict's licence asks for regular updates: build-words takes the newest one, at most a day old, or the last
# one in target/dict/data when its server does not answer. It comes from the commit of rubiyomi-core that
# Cargo.lock names for the parser, as it writes what the parser reads.
dict() {
    mkdir -p target/dict extension/dict
    rm -f extension/dict/*
    rust '
        core=https://github.com/Calonca/rubiyomi-core
        commit=$(sed -n "s|^source = \"git+$core?.*#\(.*\)\"|\1|p" Cargo.lock)
        cargo install -q --locked --git $core --rev "$commit" --root target/tools word-parser-tools --bin build-words
        target/tools/bin/build-words target/dict >target/dict/version
        xz -9e -T2 -c target/dict/words.pack >extension/dict/words.pack.xz'
    python3 - <<'PY'
import json
date, sudachi, words = open('target/dict/version').read().strip().split('+')
json.dump({'jmdict_date': date, 'sudachi': sudachi.removeprefix('sudachi'), 'words': words,
           'jmdict_licence': 'CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/'},
          open('extension/dict/version.json', 'w'), indent=2)
PY
}

files() {
    mkdir -p extension/vendor/{wasm,wgsl} extension/models
    cp engine/wasm/asr_wasm.{js,wasm} extension/vendor/wasm/
    cp engine/webgpu/* extension/vendor/wgsl/
    cp engine/weights/*.bin extension/models/
    cp THIRD_PARTY_NOTICES.txt LICENSE extension/
    cp licences/Apache-2.0.txt extension/LICENSE-APACHE-2.0.txt
}

zip() {
    python3 - <<'PY'
import json, os, zipfile
v = json.load(open('extension/manifest.json'))['version']
os.makedirs('dist', exist_ok=True)
out = f'dist/rubiyomi-live-subs-{v}.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for d, dirs, names in os.walk('extension'):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(d, n)
            z.write(p, os.path.join('rubiyomi-live-subs', os.path.relpath(p, 'extension')))
print(out, f'{os.path.getsize(out) / 1e6:.1f} MB')
PY
}

# The store wants the manifest at the top of the zip, and refuses the "key" that gives the unpacked
# extension its fixed ID.
store() {
    python3 - <<'PY'
import json, zipfile
v = json.load(open('extension/manifest.json'))['version']
name = f'dist/rubiyomi-live-subs-{v}'
with zipfile.ZipFile(name + '.zip') as a, zipfile.ZipFile(name + '-store.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for n in a.namelist():
        data = a.read(n)
        n = n.removeprefix('rubiyomi-live-subs/')
        if n == 'manifest.json':
            manifest = json.loads(data)
            assert manifest['version'] == v
            del manifest['key']
            data = json.dumps(manifest, indent=2, ensure_ascii=False)
        z.writestr(n, data)
print(name + '-store.zip')
PY
}

[ $# -gt 0 ] || set -- engine words dict files zip
for step in "$@"; do
    case $step in
        engine | words | dict | files | zip | store) echo "== $step"; "$step" ;;
        *) echo "no such step: $step" >&2; exit 1 ;;
    esac
done
