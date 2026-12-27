#!/usr/bin/env bash
# Puts together the extension: compiles what is compiled and copies the rest into extension/.
#
#   tool/build.sh            everything, then dist/rubiyomi-live-subs-VERSION.zip
#   tool/build.sh STEP ...   only these steps: engine words dict files zip
#
# engine  the speech engine's WebAssembly (podman, Emscripten)
# words   the word finder's WebAssembly (podman, Rust)
# dict    the newest JMdict and IPADIC, as the word finder reads them (podman, Rust)
# files   shaders, small models, notices
# zip     the package to load or upload
#
# Nothing is installed on this computer. The Rust steps keep a container named live-subs-build
# (remove it with: podman rm -f live-subs-build).
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
box=live-subs-build

rust() {
    if ! podman container exists "$box"; then
        podman run -d --name "$box" --security-opt label=disable -v "$root:/src" -w /src docker.io/library/rust:1-trixie sleep infinity >/dev/null
        podman exec "$box" sh -c 'apt-get update -qq && apt-get install -y -qq clang lld >/dev/null && rustup target add wasm32-unknown-unknown'
    fi
    podman start "$box" >/dev/null
    podman exec -e CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}" -e RUSTFLAGS="--remap-path-prefix=/usr/local/cargo/registry/src=crates --remap-path-prefix=/src=." "$box" bash -euo pipefail -c "$1"
}

engine() { engine/wasm/build.sh; }

words() {
    rust '
        cargo build --locked --release --target wasm32-unknown-unknown -p words-wasm
        v=$(grep -A1 "name = \"wasm-bindgen\"" Cargo.lock | sed -n "s/version = \"\(.*\)\"/\1/p")
        [ "$(wasm-bindgen --version 2>/dev/null | cut -d" " -f2)" = "$v" ] || cargo install -q wasm-bindgen-cli --version "$v" --locked
        wasm-bindgen --target web --no-typescript --out-dir extension/vendor/words target/wasm32-unknown-unknown/release/words_wasm.wasm
        cargo tree --locked -q -e normal,no-proc-macro --target wasm32-unknown-unknown -p words-wasm --prefix none --format "{p}|{l}" \
            | grep -v "(/src" | sed "s/ (.*)//; s/ v/-/" | sort -u | while IFS="|" read -r crate licence; do
                printf "\n==== %s (%s)\n\n" "$crate" "$licence"
                cd /usr/local/cargo/registry/src/*/"$crate"
                if [ -f LICENSE-MIT ]; then cat LICENSE-MIT; else cat LICEN[CS]E* COPYING* 2>/dev/null || true; fi
            done >extension/LICENCES-RUST.txt'
}

# JMdict's licence asks for regular updates: every build takes the newest weekly release of
# jmdict-simplified (JMDICT=3.6.2+20261221203755 picks one).
dict() {
    local api=https://api.github.com/repos/scriptin/jmdict-simplified/releases
    mkdir -p target/dict extension/dict
    if [ -n "${JMDICT:-}" ]; then api+=/tags/${JMDICT/+/%2B}; else api+=/latest; fi
    curl -fsSL ${GITHUB_TOKEN:+-H "Authorization: Bearer $GITHUB_TOKEN"} "$api" >target/dict/release.json
    read -r version url sha < <(python3 - <<'PY'
import json
r = json.load(open('target/dict/release.json'))
a = next(a for a in r['assets'] if a['name'].startswith('jmdict-eng-3') and a['name'].endswith('.json.tgz'))
print(r['tag_name'], a['browser_download_url'], a['digest'].removeprefix('sha256:'))
PY
    )
    curl -fsSL -o target/dict/jmdict.tgz "$url"
    echo "$sha  target/dict/jmdict.tgz" | sha256sum -c --quiet
    rm -rf target/dict/json && mkdir target/dict/json
    tar -xzf target/dict/jmdict.tgz -C target/dict/json
    rust '
        cd target/dict
        LINDERA_BUILD_DICTIONARY_CACHE_DIR=$PWD/lindera cargo build --locked --release -p build-dict
        rm -f jmdict.sqlite
        ../release/build-dict json/*.json jmdict.sqlite >date
        ipadic=$(dirname "$(find lindera -name dict.words | head -1)")
        tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -cf ipadic.tar -C "$ipadic" $(ls "$ipadic")
        for f in jmdict.sqlite ipadic.tar; do xz -9e -T2 -c $f >../../extension/dict/$f.xz; done'
    python3 - "$version" "$(cat target/dict/date)" <<'PY'
import json, sys
json.dump({'format': 1, 'ipadic': '2.7.0-20250920', 'jmdict': sys.argv[1], 'jmdict_date': sys.argv[2],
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

[ $# -gt 0 ] || set -- engine words dict files zip
for step in "$@"; do
    case $step in
        engine | words | dict | files | zip) echo "== $step"; "$step" ;;
        *) echo "no such step: $step" >&2; exit 1 ;;
    esac
done
