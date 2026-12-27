#!/usr/bin/env bash
# Makes site/fonts/: the page's two fonts, cut down to the letters it uses. Run it again when a Japanese
# letter is added to the page. Needs curl and uv, which runs fontTools without installing it.
set -euo pipefail
cd "$(dirname "$0")/.."
from=https://raw.githubusercontent.com/google/fonts/d50d12f162efc7bde4ce60f64b03949c56c9f317/ofl
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat site/*.html site/*.js >"$tmp/letters.txt"
for font in zenkakugothicnew/ZenKakuGothicNew-{Regular,Medium,Bold} zenoldmincho/ZenOldMincho-{Bold,Black}; do
    name=${font#*/}
    curl -fsSL -o "$tmp/$name.ttf" "$from/$font.ttf"
    # Printable ASCII and Latin-1 are always in, for file names and small changes of the text.
    uvx --from 'fonttools[woff]==4.69.1' pyftsubset "$tmp/$name.ttf" --text-file="$tmp/letters.txt" --unicodes=U+20-7E,U+A0-FF \
        --flavor=woff2 --output-file="site/fonts/$name.woff2"
done
