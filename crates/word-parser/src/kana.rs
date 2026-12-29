// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

pub fn is_hiragana(c: u16) -> bool {
    (0x3041..=0x3096).contains(&c)
}

pub fn is_katakana(c: u16) -> bool {
    (0x30A1..=0x30FA).contains(&c) || c == LONG
}

pub fn is_kana(c: u16) -> bool {
    is_hiragana(c) || is_katakana(c)
}

pub fn is_kanji(c: u16) -> bool {
    (0x4E00..=0x9FFF).contains(&c) || (0x3400..=0x4DBF).contains(&c) || (0xF900..=0xFAFF).contains(&c) || c == 0x3005 || c == 0x3006
}

// ー
pub const LONG: u16 = 0x30FC;

// Katakana to hiragana; everything else, ー included, stays.
pub fn fold(c: u16) -> u16 {
    if (0x30A1..=0x30F6).contains(&c) { c - 0x60 } else { c }
}

pub fn fold_all(s: &[u16]) -> Vec<u16> {
    s.iter().map(|&c| fold(c)).collect()
}

pub fn text(s: &[u16]) -> String {
    String::from_utf16_lossy(s)
}

pub fn units(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

// The vowel a kana ends in, as あいうえお; None for ん, っ and what is not kana.
pub fn vowel(c: u16) -> Option<u16> {
    let c = char::from_u32(fold(c) as u32)?;
    let row = |s: &str, v: char| s.contains(c).then_some(v as u16);
    row("あかがさざただなはばぱまやらわぁゃゎ", 'あ')
        .or_else(|| row("いきぎしじちぢにひびぴみりゐぃ", 'い'))
        .or_else(|| row("うくぐすずつづぬふぶぷむゆるゔぅゅ", 'う'))
        .or_else(|| row("えけげせぜてでねへべぺめれゑぇ", 'え'))
        .or_else(|| row("おこごそぞとどのほぼぽもよろをぉょ", 'お'))
}
