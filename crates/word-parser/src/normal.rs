// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// Brings a text into the spelling the dictionaries use, letter by letter, remembering where
// each letter came from: full and half width, and the drawn-out and cut-off sounds of speech
// (すごーい, ねぇ, やばっ). Which sound is only drawn out and which belongs to the word is not
// decided by a list: each doubtful letter is tried with and without, and the reading that the
// morpheme costs like best stays.

use crate::kana::{LONG, is_hiragana, is_kana, is_katakana, vowel};
use crate::morph::Lattice;
use crate::pack::Pack;

pub struct Normal {
    pub text: Vec<u16>,
    // Where each letter begins in the original, in UTF-16 units, and at last its length.
    pub from: Vec<u32>,
    // Places right after a letter that was cut off at the end of a word (やばっ).
    pub cut: Vec<usize>,
}

// Half-width katakana from U+FF66, in order.
const HALF: &str = "ヲァィゥェォャュョッーアイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン";

fn widths(s: &[u16]) -> Normal {
    let half: Vec<u16> = HALF.encode_utf16().collect();
    let mut n = Normal { text: Vec::with_capacity(s.len()), from: Vec::with_capacity(s.len() + 1), cut: Vec::new() };
    for (i, &c) in s.iter().enumerate() {
        let c = match c {
            0xFF01..=0xFF5E => c - 0xFEE0,
            0x3000 => 0x20,
            0xFF66..=0xFF9D => half[c as usize - 0xFF66],
            // ﾞ and ﾟ change the letter before them.
            0xFF9E | 0xFF9F => {
                if let Some(l) = n.text.last_mut().filter(|l| (0x30AB..=0x30DB).contains(*l)) {
                    *l += c - 0xFF9D;
                }
                continue;
            }
            _ => c,
        };
        n.text.push(if (0x41..=0x5A).contains(&c) { c + 0x20 } else { c });
        n.from.push(i as u32);
    }
    n.from.push(s.len() as u32);
    n
}

const WAVE: [u16; 2] = [0x301C, 0x7E];
const SMALL: &str = "ぁぃぅぇぉ";
const SMALL_TSU: u16 = 'っ' as u16;
// What leaving out or changing a letter costs, in the units of the morphemes.
const CHANGE: i32 = 1500;
const TRIES: usize = 8;

fn remove(n: &mut Normal, i: usize) {
    n.text.remove(i);
    // What is left out belongs to the letter before it, or at the beginning to the next.
    n.from.remove(if i == 0 { 1 } else { i });
}

pub fn normal(pack: &Pack, s: &[u16]) -> (Normal, Lattice) {
    let mut n = widths(s);
    // More than two of the same sound in a row say no more than two.
    let mut i = 2;
    while i < n.text.len() {
        let c = n.text[i];
        let same = |k: usize| n.text[k] == c;
        if (is_kana(c) || WAVE.contains(&c)) && same(i - 1) && same(i - 2) { remove(&mut n, i) } else { i += 1 }
    }
    let mut lattice = Lattice::new(pack, &n.text);
    let mut tries = 0;
    let mut i = 0;
    while i < n.text.len() && tries < TRIES {
        let c = n.text[i];
        let before = if i > 0 { n.text[i - 1] } else { 0 };
        let after = n.text.get(i + 1).copied().unwrap_or(0);
        let drawn = i > 0 && (((c == LONG || WAVE.contains(&c)) && !is_katakana(before)) || (WAVE.contains(&c) && is_kana(before)));
        let small = i > 0
            && char::from_u32(c as u32).is_some_and(|x| SMALL.contains(x))
            && vowel(before) == vowel(c);
        let clipped = i > 0 && c == SMALL_TSU && !is_kana(after);
        let doubled = i > 1 && is_hiragana(c) && c == before && vowel(c) == Some(c);
        if !(drawn || small || clipped || doubled) {
            i += 1;
            continue;
        }
        tries += 1;
        let mut options: Vec<Option<u16>> = vec![None];
        if (drawn || small)
            && let Some(v) = vowel(before)
        {
            options.push(Some(v));
            match char::from_u32(v as u32) {
                Some('え') => options.push(Some('い' as u16)),
                Some('お') => options.push(Some('う' as u16)),
                _ => {}
            }
        }
        let mut best: Option<(i32, Option<u16>, Lattice)> = None;
        for o in options {
            let mut t = n.text.clone();
            match o {
                None => {
                    t.remove(i);
                }
                Some(v) => t[i] = v,
            }
            let l = Lattice::new(pack, &t);
            if best.as_ref().is_none_or(|b| l.best < b.0) {
                best = Some((l.best, o, l));
            }
        }
        if let Some((cost, o, l)) = best
            && cost + CHANGE < lattice.best
        {
            lattice = l;
            match o {
                Some(v) => {
                    n.text[i] = v;
                    i += 1;
                }
                None => {
                    remove(&mut n, i);
                    if clipped {
                        n.cut.push(i);
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    (n, lattice)
}
