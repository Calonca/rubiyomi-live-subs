// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// Numbers with their counters: 三人, 20分, 1億5千万円.

use crate::kana::{fold_all, text, units};
use crate::pack::Pack;
use crate::pos;

#[derive(Clone, Debug)]
pub struct Counted {
    pub end: usize,
    pub reading: String,
    // The entry for the whole (三人), or else for the counter.
    pub entry: Option<u32>,
}

const DIGITS: &str = "〇一二三四五六七八九";
const UNITS: [(char, u64); 6] = [('十', 10), ('百', 100), ('千', 1000), ('万', 10_000), ('億', 100_000_000), ('兆', 1_000_000_000_000)];

fn digit(c: u16) -> Option<u64> {
    if (0x30..=0x39).contains(&c) {
        return Some(c as u64 - 0x30);
    }
    DIGITS.chars().position(|d| d as u16 == c).map(|p| p as u64)
}

fn unit(c: u16) -> Option<u64> {
    UNITS.iter().find(|u| u.0 as u16 == c).map(|u| u.1)
}

// The number at i: its end and value.
fn value(s: &[u16], i: usize) -> Option<(usize, u64)> {
    let (mut total, mut part, mut now, mut any) = (0u64, 0u64, None::<u64>, false);
    let mut j = i;
    while j < s.len() {
        if let Some(d) = digit(s[j]) {
            now = Some(now.unwrap_or(0).checked_mul(10)?.checked_add(d)?);
        } else if s[j] == ',' as u16 && now.is_some() && j + 3 < s.len() && s[j + 1..j + 4].iter().all(|&c| digit(c).is_some()) {
        } else if let Some(u) = unit(s[j]) {
            // 十 alone is ten, 万 alone is no number.
            if !any && u >= 10_000 {
                return None;
            }
            if u < 10_000 {
                part = part.checked_add(now.take().unwrap_or(1).checked_mul(u)?)?;
            } else {
                part = part.checked_add(now.take().unwrap_or(0))?;
                total = total.checked_add(part.checked_mul(u)?)?;
                part = 0;
            }
        } else {
            break;
        }
        any = true;
        j += 1;
    }
    (j > i).then_some((j, total.checked_add(part)?.checked_add(now.unwrap_or(0))?))
}

const ONES: [&str; 10] = ["", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"];

fn below_10000(n: u64, out: &mut String) {
    let (t, h, d, o) = (n / 1000, n / 100 % 10, n / 10 % 10, n % 10);
    match t {
        0 => {}
        1 => out.push_str("せん"),
        3 => out.push_str("さんぜん"),
        8 => out.push_str("はっせん"),
        t => {
            out.push_str(ONES[t as usize]);
            out.push_str("せん");
        }
    }
    match h {
        0 => {}
        1 => out.push_str("ひゃく"),
        3 => out.push_str("さんびゃく"),
        6 => out.push_str("ろっぴゃく"),
        8 => out.push_str("はっぴゃく"),
        h => {
            out.push_str(ONES[h as usize]);
            out.push_str("ひゃく");
        }
    }
    if d > 0 {
        if d > 1 {
            out.push_str(ONES[d as usize]);
        }
        out.push_str("じゅう");
    }
    out.push_str(ONES[o as usize]);
}

fn read(n: u64) -> String {
    if n == 0 {
        return "ゼロ".into();
    }
    let mut out = String::new();
    for (u, name) in [(1_000_000_000_000, "ちょう"), (100_000_000, "おく"), (10_000, "まん")] {
        let part = n / u % 10_000;
        if part > 0 {
            below_10000(part, &mut out);
            if u == 1_000_000_000_000 {
                soften(&mut out, 'ち');
            }
            out.push_str(name);
        }
    }
    below_10000(n % 10_000, &mut out);
    out
}

// いち, はち, じゅう and sometimes ろく and ひゃく end in っ before some sounds.
fn soften(n: &mut String, next: char) -> bool {
    let k = "かきくけこ".contains(next);
    let h = "はひふへほ".contains(next);
    let st = "さしすせそたちつてと".contains(next);
    for (end, short, when) in [
        ("いち", "いっ", k || h || st),
        ("はち", "はっ", k || h || st),
        ("じゅう", "じゅっ", k || h || st),
        ("ろく", "ろっ", k || h),
        ("ひゃく", "ひゃっ", k || h),
        ("びゃく", "びゃっ", k || h),
        ("ぴゃく", "ぴゃっ", k || h),
    ] {
        if when && n.ends_with(end) {
            n.truncate(n.len() - end.len());
            n.push_str(short);
            return true;
        }
    }
    false
}

fn voiced(c: char, by: u32) -> char {
    char::from_u32(c as u32 + by).unwrap_or(c)
}

fn with_counter(n: u64, counter: &str, kana: &str) -> String {
    let mut num = read(n);
    let last = n % 10;
    // Counters with a sound of their own for 4, 7 and 9.
    let swap = |num: &mut String, from: &str, to: &str| {
        if num.ends_with(from) {
            num.truncate(num.len() - from.len());
            num.push_str(to);
        }
    };
    match counter {
        "人" | "年" | "円" | "時" | "時間" | "年間" | "人前" | "年生" if last == 4 => swap(&mut num, "よん", "よ"),
        "月" if last == 4 => swap(&mut num, "よん", "し"),
        "月" if last == 7 => swap(&mut num, "なな", "しち"),
        "月" | "時" | "時間" if last == 9 => swap(&mut num, "きゅう", "く"),
        "時" | "時間" if last == 7 => swap(&mut num, "なな", "しち"),
        _ => {}
    }
    let Some(first) = kana.chars().next() else { return num };
    let rest = &kana[first.len_utf8()..];
    let soft = soften(&mut num, first);
    let first = if "はひふへほ".contains(first) {
        // いっぽん, さんぼん; but さんぷん.
        if soft {
            voiced(first, 2)
        } else if num.ends_with("さん") || num.ends_with("せん") || num.ends_with("まん") {
            voiced(first, if counter.starts_with('分') || counter.starts_with('泊') { 2 } else { 1 })
        } else if num.ends_with("よん") && counter.starts_with('分') {
            voiced(first, 2)
        } else {
            first
        }
    } else if num.ends_with("さん") && matches!(counter, "階" | "軒" | "足") {
        voiced(first, 1)
    } else {
        first
    };
    format!("{num}{first}{rest}")
}

fn kanji_number(n: u64) -> Option<String> {
    let d: Vec<char> = DIGITS.chars().collect();
    match n {
        1..=9 => Some(d[n as usize].to_string()),
        10 => Some("十".into()),
        11..=99 => {
            let mut s = String::new();
            if n / 10 > 1 {
                s.push(d[(n / 10) as usize]);
            }
            s.push('十');
            if n % 10 > 0 {
                s.push(d[(n % 10) as usize]);
            }
            Some(s)
        }
        _ => None,
    }
}

const LONGEST_COUNTER: usize = 4;

// The number that begins at i, with its counter if one follows.
pub fn at(pack: &Pack, s: &[u16], i: usize) -> Option<Counted> {
    if i > 0 && (digit(s[i - 1]).is_some() || (unit(s[i - 1]).is_some() && value(s, i - 1).is_some())) {
        return None;
    }
    let (end, n) = value(s, i)?;
    // A decimal: only the digits, without a reading.
    if s.get(end) == Some(&('.' as u16)) && s.get(end + 1).is_some_and(|&c| digit(c).is_some()) {
        let e = end + 1 + s[end + 1..].iter().take_while(|&&c| digit(c).is_some()).count();
        return Some(Counted { end: e, reading: String::new(), entry: None });
    }
    let arabic = s[i] < 0x100;
    for len in (1..=LONGEST_COUNTER.min(s.len() - end)).rev() {
        let c = &s[end..end + len];
        let Some(key) = pack.find(c) else { continue };
        let Some(r) = pack.refs(key).filter(|r| pack.pos(r.entry) & pos::CTR != 0).max_by_key(|r| pack.prior(r.entry)) else { continue };
        let counter = text(c);
        let kana = pack.kana(r.entry).next().map(|k| text(&fold_all(&k.0))).unwrap_or_default();
        // 三人, 二十歳: the whole may be a word with a reading of its own.
        let whole = kanji_number(n).and_then(|k| pack.find(&units(&(k + &counter)))).and_then(|k| pack.refs(k).max_by_key(|r| pack.prior(r.entry)));
        if let Some(w) = whole {
            let reading = pack.kana(w.entry).next().map(|k| text(&fold_all(&k.0))).unwrap_or_default();
            return Some(Counted { end: end + len, reading, entry: Some(w.entry) });
        }
        // 一時, 一番: written in kanji, a number and a thing may be a word the dictionary
        // knows better.
        return Some(Counted { end: end + len, reading: with_counter(n, &counter, &kana), entry: Some(r.entry) });
    }
    if !arabic && end - i == 1 {
        return None;
    }
    Some(Counted { end, reading: read(n), entry: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_numbers_with_counters() {
        for (n, c, k, r) in [
            (1, "本", "ほん", "いっぽん"),
            (3, "本", "ほん", "さんぼん"),
            (10, "分", "ふん", "じゅっぷん"),
            (5, "分", "ふん", "ごふん"),
            (4, "時", "じ", "よじ"),
            (14, "人", "にん", "じゅうよにん"),
            (9, "月", "がつ", "くがつ"),
            (3600, "円", "えん", "さんぜんろっぴゃくえん"),
        ] {
            assert_eq!(with_counter(n, c, k), r);
        }
        assert_eq!(value(&units("1億5千万"), 0), Some((5, 150_000_000)));
        assert_eq!(value(&units("1,200円"), 0), Some((5, 1200)));
    }
}
