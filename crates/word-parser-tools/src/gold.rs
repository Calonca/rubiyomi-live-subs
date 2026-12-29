// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! Texts with known answers, and the marks two finders get on them. docs/word-parser.md says
//! how the units of each dataset are read as a learner's words.

use std::collections::HashMap;
use std::path::Path;

use word_parser::kana::vowel;

// A word as a finder gives it, with its place in chars.
#[derive(Clone, Debug)]
pub struct Found {
    pub start: usize,
    pub end: usize,
    pub lemma: String,
    pub reading: String,
    pub seq: Option<u32>,
    pub inflection: Vec<String>,
    pub meaning: String,
    pub kind: &'static str,
}

// Whether words meet at a place between two letters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    Must,
    May,
    Never,
    // Beside punctuation, where nobody errs.
    Free,
}

// Something known about the word that begins at `start`.
#[derive(Clone, Debug, Default)]
pub struct Fact {
    pub start: usize,
    // A word that ends elsewhere says nothing about it; empty for any end.
    pub ends: Vec<usize>,
    pub lemmas: Vec<String>,
    // How the letters from `start` to each end are read, as pronounced.
    pub readings: Vec<(usize, String)>,
    pub seqs: Vec<u32>,
    // More than one entry has this spelling.
    pub ambiguous: bool,
}

pub struct Gold {
    pub text: String,
    pub cuts: Vec<Cut>, // chars + 1 places
    pub facts: Vec<Fact>,
}

fn is_mark(c: char) -> bool {
    !(c.is_alphanumeric() || c == '々' || c == 'ー' || c == '〆')
}

fn free_marks(text: &str, cuts: &mut [Cut]) {
    let c: Vec<char> = text.chars().collect();
    for i in 0..=c.len() {
        if i == 0 || i == c.len() || is_mark(c[i - 1]) || is_mark(c[i]) {
            cuts[i] = Cut::Free;
        }
    }
}

// Kana by sound: おう and おお are both おー, ぢ is じ.
pub fn sound(s: &str) -> String {
    let mut out: Vec<u16> = Vec::new();
    let mut last = None;
    for c in s.encode_utf16() {
        let c = word_parser::kana::fold(c);
        let c = match char::from_u32(c as u32) {
            Some('ぢ') => 'じ' as u16,
            Some('づ') => 'ず' as u16,
            Some('を') => 'お' as u16,
            _ => c,
        };
        let v = vowel(c);
        let is = |x: char| c == x as u16;
        let long = is('ー') || (last.is_some() && ((is('う') && last == Some('お' as u16)) || (is('い') && last == Some('え' as u16)) || (Some(c) == last)));
        if long && last.is_some() {
            out.push('ー' as u16);
        } else {
            out.push(c);
            last = v;
        }
    }
    String::from_utf16_lossy(&out)
}

struct Suw {
    start: usize,
    end: usize,
    xpos: Vec<String>,
    lemma: String,
    base: String,
    pron: String,
    long_begins: bool,
    long_lemma: String,
}

// UD Japanese with short units, whose last column also marks the long units.
pub fn ud(path: &Path) -> std::io::Result<Vec<Gold>> {
    let all = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for block in all.split("\n\n").filter(|b| !b.trim().is_empty()) {
        let Some(text) = block.lines().find_map(|l| l.strip_prefix("# text = ")) else { continue };
        let mut at = 0;
        let mut ws = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for l in block.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = l.split('\t').collect();
            if f.len() != 10 || !f[0].bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            while chars.get(at).is_some_and(|c| c.is_whitespace()) {
                at += 1;
            }
            let n = f[1].chars().count();
            let misc: HashMap<&str, &str> = f[9].split('|').filter_map(|x| x.split_once('=')).collect();
            let info: Vec<&str> = misc.get("UnidicInfo").map(|i| i.split(',').collect()).unwrap_or_default();
            let info = |i: usize| info.get(i).copied().unwrap_or_default().to_owned();
            ws.push(Suw {
                start: at,
                end: at + n,
                xpos: f[4].split('-').map(str::to_owned).collect(),
                lemma: f[2].to_owned(),
                base: info(3),
                pron: info(4),
                long_begins: misc.get("LUWBILabel") != Some(&"I"),
                long_lemma: info(9),
            });
            at += n;
        }
        if at != chars.len() {
            continue;
        }
        out.push(from_suw(text, &ws));
    }
    Ok(out)
}

fn from_suw(text: &str, ws: &[Suw]) -> Gold {
    let n = text.chars().count();
    let mut cuts = vec![Cut::Never; n + 1];
    let mut facts = Vec::new();
    let is = |w: &Suw, p: &str| w.xpos[0] == p;
    let sub = |w: &Suw, p: &str| w.xpos.get(1).is_some_and(|x| x == p);
    // Whether the word so far is a verb or adjective that endings can join.
    let mut bends = false;
    for (i, w) in ws.iter().enumerate() {
        let copula = is(w, "助動詞") && matches!(w.lemma.as_str(), "だ" | "です" | "じゃ" | "や");
        let cut = if i == 0 {
            Cut::Free
        } else {
            let p = &ws[i - 1];
            let after_copula = is(p, "助動詞") && matches!(p.lemma.as_str(), "だ" | "です" | "じゃ" | "や");
            let after_te = is(p, "助詞") && sub(p, "接続助詞") && matches!(p.lemma.as_str(), "て" | "で");
            let long = if w.long_begins { Cut::Must } else { Cut::May };
            if is(w, "助動詞") && !copula {
                match w.lemma.as_str() {
                    // だった, でした.
                    "た" if after_copula => Cut::Never,
                    // Endings that are also words of the dictionary.
                    "らしい" | "べし" | "まい" | "無い" | "ない" if !bends || w.lemma == "らしい" || w.lemma == "べし" => Cut::May,
                    _ if bends => Cut::Never,
                    _ => Cut::May,
                }
            } else if copula {
                // んだ, のです, 高いです; だ after a noun is a word.
                if is(p, "助詞") && sub(p, "準体助詞") || bends || !w.long_begins { Cut::May } else { Cut::Must }
            } else if is(w, "助詞") && sub(w, "接続助詞") && bends && matches!(w.lemma.as_str(), "て" | "で" | "ば") {
                Cut::Never
            } else if is(w, "助詞") && sub(w, "接続助詞") && bends && matches!(w.lemma.as_str(), "ながら" | "つつ") {
                Cut::May
            } else if is(w, "助詞") && bends && matches!(w.lemma.as_str(), "たり") {
                Cut::May
            } else if (is(w, "動詞") || is(w, "形容詞")) && sub(w, "非自立可能") && (after_te || (is(p, "名詞") && w.lemma == "為る")) {
                // ている, てしまう and 勉強する may be joined or not.
                Cut::May
            } else if is(w, "助詞") && is(p, "助詞") && sub(w, "終助詞") {
                Cut::May // よね, かな
            } else if is(w, "助詞") && after_copula || after_copula && bends {
                Cut::May // では, なら
            } else if is(w, "接尾辞") || is(p, "接頭辞") {
                Cut::May
            } else if is(w, "形状詞") && sub(w, "助動詞語幹") {
                Cut::May // そう, よう, みたい
            } else {
                long
            }
        };
        cuts[w.start] = cut;
        cuts[w.end] = Cut::Free;
        bends = match w.xpos[0].as_str() {
            "動詞" | "形容詞" => true,
            "助動詞" => bends || copula,
            "接尾辞" => sub(w, "動詞的") || sub(w, "形容詞的"),
            "助詞" => bends && cut != Cut::Must && sub(w, "接続助詞"),
            _ => false,
        };
    }
    for (i, w) in ws.iter().enumerate() {
        if !matches!(w.xpos[0].as_str(), "名詞" | "動詞" | "形容詞" | "形状詞" | "副詞" | "代名詞" | "連体詞" | "接続詞") || sub(w, "数詞") {
            continue;
        }
        if i > 0 && cuts[w.start] == Cut::Never {
            continue;
        }
        let verb = is(w, "動詞") || is(w, "形容詞");
        let mut f = Fact { start: w.start, ..Fact::default() };
        // The ends this word may have: its own, or, with all its endings, later ones.
        let mut pron = String::new();
        let mut known = true;
        for (k, x) in ws[i..].iter().enumerate() {
            if k > 0 && cuts[x.start] == Cut::Must || k > 0 && !verb && (is(x, "助詞") || is(x, "助動詞")) {
                break;
            }
            if text.chars().skip(x.start).take(x.end - x.start).any(is_mark) {
                break;
            }
            known &= !x.pron.is_empty();
            pron.push_str(&x.pron);
            if known {
                f.readings.push((x.end, sound(&pron)));
            }
            f.ends.push(x.end);
        }
        f.lemmas = vec![w.base.clone(), format!("{}する", w.base)];
        if w.long_begins && !w.long_lemma.is_empty() {
            f.lemmas.push(w.long_lemma.clone());
        }
        // Only the readings of words with kanji say anything.
        if !text.chars().skip(w.start).take(w.end - w.start).any(|c| ('\u{3400}'..='\u{9fff}').contains(&c)) {
            f.readings.clear();
        }
        // The dictionary form of a word joined from several nouns is another one.
        if !verb {
            f.ends.truncate(1);
            let end = f.ends.first().copied();
            f.readings.retain(|r| Some(r.0) == end || r.0 <= n);
        }
        if !w.base.is_empty() && !f.ends.is_empty() {
            facts.push(f);
        }
    }
    free_marks(text, &mut cuts);
    Gold { text: text.to_owned(), cuts, facts }
}

// A text and its words in order, as the tests of other parsers give them. What they leave out
// (marks, words unknown to them) has free ends.
pub fn listed(text: &str, words: &[String]) -> Option<Gold> {
    let c: Vec<char> = text.chars().collect();
    let mut cuts = vec![Cut::Free; c.len() + 1];
    let mut at = 0;
    let mut last = usize::MAX;
    for w in words {
        let w: Vec<char> = w.chars().collect();
        if w.is_empty() {
            return None;
        }
        let i = (at..=c.len().checked_sub(w.len())?).find(|&i| c[i..i + w.len()] == w[..])?;
        cuts[i] = if last == i || i > 0 { Cut::Must } else { Cut::Free };
        for x in &mut cuts[i + 1..i + w.len()] {
            *x = Cut::Never;
        }
        at = i + w.len();
        cuts[at] = Cut::Must;
        last = at;
    }
    free_marks(text, &mut cuts);
    Some(Gold { text: text.to_owned(), cuts, facts: Vec::new() })
}

fn strings(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut now: Option<String> = None;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match (&mut now, c) {
            (None, '"') => now = Some(String::new()),
            (None, _) => {}
            (Some(_), '"') => out.extend(now.take()),
            (Some(n), '\\') => n.extend(chars.next()),
            (Some(n), c) => n.push(c),
        }
    }
    out
}

// Ichiran's segmentation tests: (assert-segment "text" "word" "word" ...).
pub fn ichiran(path: &Path) -> std::io::Result<Vec<Gold>> {
    let all = std::fs::read_to_string(path)?;
    let all: String = all.lines().filter(|l| !l.trim_start().starts_with(';')).collect::<Vec<_>>().join("\n");
    Ok(all
        .split("(assert-segment ")
        .skip(1)
        .filter_map(|b| {
            let end = b.find(')')?;
            if b[..end].contains(":gap") {
                return None;
            }
            let s = strings(&b[..end]);
            listed(s.first()?, &s[1..])
        })
        .collect())
}

fn half(text: &str, second: bool) -> bool {
    (crate::hash(text) % 2 == 1) == second
}

// Jiten's segmentation tests without those of Ichiran; the second half is the test.
pub fn jiten_cuts(path: &Path, ichiran: &[Gold], second: bool) -> std::io::Result<Vec<Gold>> {
    let all = std::fs::read_to_string(path)?;
    Ok(all
        .lines()
        .filter_map(|l| l.trim().strip_prefix("yield return ["))
        .filter_map(|l| {
            let s = strings(l);
            let text = s.first()?;
            (half(text, second) && !ichiran.iter().any(|g| &g.text == text)).then(|| listed(text, &s[1..]))?
        })
        .collect())
}

// Jiten's tests of the chosen entry: text, word, JMdict number.
pub fn jiten_entries(path: &Path, second: bool) -> std::io::Result<Vec<Gold>> {
    let all = std::fs::read_to_string(path)?;
    Ok(all
        .lines()
        .filter_map(|l| l.trim().strip_prefix("yield return ["))
        .filter_map(|l| {
            let s = strings(l);
            let [text, word] = s.as_slice() else { return None };
            if !half(text, second) {
                return None;
            }
            let seq: u32 = l.rsplit("\", ").next()?.split(',').next()?.trim().parse().ok()?;
            let start = text[..text.find(word.as_str())?].chars().count();
            let n = text.chars().count();
            Some(Gold { text: text.clone(), cuts: vec![Cut::Free; n + 1], facts: vec![Fact { start, seqs: vec![seq], ambiguous: true, ..Fact::default() }] })
        })
        .collect())
}

// A word of the self-written lines: `surface/lemma/reading`; `+` instead of a space where two
// words may also be one.
pub fn own(path: &Path) -> std::io::Result<Vec<Gold>> {
    let all = std::fs::read_to_string(path)?;
    let mut out = Vec::new();
    for l in all.lines().filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut text = String::new();
        let mut cuts = vec![Cut::Free];
        let mut facts = Vec::new();
        let mut rest = l;
        while !rest.is_empty() {
            let end = rest.find([' ', '+']).unwrap_or(rest.len());
            let f: Vec<&str> = rest[..end].split('/').collect();
            let start = text.chars().count();
            let len = f[0].chars().count();
            text.push_str(f[0]);
            cuts.extend(std::iter::repeat_n(Cut::Never, len.saturating_sub(1)));
            cuts.push(if rest[end..].starts_with('+') { Cut::May } else { Cut::Must });
            if let Some(l) = f.get(1).filter(|l| !l.is_empty()) {
                facts.push(Fact {
                    start,
                    ends: if rest[end..].starts_with('+') { Vec::new() } else { vec![start + len] },
                    lemmas: l.split('|').map(str::to_owned).collect(),
                    readings: f.get(2).map(|r| vec![(start + len, sound(r))]).unwrap_or_default(),
                    ..Fact::default()
                });
            }
            rest = rest[end..].get(1..).unwrap_or("");
        }
        free_marks(&text, &mut cuts);
        out.push(Gold { text, cuts, facts });
    }
    Ok(out)
}

#[derive(Default, Clone, Debug)]
pub struct Marks {
    pub cut_right: u32,
    pub cut_given: u32,
    pub cut_wanted: u32,
    pub cut_found: u32,
    pub word_right: u32,
    pub word_given: u32,
    pub word_wanted: u32,
    pub word_found: u32,
    pub lemma: (u32, u32),
    pub reading: (u32, u32),
    pub entry: (u32, u32),
    pub entry_met: (u32, u32),
    pub hard: (u32, u32),
}

// Potential forms are words of their own for UniDic (書ける) and forms of 書く here.
fn potential_of(lemma: &str, gold: &str) -> bool {
    let (l, g): (Vec<char>, Vec<char>) = (lemma.chars().collect(), gold.chars().collect());
    if l.is_empty() || g.len() != l.len() + 1 || g.last() != Some(&'る') || l[..l.len() - 1] != g[..l.len() - 1] {
        return false;
    }
    let pair = (l[l.len() - 1], g[l.len() - 1]);
    "うえくけぐげすせつてぬねぶべむめるれ".chars().collect::<Vec<_>>().chunks(2).any(|p| (p[0], p[1]) == pair)
}

impl Marks {
    // Marks one text; `wrong` is told what was not as it should be.
    pub fn add(&mut self, g: &Gold, found: &[Found], mut wrong: impl FnMut(&str, String)) {
        let c: Vec<char> = g.text.chars().collect();
        let n = c.len();
        let part = |a: usize, b: usize| c[a..b.min(n)].iter().collect::<String>();
        let mut has = vec![false; n + 1];
        for f in found {
            has[f.start] = true;
            has[f.end.min(n)] = true;
        }
        for i in 0..=n {
            match (g.cuts[i], has[i]) {
                (Cut::Must, h) => {
                    self.cut_wanted += 1;
                    self.cut_found += h as u32;
                    self.cut_right += h as u32;
                    self.cut_given += h as u32;
                }
                (Cut::May, true) => {
                    self.cut_right += 1;
                    self.cut_given += 1;
                }
                (Cut::Never, true) => self.cut_given += 1,
                _ => {}
            }
        }
        // Words: right if both ends are cuts and no cut that must be is inside.
        for f in found {
            if part(f.start, f.end).chars().all(is_mark) {
                continue;
            }
            self.word_given += 1;
            let ok = g.cuts[f.start] != Cut::Never && g.cuts[f.end.min(n)] != Cut::Never && !g.cuts[f.start + 1..f.end.min(n)].contains(&Cut::Must);
            self.word_right += ok as u32;
            if !ok {
                wrong("cut", format!("{} in {}", part(f.start, f.end), g.text));
            }
        }
        let ends: Vec<usize> = (0..=n).filter(|&i| matches!(g.cuts[i], Cut::Must | Cut::Free)).collect();
        for w in ends.windows(2) {
            if part(w[0], w[1]).chars().all(is_mark) {
                continue;
            }
            self.word_wanted += 1;
            self.word_found += ((has[w[0]] || w[0] == 0) && (has[w[1]] || w[1] == n) && !(w[0] + 1..w[1]).any(|i| has[i] && g.cuts[i] == Cut::Never)) as u32;
        }
        for f in &g.facts {
            let w = found.iter().find(|w| w.start == f.start);
            if !f.lemmas.is_empty()
                && let Some(w) = w.filter(|w| f.ends.is_empty() || f.ends.contains(&w.end))
            {
                let same = |l: &String| *l == w.lemma || potential_of(&w.lemma, l) || format!("{l}する") == w.lemma;
                let ok = f.lemmas.iter().any(same);
                self.lemma.0 += ok as u32;
                self.lemma.1 += 1;
                if !ok {
                    wrong("lemma", format!("{} for {:?} in {}", w.lemma, f.lemmas, g.text));
                }
            }
            if let Some(w) = w
                && let Some((_, r)) = f.readings.iter().find(|r| r.0 == w.end)
            {
                let ok = sound(&w.reading) == *r;
                self.reading.0 += ok as u32;
                self.reading.1 += 1;
                if !ok {
                    wrong("reading", format!("{} {} for {r} in {}", part(w.start, w.end), w.reading, g.text));
                }
            }
            if !f.seqs.is_empty() {
                let met = w.filter(|w| f.ends.is_empty() || f.ends.contains(&w.end) || w.end > f.start);
                let ok = met.is_some_and(|w| w.seq.is_some_and(|s| f.seqs.contains(&s)));
                self.entry.0 += ok as u32;
                self.entry.1 += 1;
                if met.is_some() {
                    self.entry_met.0 += ok as u32;
                    self.entry_met.1 += 1;
                    if f.ambiguous {
                        self.hard.0 += ok as u32;
                        self.hard.1 += 1;
                    }
                }
                if !ok {
                    wrong("entry", format!("{:?} for {:?} at {} in {}", met.map(|w| (&w.lemma, w.seq)), f.seqs, f.start, g.text));
                }
            }
        }
    }

    pub fn join(&mut self, o: &Marks) {
        for (a, b) in [
            (&mut self.cut_right, o.cut_right),
            (&mut self.cut_given, o.cut_given),
            (&mut self.cut_wanted, o.cut_wanted),
            (&mut self.cut_found, o.cut_found),
            (&mut self.word_right, o.word_right),
            (&mut self.word_given, o.word_given),
            (&mut self.word_wanted, o.word_wanted),
            (&mut self.word_found, o.word_found),
        ] {
            *a += b;
        }
        for (a, b) in [(&mut self.lemma, o.lemma), (&mut self.reading, o.reading), (&mut self.entry, o.entry), (&mut self.entry_met, o.entry_met), (&mut self.hard, o.hard)] {
            a.0 += b.0;
            a.1 += b.1;
        }
    }

    // One number for tuning: the mean of what the dataset can say.
    pub fn score(&self) -> f64 {
        let p = |a: u32, b: u32| 100.0 * a as f64 / b as f64;
        let mut all = Vec::new();
        if self.cut_wanted > 0 {
            let (a, b) = (p(self.word_right, self.word_given), p(self.word_found, self.word_wanted));
            all.push(2.0 * a * b / (a + b));
        }
        for (a, b) in [self.lemma, self.reading, self.entry] {
            if b > 0 {
                all.push(p(a, b));
            }
        }
        all.iter().sum::<f64>() / all.len().max(1) as f64
    }

    pub fn show(&self) {
        let p = |a: u32, b: u32| if b == 0 { f64::NAN } else { 100.0 * a as f64 / b as f64 };
        let f1 = |p: f64, r: f64| 2.0 * p * r / (p + r);
        let (bp, br) = (p(self.cut_right, self.cut_given), p(self.cut_found, self.cut_wanted));
        let (wp, wr) = (p(self.word_right, self.word_given), p(self.word_found, self.word_wanted));
        if self.cut_wanted > 0 {
            println!("  boundaries P {bp:.2} R {br:.2} F1 {:.2}   words P {wp:.2} R {wr:.2} F1 {:.2}  ({} words)", f1(bp, br), f1(wp, wr), self.word_wanted);
        }
        for (n, (a, b)) in [("dictionary form", self.lemma), ("reading", self.reading), ("entry", self.entry), ("entry, where a word begins there", self.entry_met), ("entry, spelling with several", self.hard)] {
            if b > 0 {
                println!("  {n}: {:.2}% of {b}", p(a, b));
            }
        }
    }
}
