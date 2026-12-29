// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! `build-words FOLDER OUT.pack`: turns SudachiDict's small lexicon and its connection costs,
//! JMdict and counts from the Tanaka corpus into the one file the word parser reads.
//!
//! FOLDER holds what tool/word_parser_data.sh downloads. Prints JMdict's date.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader};
use std::path::Path;

use word_parser::kana::{fold, fold_all, is_kana, is_kanji, units};
use word_parser::pack::*;
use word_parser::pos::{self, Class};
use word_parser_tools::{csv_line, rule_lines, tanaka};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn class(p: &[String]) -> Class {
    use Class::*;
    let f = |i: usize| p[i].as_str();
    match (f(0), f(1), f(2)) {
        ("名詞", "普通名詞", "サ変可能" | "サ変形状詞可能") => SuruNoun,
        ("名詞", "数詞", _) => Number,
        ("名詞", "固有名詞", "地名") => Place,
        ("名詞", "固有名詞", "人名") => if f(3) == "姓" { Surname } else { GivenName },
        ("名詞", "固有名詞", _) => OtherName,
        ("名詞", ..) => Noun,
        ("代名詞", ..) => Pronoun,
        ("動詞", "非自立可能", _) => HelperVerb,
        ("動詞", ..) => Verb,
        ("形容詞", ..) => Adjective,
        ("形状詞", "助動詞語幹", _) => AuxiliaryStem,
        ("形状詞", ..) => NaAdjective,
        ("副詞", ..) => Adverb,
        ("連体詞", ..) => Adnominal,
        ("接続詞", ..) => Conjunction,
        ("感動詞", "フィラー", _) => Filler,
        ("感動詞", ..) => Interjection,
        ("接頭辞", ..) => Prefix,
        ("接尾辞", "名詞的", "助数詞") => Counter,
        ("接尾辞", "名詞的", _) => NounSuffix,
        ("接尾辞", "動詞的", _) => VerbSuffix,
        ("接尾辞", "形容詞的", _) => AdjectiveSuffix,
        ("接尾辞", ..) => NaSuffix,
        ("助詞", "格助詞", _) => CaseParticle,
        ("助詞", "係助詞", _) => TopicParticle,
        ("助詞", "副助詞", _) => AdverbialParticle,
        ("助詞", "接続助詞", _) => JoiningParticle,
        ("助詞", "終助詞", _) => FinalParticle,
        ("助詞", ..) => NominalParticle,
        ("助動詞", ..) => if matches!(f(4), "助動詞-ダ" | "助動詞-デス") { Copula } else { Auxiliary },
        ("空白", ..) => Space,
        _ => Symbol,
    }
}

// UniDic's inflection type as JMdict's parts of speech.
fn row(pos: &str, kind: &str) -> u64 {
    if pos != "動詞" {
        return 0;
    }
    let (group, line) = kind.split_once('-').unwrap_or((kind, ""));
    match (group, line) {
        ("五段", "カ行") => pos::bits(&["v5k", "v5k-s"]),
        ("五段", "ガ行") => pos::bits(&["v5g"]),
        ("五段", "サ行") => pos::bits(&["v5s"]),
        ("五段", "タ行") => pos::bits(&["v5t"]),
        ("五段", "ナ行") => pos::bits(&["v5n"]),
        ("五段", "バ行") => pos::bits(&["v5b"]),
        ("五段", "マ行") => pos::bits(&["v5m"]),
        ("五段", "ラ行") => pos::bits(&["v5r", "v5r-i", "v5aru"]),
        ("五段", _) => pos::bits(&["v5u", "v5u-s"]),
        ("上一段" | "下一段", _) => pos::bits(&["v1", "v1-s", "vz"]),
        ("サ行変格", _) => pos::bits(&["vs-i", "vs-s", "vz", "v1", "v5s"]),
        ("カ行変格", _) => pos::bits(&["vk"]),
        _ => 0,
    }
}

struct Morph {
    id: u16,
    cost: i16,
    class: u8,
    reading: u32,
}

#[derive(Default)]
struct Key {
    morphs: Vec<Morph>,
    refs: Vec<Ref>,
}

#[derive(Default)]
struct Entry {
    seq: u32,
    kanji: Vec<(Vec<u16>, u8)>,
    kana: Vec<(Vec<u16>, u8, Vec<String>, bool)>,
    pos: u64,
    uk: bool,
    old: bool,
    pri: u32,
    senses: Vec<String>,
}

// The costs of the pairs of connection ids in use, with near-equal rows and columns merged.
struct Matrix {
    left: Vec<u16>,
    right: Vec<u16>,
    cells: Vec<u8>,
    rows: usize,
}

const N: usize = IDS;

fn merge_near(used: &[bool], weight: &[u32], line: impl Fn(usize) -> Vec<i16>, limit: f32) -> (Vec<u16>, Vec<Vec<i16>>) {
    let mut order: Vec<usize> = (0..N).filter(|&i| used[i]).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(weight[i]));
    let mut kept: Vec<Vec<i16>> = Vec::new();
    let mut to = vec![0u16; N];
    for i in order {
        let l = line(i);
        let mut best = (limit * l.len() as f32, usize::MAX);
        for (k, c) in kept.iter().enumerate() {
            let mut d = 0f32;
            for (a, b) in l.chunks(512).zip(c.chunks(512)) {
                d += a.iter().zip(b).map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs()).sum::<u32>() as f32;
                if d >= best.0 {
                    break;
                }
            }
            if d < best.0 {
                best = (d, k);
            }
        }
        if best.1 == usize::MAX {
            best.1 = kept.len();
            kept.push(l);
        }
        to[i] = best.1 as u16;
    }
    (to, kept)
}

// The connection costs inside a compiled Sudachi dictionary: after a header of 272 bytes and the
// parts of speech (a count, then six strings each, with their length in one or two bytes).
fn compiled_matrix(d: &[u8]) -> Option<Vec<u8>> {
    let two = |at: usize| Some(u16::from_le_bytes([*d.get(at)?, *d.get(at + 1)?]) as usize);
    let mut at = 272;
    let n = two(at)?;
    at += 2;
    for _ in 0..n * 6 {
        let mut len = *d.get(at)? as usize;
        at += 1;
        if len > 127 {
            len = (len & 127) << 8 | *d.get(at)? as usize;
            at += 1;
        }
        at += 2 * len;
    }
    (two(at)? == N && two(at + 2)? == N).then(|| d.get(at + 4..at + 4 + 2 * N * N).map(<[u8]>::to_vec))?
}

fn matrix(dir: &Path, weight: &[u32], limit: f32) -> Res<Matrix> {
    let raw = compiled_matrix(&std::fs::read(dir.join("system_small.dic"))?).ok_or("system_small.dic is not of the known format")?;
    let m: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]).clamp(-8191, 8127)).collect();
    let mut used: Vec<bool> = weight.iter().map(|&w| w > 0).collect();
    used[0] = true;
    let cols: Vec<usize> = (0..N).filter(|&i| used[i]).collect();
    // A line of the raw matrix is one next word, a column one word before it.
    let (left, rows) = merge_near(&used, weight, |i| cols.iter().map(|&j| m[i * N + j]).collect(), limit);
    let place: HashMap<usize, usize> = cols.iter().enumerate().map(|(a, &b)| (b, a)).collect();
    let (right, kept) = merge_near(&used, weight, |j| rows.iter().map(|r| r[place[&j]]).collect(), limit);
    let width = kept.len();
    let mut cells = Vec::with_capacity(rows.len() * width);
    for r in 0..rows.len() {
        cells.extend(kept.iter().map(|c| ((c[r] as f32 / COST_STEP as f32).round() as i32 + COST_ZERO).clamp(0, 255) as u8));
    }
    eprintln!("matrix: {} ids in use, {} x {width} kept", cols.len(), rows.len());
    Ok(Matrix { left, right, cells, rows: width })
}

fn between<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let rest = line.strip_prefix('<')?.strip_prefix(tag)?;
    let start = rest.find('>')? + 1;
    rest.get(start..rest.rfind("</")?)
}

fn plain(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

const SENSES: usize = 5;
const GLOSSES: usize = 4;

// JMdict_e, one element per line as the EDRDG writes it.
fn jmdict(path: &Path) -> Res<(Vec<Entry>, String)> {
    let mut out = Vec::new();
    let mut date = String::new();
    let mut e = Entry::default();
    let (mut kebs, mut flags, mut restr, mut nokanji) = (String::new(), 0u8, Vec::new(), false);
    let (mut gloss, mut misc, mut olds, mut senses, mut uks) = (Vec::new(), Vec::<String>::new(), 0, 0, 0);
    let mut sense_pos = 0u64;
    for line in BufReader::new(std::fs::File::open(path)?).lines() {
        let line = line?;
        let l = line.trim();
        let pri = |v: &str| match v {
            "ichi1" => 14,
            "news1" | "spec1" => 10,
            "spec2" | "gai1" => 6,
            "ichi2" | "news2" | "gai2" => 4,
            _ => v.strip_prefix("nf").and_then(|n| n.parse::<u32>().ok()).map_or(0, |n| 24u32.saturating_sub(n / 2)),
        };
        if let Some(d) = l.strip_prefix("<!-- JMdict created: ") {
            date = d.trim_end_matches(" -->").to_owned();
        } else if let Some(v) = between(l, "ent_seq") {
            e = Entry { seq: v.parse()?, ..Entry::default() };
            (olds, senses, uks, sense_pos) = (0, 0, 0, 0);
        } else if let Some(v) = between(l, "keb").or_else(|| between(l, "reb")) {
            (kebs, flags, nokanji) = (plain(v), 0, false);
            restr.clear();
        } else if let Some(v) = between(l, "ke_inf").or_else(|| between(l, "re_inf")) {
            if matches!(v, "&sK;" | "&sk;" | "&rK;" | "&rk;" | "&ik;" | "&iK;" | "&oK;" | "&ok;" | "&io;") {
                flags |= REF_RARE;
            }
        } else if let Some(v) = between(l, "ke_pri").or_else(|| between(l, "re_pri")) {
            e.pri = e.pri.max(pri(v));
            flags |= REF_COMMON;
        } else if l.starts_with("<re_nokanji") {
            nokanji = true;
        } else if let Some(v) = between(l, "re_restr") {
            restr.push(plain(v));
        } else if l == "</k_ele>" {
            e.kanji.push((units(&kebs), flags | REF_KANJI));
        } else if l == "</r_ele>" {
            e.kana.push((units(&kebs), flags, restr.clone(), nokanji));
        } else if l == "<sense>" {
            gloss.clear();
            misc.clear();
            senses += 1;
            sense_pos = 0;
        } else if let Some(v) = between(l, "pos") {
            let v = v.trim_matches(['&', ';']);
            let v = match v {
                "n-pr" | "n-t" => "n",
                "n-adv" => "adv",
                "v5uru" | "v5r" => "v5r",
                "adj-nari" => "adj-na",
                "adj-ku" | "adj-shiku" | "adj-kari" | "vn" | "vr" | "v-unspec" => "old",
                _ if v.starts_with("v2") || v.starts_with("v4") => "old",
                _ => v,
            };
            if let Some(i) = pos::NAMES.iter().position(|n| *n == v) {
                sense_pos |= 1 << i;
            }
        } else if let Some(v) = between(l, "misc") {
            misc.push(v.to_owned());
        } else if let Some(v) = between(l, "gloss") {
            if gloss.len() < GLOSSES {
                gloss.push(plain(v));
            }
        } else if l == "</sense>" {
            let has = |m: &str| misc.iter().any(|x| x == m);
            olds += (has("&arch;") || has("&obs;") || has("&rare;")) as u32;
            uks += (has("&uk;") && senses <= 2) as u32;
            e.pos |= sense_pos;
            if e.senses.len() < SENSES && !gloss.is_empty() {
                e.senses.push(gloss.join("; "));
            }
        } else if l == "</entry>" {
            e.old = olds == senses;
            e.uk = uks > 0;
            out.push(std::mem::take(&mut e));
        }
    }
    Ok((out, date))
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, out] = args.as_slice() else { return Err("usage: build-words FOLDER OUT.pack".into()) };
    let dir = Path::new(dir);
    let limit: f32 = std::env::var("MERGE").ok().and_then(|v| v.parse().ok()).unwrap_or(150.0);
    let mut keys: BTreeMap<Vec<u16>, Key> = BTreeMap::new();

    // The lexicon.
    let mut readings: HashMap<Vec<u16>, u32> = HashMap::new();
    let mut reading_list: Vec<Vec<u16>> = Vec::new();
    let mut weight = vec![0u32; N];
    let mut forms = vec![0u8; N];
    let mut inflects = vec![0u64; N];
    let mut lines = 0;
    for line in BufReader::new(std::fs::File::open(dir.join("small_lex.csv"))?).lines() {
        let f = csv_line(&line?);
        let (Ok(id), Ok(cost)) = (f[1].parse::<u16>(), f[3].parse::<i16>()) else { continue };
        // Classical inflections are thousands of rows nobody says; the few still used (べし,
        // ぬ, なり) are auxiliaries and stay.
        if f[9].starts_with("文語") && f[5] != "助動詞" {
            continue;
        }
        let s = units(&f[0]);
        if s.is_empty() || s.len() > 30 || s.iter().any(|c| (0xD800..0xE000).contains(c)) {
            continue;
        }
        let r = fold_all(&units(&f[11]));
        let tail = s.iter().rev().take_while(|&&c| is_kana(c)).count();
        let same = r.len() >= tail && s[s.len() - tail..].iter().zip(&r[r.len() - tail..]).all(|(a, b)| fold(*a) == *b);
        let reading = if tail == s.len() || !s.iter().any(|&c| is_kanji(c)) || !same || r.iter().any(|c| !(0x3000..0x3100).contains(c)) {
            NO_READING
        } else {
            let head = r[..r.len() - tail].to_vec();
            *readings.entry(head.clone()).or_insert_with(|| {
                reading_list.push(head);
                reading_list.len() as u32 - 1
            })
        };
        weight[id as usize] += 1;
        forms[id as usize] = match f[10].split('-').next().unwrap_or_default() {
            "未然形" => 1,
            "連用形" => 2,
            "終止形" => 3,
            "連体形" => 4,
            "仮定形" => 5,
            "命令形" => 6,
            "意志推量形" => 7,
            "語幹" => 8,
            _ => 0,
        };
        inflects[id as usize] |= row(&f[5], &f[9]);
        keys.entry(s).or_default().morphs.push(Morph { id, cost, class: class(&f[5..11]) as u8, reading });
        lines += 1;
    }
    eprintln!("lexicon: {lines} morphemes, {} texts, {} readings", keys.len(), reading_list.len());
    // The ids the rules for unknown words use (word_parser::morph).
    for id in word_parser::morph::UNKNOWN_IDS {
        weight[id as usize] = weight[id as usize].max(1);
    }
    let m = matrix(dir, &weight, limit)?;

    // JMdict.
    let (mut entries, date) = jmdict(&dir.join("JMdict_e"))?;
    let counts = tanaka::counts(&dir.join("examples.utf"))?;
    let mut by_form: HashMap<Vec<u16>, Vec<usize>> = HashMap::new();
    for (i, e) in entries.iter().enumerate() {
        for f in e.kanji.iter().map(|k| &k.0).chain(e.kana.iter().map(|k| &k.0)) {
            by_form.entry(f.clone()).or_default().push(i);
        }
    }
    let mut used = vec![0f32; entries.len()];
    for (h, n) in &counts {
        let empty = Vec::new();
        let all = by_form.get(&units(&h.word)).unwrap_or(&empty);
        let fits: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&i| h.seq.is_none_or(|s| entries[i].seq == s))
            .filter(|&i| h.reading.as_ref().is_none_or(|r| entries[i].kana.iter().any(|k| k.0 == units(r))))
            .collect();
        // The corpus names a reading or an entry where a word is ambiguous. Where several are
        // still possible it means the plainest: the one marked common, or read so first.
        let rank = |i: usize| {
            let e = &entries[i];
            let r = h.reading.as_ref().map_or(0, |r| e.kana.iter().position(|k| k.0 == units(r)).unwrap_or(9));
            (std::cmp::Reverse(e.pri), r, i)
        };
        if let Some(&i) = fits.iter().min_by_key(|&&i| rank(i)) {
            used[i] += *n as f32;
        }
    }
    for (i, e) in entries.iter().enumerate() {
        let folded = e.kana.iter().filter(|k| k.0.iter().any(|&c| fold(c) != c)).map(|k| (fold_all(&k.0), k.1 | REF_FOLDED));
        let refs: Vec<(Vec<u16>, u8)> = e.kanji.iter().cloned().chain(e.kana.iter().map(|k| (k.0.clone(), k.1))).chain(folded).collect();
        for (s, flags) in refs {
            if s.len() > 40 {
                continue;
            }
            let k = keys.entry(s).or_default();
            if !k.refs.iter().any(|r| r.entry == i as u32) && k.refs.len() < 255 {
                k.refs.push(Ref { entry: i as u32, flags });
            }
        }
    }

    let mut w = Writer::new();
    let mut place: HashMap<&[u16], u32> = HashMap::new();
    for (i, (s, k)) in keys.iter().enumerate() {
        place.insert(s, i as u32);
        w.u8(Col::KeyLen, s.len() as u8);
        for &c in s {
            w.u16(Col::KeyText, c);
        }
        let n = k.morphs.len().min(255);
        w.u8(Col::MorphCount, n as u8);
        for m in &k.morphs[..n] {
            w.u16(Col::MorphId, m.id);
            w.u16(Col::MorphCost, m.cost as u16);
            w.u8(Col::MorphClass, m.class);
            w.u24(Col::MorphReading, m.reading);
        }
        w.u8(Col::RefCount, k.refs.len() as u8);
        for r in &k.refs {
            w.u24(Col::RefEntry, r.entry);
            w.u8(Col::RefFlags, r.flags);
        }
    }
    for r in &reading_list {
        w.u8(Col::ReadingLen, r.len() as u8);
        for c in r {
            w.u8(Col::ReadingText, (c - 0x3000) as u8);
        }
    }
    for i in 0..N {
        w.u16(Col::Left, m.left[i]);
        w.u16(Col::Right, m.right[i]);
        w.u8(Col::IdForm, forms[i]);
        w.bytes(Col::IdPos, &inflects[i].to_le_bytes());
    }
    w.bytes(Col::Matrix, &m.cells);
    for (i, e) in entries.iter_mut().enumerate() {
        w.u24(Col::EntrySeq, e.seq);
        w.bytes(Col::EntryPos, &e.pos.to_le_bytes());
        w.u8(Col::EntryFlags, if e.uk { ENTRY_KANA } else { 0 } | if e.old { ENTRY_OLD } else { 0 });
        let seen = (8.0 * (1.0 + used[i]).log2()).round() as u32;
        w.u8(Col::EntryPrior, (seen + e.pri).min(255) as u8);
        e.kanji.retain(|k| k.0.len() <= 40);
        e.kana.retain(|k| k.0.len() <= 40);
        w.u8(Col::EntryKanji, e.kanji.len() as u8);
        w.u8(Col::EntryKana, e.kana.len() as u8);
        for k in &e.kanji {
            w.u24(Col::FormKey, place[k.0.as_slice()]);
            w.u16(Col::FormLimit, 0xFFFF);
        }
        for (s, _, restr, nokanji) in &e.kana {
            w.u24(Col::FormKey, place[s.as_slice()]);
            let bit = |r: &String| e.kanji.iter().position(|k| k.0 == units(r)).filter(|&p| p < 16).map_or(0, |p| 1u16 << p);
            let limit = if *nokanji { 0 } else if restr.is_empty() { 0xFFFF } else { restr.iter().map(bit).fold(0, |a, b| a | b) };
            w.u16(Col::FormLimit, limit);
        }
        let g = e.senses.join("\n");
        w.u16(Col::GlossLen, g.len() as u16);
        w.bytes(Col::Gloss, g.as_bytes());
    }
    let about = format!(
        "{}\nJMdict: {date}, {} entries, (C) Electronic Dictionary Research and Development Group, CC BY-SA 4.0\nSudachiDict: small, {}, Apache-2.0; contains parts of UniDic (BSD)\nTanaka corpus: word counts, CC BY 2.0 FR\nDeconjugation rules: JL and Nazeka, Apache-2.0\n",
        m.rows,
        entries.len(),
        std::fs::read_to_string(dir.join("sudachi_version")).unwrap_or_default().trim(),
    );
    w.bytes(Col::Meta, about.as_bytes());
    w.bytes(Col::Rules, rule_lines()?.as_bytes());
    let names = ["meta", "key len", "key text", "morph n", "morph id", "morph cost", "morph class", "morph reading", "reading len", "reading text", "left", "right", "matrix", "id form", "id pos", "ref n", "ref entry", "ref flags", "seq", "pos", "flags", "prior", "kanji n", "kana n", "form key", "form limit", "gloss len", "gloss", "rules"];
    for (n, c) in names.iter().zip(&w.cols) {
        eprintln!("{n:>14} {:>10}", c.len());
    }
    let bytes = w.finish();
    eprintln!("{} entries, {} keys, {:.1} MB", entries.len(), keys.len(), bytes.len() as f64 / 1e6);
    std::fs::write(out, bytes)?;
    println!("{date}");
    Ok(())
}
