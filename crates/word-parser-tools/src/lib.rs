// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! What the word parser's tools share: readers for the datasets.

pub mod datasets;
pub mod gold;
pub mod tanaka;

// One line of a CSV without line breaks inside its fields.
pub fn csv_line(l: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut quoted = false;
    let mut chars = l.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                out.last_mut().unwrap().push('"');
            }
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(String::new()),
            _ => out.last_mut().unwrap().push(c),
        }
    }
    out
}

// FNV-1a: splits data the same way on every computer.
pub fn hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

// JL's deconjugation rules in the form the parser loads: its lists of parallel endings and tags
// written out, one rule per line.
pub fn rule_lines() -> Result<String, Box<dyn std::error::Error>> {
    let json: serde_json::Value = serde_json::from_str(include_str!("../../word-parser/rules/deconjugation_rules.json"))?;
    let mut out = String::new();
    for r in json.as_array().ok_or("the rules are no list")? {
        let list = |k: &str| -> Vec<&str> { r[k].as_array().map(|a| a.iter().filter_map(|v| v.as_str()).collect()).unwrap_or_default() };
        let (from, to, from_tag, to_tag) = (list("con_end"), list("dec_end"), list("con_tag"), list("dec_tag"));
        let n = from.len().max(to.len()).max(from_tag.len()).max(to_tag.len());
        // A list of one stands for all.
        let pick = |l: &[&str], i: usize| l.get(i).or(l.first()).map(|s| s.to_string()).unwrap_or_default();
        for i in 0..n {
            let f = [r["type"].as_str().unwrap_or_default().into(), pick(&from, i), pick(&to, i), pick(&from_tag, i), pick(&to_tag, i), r["detail"].as_str().unwrap_or_default().into()];
            out.push_str(&f.join("\t"));
            out.push('\n');
        }
    }
    Ok(out)
}

// What the parser finds, with places in chars.
pub fn found(p: &word_parser::Parser, text: &str) -> Vec<gold::Found> {
    let mut chars = vec![0; text.encode_utf16().count() + 1];
    let mut at = 0;
    for (i, c) in text.chars().enumerate() {
        chars[at] = i;
        at += c.len_utf16();
    }
    chars[at] = text.chars().count();
    p.words(text)
        .into_iter()
        .map(|w| gold::Found {
            start: chars[w.start],
            end: chars[w.end],
            lemma: w.lemma,
            reading: w.reading,
            seq: w.seq,
            inflection: w.inflection,
            meaning: w.entry.map(|e| p.pack.gloss(e).to_owned()).unwrap_or_default(),
            kind: w.kind.name(),
        })
        .collect()
}
