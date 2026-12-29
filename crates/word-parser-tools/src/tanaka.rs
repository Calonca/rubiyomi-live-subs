// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! The Tanaka corpus: example sentences with their words tied to JMdict ("B lines").

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::hash;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Head {
    pub word: String,
    pub reading: Option<String>,
    pub seq: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub head: Head,
    // As it stands in the sentence.
    pub form: String,
    // A person checked this word in this sentence (~).
    pub checked: bool,
}

pub struct Sentence {
    pub text: String,
    pub items: Vec<Item>,
}

fn item(t: &str) -> Option<Item> {
    let checked = t.ends_with('~');
    let t = t.trim_end_matches('~');
    let end = t.find(['(', '[', '{']).unwrap_or(t.len());
    let word = t[..end].split('|').next()?.to_owned();
    let part = |a: char, b: char| t[end..].find(a).and_then(|i| t[end + i + 1..].find(b).map(|j| &t[end + i + 1..end + i + 1 + j]));
    let paren = part('(', ')');
    let seq = paren.and_then(|p| p.strip_prefix('#')).and_then(|n| n.parse().ok());
    let reading = paren.filter(|p| !p.starts_with('#')).map(str::to_owned);
    let form = part('{', '}').map_or_else(|| word.clone(), str::to_owned);
    (!word.is_empty()).then_some(Item { head: Head { word, reading, seq }, form, checked })
}

pub fn read(path: &Path) -> std::io::Result<Vec<Sentence>> {
    let all = String::from_utf8_lossy(&std::fs::read(path)?).into_owned();
    let mut out = Vec::new();
    let mut text = None;
    for l in all.lines() {
        if let Some(a) = l.strip_prefix("A: ") {
            text = a.split('\t').next().map(str::to_owned);
        } else if let (Some(b), Some(t)) = (l.strip_prefix("B: "), text.take()) {
            out.push(Sentence { text: t, items: b.split_whitespace().filter_map(item).collect() });
        }
    }
    Ok(out)
}

// One sentence in ten is for the test and never counted or looked at.
pub fn is_test(s: &Sentence) -> bool {
    hash(&s.text).is_multiple_of(10)
}

const NEAR: usize = 8;

fn pieces(t: &str) -> Vec<u64> {
    let c: Vec<char> = t.chars().filter(|c| !c.is_ascii_punctuation() && !"。、「」？！".contains(*c)).collect();
    c.windows(NEAR).map(|w| hash(&w.iter().collect::<String>())).collect()
}

// The test sentences. The corpus holds many variants of one sentence: a test sentence that
// shares eight letters in a row with one outside the test is left out.
pub fn test_set(all: &[Sentence]) -> Vec<&Sentence> {
    let seen: HashSet<u64> = all.iter().filter(|s| !is_test(s)).flat_map(|s| pieces(&s.text)).collect();
    all.iter().filter(|s| is_test(s) && !pieces(&s.text).iter().any(|p| seen.contains(p))).collect()
}

// How often each word is used outside the test.
pub fn counts(path: &Path) -> std::io::Result<HashMap<Head, u32>> {
    let mut out = HashMap::new();
    for s in read(path)?.iter().filter(|s| !is_test(s)) {
        for i in &s.items {
            *out.entry(i.head.clone()).or_default() += 1;
        }
    }
    Ok(out)
}
