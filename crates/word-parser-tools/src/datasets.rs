// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! Which texts are for tuning and which for the test. The two never meet.

use std::path::Path;

use word_parser::kana::units;
use word_parser::pack::Pack;

use crate::gold::{Cut, Fact, Gold};
use crate::{gold, hash, tanaka};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
pub type Sets = Vec<(&'static str, Vec<Gold>)>;

fn tanaka_gold(s: &tanaka::Sentence, pack: &Pack) -> Gold {
    let mut facts = Vec::new();
    let mut at = 0;
    for it in &s.items {
        let Some(i) = s.text[at..].find(&it.form) else { continue };
        let start = s.text[..at + i].chars().count();
        at += i + it.form.len();
        let Some(key) = pack.find(&units(&it.head.word)) else { continue };
        let all: Vec<u32> = pack.refs(key).map(|r| r.entry).collect();
        let fits: Vec<u32> = all
            .iter()
            .copied()
            .filter(|&e| it.head.seq.is_none_or(|q| pack.seq(e) == q))
            .filter(|&e| it.head.reading.as_ref().is_none_or(|r| pack.kana(e).any(|k| k.0 == units(r))))
            .map(|e| pack.seq(e))
            .collect();
        // Where the corpus itself leaves the entry open it is no answer.
        if fits.len() == 1 {
            facts.push(Fact { start, seqs: fits, ambiguous: all.len() > 1, ..Fact::default() });
        }
    }
    let n = s.text.chars().count();
    Gold { text: s.text.clone(), cuts: vec![Cut::Free; n + 1], facts }
}

pub fn load(dir: &Path, test: bool, only: &str, pack: &Pack) -> Res<Sets> {
    let data = dir.join("data");
    let tests = data.join("jiten/Jiten.Tests");
    let ichiran = gold::ichiran(&data.join("ichiran/tests.lisp"))?;
    let mut sets: Sets = Vec::new();
    let want = |n: &str| only.is_empty() || only == n || only == "all";
    if want("gsd") {
        let g = if test {
            gold::ud(&data.join("ud-GSD/ja_gsd-ud-test.conllu"))?
        } else {
            let mut g = gold::ud(&data.join("ud-GSD/ja_gsd-ud-train.conllu"))?;
            g.truncate(3000);
            g
        };
        sets.push(("gsd", g));
    }
    if want("pud") && test {
        sets.push(("pud", gold::ud(&data.join("ud-PUD/ja_pud-ud-test.conllu"))?));
    }
    if want("jiten") {
        sets.push(("jiten", gold::jiten_cuts(&tests.join("MorphologicalAnalyserTests.cs"), &ichiran, test)?));
    }
    if want("jiten-entry") {
        sets.push(("jiten-entry", gold::jiten_entries(&tests.join("FormSelectionTests.cs"), test)?));
    }
    if want("tanaka") {
        let all = tanaka::read(&data.join("examples.utf"))?;
        let chosen: Vec<Gold> = if test {
            tanaka::test_set(&all).into_iter().map(|s| tanaka_gold(s, pack)).collect()
        } else {
            all.iter().filter(|s| !tanaka::is_test(s) && hash(&s.text) % 50 == 7).map(|s| tanaka_gold(s, pack)).collect()
        };
        sets.push(("tanaka", chosen));
    }
    if want("ichiran") && !test {
        sets.push(("ichiran", ichiran));
    }
    let spoken = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/spoken.txt");
    if want("spoken") && spoken.exists() {
        sets.push(("spoken", gold::own(&spoken)?));
    }
    Ok(sets)
}

// A quick sample of the tuning data.
pub fn small(dir: &Path, pack: &Pack) -> Res<Sets> {
    let mut sets = load(dir, false, "", pack)?;
    // The self-written lines are for looking at, not for tuning.
    sets.retain(|s| s.0 != "spoken");
    for (_, g) in &mut sets {
        g.sort_by_key(|g| hash(&g.text));
        g.truncate(600);
    }
    Ok(sets)
}
