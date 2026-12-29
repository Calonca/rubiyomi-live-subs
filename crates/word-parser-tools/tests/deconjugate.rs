// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

use word_parser::deconjugate::Rules;
use word_parser::kana::{text, units};
use word_parser_tools::rule_lines;

#[test]
fn takes_inflected_words_back() {
    let lines = rule_lines().unwrap();
    let rules = Rules::load(&lines).unwrap();
    for (s, lemma, names) in [
        ("食べさせられなかった", "食べる", "causative, passive/potential/honorific, negative, past"),
        ("飲んじゃった", "飲む", "finish/completely/end up, contracted, past"),
        ("書いとけば", "書く", "toku (for now), provisional conditional"),
        ("分かんない", "分かる", "slurred, negative"),
        ("よかった", "いい", ""),
        ("していました", "する", "teiru, polite past"),
        ("来なかった", "来る", "negative, past"),
        ("食べている", "食べる", "teiru"),
    ] {
        let u = units(s);
        let forms = rules.undo(&u);
        let made = |f: &&word_parser::deconjugate::Form| {
            let mut l = u[..u.len() - f.taken].to_vec();
            l.extend(&f.ending);
            text(&l) == lemma && f.least <= u.len()
        };
        let found: Vec<String> = forms.iter().filter(made).map(|f| rules.chain(f).into_iter().filter(|n| !n.starts_with('(') && !n.is_empty()).collect::<Vec<_>>().join(", ")).collect();
        println!("{s}: {} forms, {found:?}", forms.len());
        assert!(names.is_empty() || found.iter().any(|f| f == names), "{s}: {found:?}");
    }
}
