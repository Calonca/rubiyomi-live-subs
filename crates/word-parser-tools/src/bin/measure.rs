// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! `measure FOLDER tune|test [DATASET] [WHAT]`: marks the word parser on open datasets.
//! With WHAT (cut, lemma, reading, entry) it also lists what was wrong; only `tune` allows that.

use std::collections::HashMap;
use std::path::Path;

use word_parser::Parser;
use word_parser::pack::Pack;
use word_parser_tools::gold::Marks;
use word_parser_tools::{datasets, found, hash};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, part) = match args.as_slice() {
        [d, p, ..] if p == "tune" || p == "test" => (Path::new(d), p.as_str()),
        _ => return Err("usage: measure FOLDER tune|test [DATASET] [cut|lemma|reading|entry]".into()),
    };
    let test = part == "test";
    let only = args.get(2).map(String::as_str).unwrap_or("");
    let list = args.get(3).map(String::as_str).filter(|_| !test);
    let parser = Parser::new(Pack::load(std::fs::read(dir.join("words.pack"))?)?)?;
    let sets = datasets::load(dir, test, only, &parser.pack)?;
    for (name, golds) in &sets {
        println!("\n== {name} ({part}), {} texts", golds.len());
        let mut wrongs: HashMap<String, u32> = HashMap::new();
        let mut marks = Marks::default();
        for g in golds {
            marks.add(g, &found(&parser, &g.text), |kind, s| {
                if list == Some(kind) {
                    *wrongs.entry(s).or_default() += 1;
                }
            });
        }
        marks.show();
        let mut seen: Vec<&String> = wrongs.keys().collect();
        seen.sort_by_key(|s| hash(s));
        for s in seen.iter().take(std::env::var("MAX").ok().and_then(|m| m.parse().ok()).unwrap_or(80)) {
            println!("    {s}");
        }
    }
    Ok(())
}
