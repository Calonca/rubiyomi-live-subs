// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! `words PACK [TEXT...]`: the words of the text, or of each line of the input.

use std::io::BufRead;

use word_parser::kana::text;
use word_parser::pack::Pack;
use word_parser::Parser;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let pack = args.next().ok_or("usage: words PACK [TEXT...]")?;
    let p = Parser::new(Pack::load(std::fs::read(pack)?)?)?;
    let given: Vec<String> = args.collect();
    let brief = std::env::var_os("BRIEF").is_some();
    let show = |line: &str| {
        let u: Vec<u16> = line.encode_utf16().collect();
        let words = p.words(line);
        if brief {
            println!("{}", words.iter().map(|w| text(&u[w.start..w.end])).collect::<Vec<_>>().join(" | "));
            return;
        }
        println!("{line}");
        for w in words {
            let gloss = w.entry.map(|e| p.pack.gloss(e).lines().next().unwrap_or_default().to_owned()).unwrap_or_default();
            println!("  {} [{}] {} {} {} #{} {} : {}", text(&u[w.start..w.end]), w.reading, w.kind.name(), w.lemma, w.lemma_reading, w.seq.unwrap_or(0), w.inflection.join(" + "), gloss.chars().take(60).collect::<String>());
        }
    };
    if given.is_empty() {
        for l in std::io::stdin().lock().lines() {
            show(&l?);
        }
    } else {
        given.iter().for_each(|l| show(l));
    }
    Ok(())
}
