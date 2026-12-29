// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! `tune FOLDER`: looks for better costs for the word parser on the tuning data, one cost at a
//! time, and prints them. Never reads the test data.

use std::path::Path;

use word_parser::Parser;
use word_parser::pack::Pack;
use word_parser::words::Costs;
use word_parser_tools::gold::{Gold, Marks};
use word_parser_tools::{datasets, found};

fn score(p: &Parser, sets: &[(&'static str, Vec<Gold>)]) -> (f64, String) {
    let parts: Vec<(f64, String)> = std::thread::scope(|s| {
        let run: Vec<_> = sets
            .iter()
            .flat_map(|(name, g)| g.chunks(g.len().div_ceil(3).max(1)).map(move |c| (*name, c)))
            .map(|(name, g)| {
                s.spawn(move || {
                    let mut m = Marks::default();
                    for x in g {
                        m.add(x, &found(p, &x.text), |_, _| {});
                    }
                    (name, m)
                })
            })
            .collect();
        let mut done: Vec<(&str, Marks)> = Vec::new();
        for r in run {
            let (name, m) = r.join().expect("a tuning thread failed");
            match done.iter_mut().find(|d| d.0 == name) {
                Some(d) => d.1.join(&m),
                None => done.push((name, m)),
            }
        }
        done.into_iter().map(|(n, m)| (m.score(), format!("{n} {:.2}", m.score()))).collect()
    });
    (parts.iter().map(|p| p.0).sum::<f64>() / parts.len() as f64, parts.into_iter().map(|p| p.1).collect::<Vec<_>>().join("  "))
}

type Pick = fn(&mut Costs) -> &mut i32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: tune FOLDER")?;
    let dir = Path::new(&dir);
    let mut p = Parser::new(Pack::load(std::fs::read(dir.join("words.pack"))?)?)?;
    let sets = datasets::small(dir, &p.pack)?;
    let picks: [(&str, Pick); 16] = [
        ("word", |c| &mut c.word),
        ("misfit", |c| &mut c.misfit),
        ("prior", |c| &mut c.prior),
        ("kana", |c| &mut c.kana),
        ("rare", |c| &mut c.rare),
        ("old", |c| &mut c.old),
        ("folded", |c| &mut c.folded),
        ("reading", |c| &mut c.reading),
        ("no_entry", |c| &mut c.no_entry),
        ("grammar_join", |c| &mut c.grammar_join),
        ("undone", |c| &mut c.undone),
        ("short", |c| &mut c.short),
        ("glued", |c| &mut c.glued),
        ("rank", |c| &mut c.rank),
        ("apart", |c| &mut c.apart),
        ("trailing", |c| &mut c.trailing),
    ];
    let (mut best, parts) = score(&p, &sets);
    println!("{best:.3}  {parts}");
    for step in [0.35, 0.15] {
        for (name, pick) in &picks {
            for sign in [1.0, -1.0] {
                loop {
                    let before = *pick(&mut p.costs);
                    let by = ((before.abs() as f64 * step) as i32).max(if *name == "prior" { 2 } else { 100 });
                    *pick(&mut p.costs) = before + (by as f64 * sign) as i32;
                    let (now, parts) = score(&p, &sets);
                    if now <= best + 0.005 {
                        *pick(&mut p.costs) = before;
                        break;
                    }
                    best = now;
                    println!("{best:.3}  {name} {before} -> {}  {parts}", *pick(&mut p.costs));
                }
            }
        }
    }
    println!("{:#?}", p.costs);
    Ok(())
}
