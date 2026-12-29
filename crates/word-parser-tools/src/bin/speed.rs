// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! `speed FOLDER`: load time, lines per second on one core and memory of the word parser.
//! tool/word_speed.mjs does the same with the WebAssembly in Node.

use std::path::Path;
use std::time::Instant;

use word_parser::Parser;
use word_parser::pack::Pack;

fn memory(name: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix(name)?.trim_start_matches(':').split_whitespace().next()?.parse::<f64>().ok()).unwrap_or(0.0) / 1024.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: speed FOLDER")?;
    let dir = Path::new(&dir);
    let lines: Vec<String> =
        std::fs::read_to_string(dir.join("data/examples.utf"))?.lines().filter_map(|l| Some(l.strip_prefix("A: ")?.split('\t').next()?.to_owned())).step_by(7).take(20000).collect();
    let before = memory("VmRSS");
    let t = Instant::now();
    let p = Parser::new(Pack::load(std::fs::read(dir.join("words.pack"))?)?)?;
    p.words(&lines[0]);
    let load = t.elapsed();
    let t = Instant::now();
    let found: usize = lines.iter().map(|l| p.words(l).len()).sum();
    let s = t.elapsed().as_secs_f64();
    println!("loaded in {} ms, {:.0} lines/s ({} lines, {found} words), memory {:.0} MB", load.as_millis(), lines.len() as f64 / s, lines.len(), memory("VmRSS") - before);
    Ok(())
}
