// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! `build-dict JMDICT.json OUT.sqlite`: JMdict (jmdict-simplified's English JSON) as the index
//! the word finder reads. Prints the date of the JMdict it was made from.

use std::fs::File;
use std::path::Path;

use lindera_ipadic as _; // its build script compiles IPADIC

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [json, out] = args.as_slice() else { return Err("usage: build-dict JMDICT.json OUT.sqlite".into()) };
    let info = rubiyomi_words::jmdict::build(File::open(json)?, Path::new(out), |_| {})?;
    eprintln!("{} words, JMdict of {}", info.words, info.date);
    println!("{}", info.date);
    Ok(())
}
