// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// Finds the words of a Japanese text: IPADIC (through lindera) cuts it into morphemes,
// merge.rs joins a verb or adjective with its endings, and JMdict gives each word its
// dictionary form, reading and meanings.

use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, Mutex};

use lindera::dictionary::{Dictionary, load_fs_dictionary};
use lindera::mode::Mode;
use lindera::segmenter::Segmenter;
use lindera_dictionary::dictionary::character_definition::CharacterDefinition;
use lindera_dictionary::dictionary::connection_cost_matrix::ConnectionCostMatrix;
use lindera_dictionary::dictionary::metadata::Metadata;
use lindera_dictionary::dictionary::prefix_dictionary::PrefixDictionary;
use lindera_dictionary::dictionary::unknown_dictionary::UnknownDictionary;
use serde::{Deserialize, Serialize};

use crate::cards::WordKey;
use crate::jmdict::{Entry, Jmdict};
use crate::kana::{is_katakana, to_hiragana};
use crate::merge::{Merged, Morph, merge};

// Bumped whenever `Finder::words` would split a text differently, so saved words are found again.
pub const WORDS_FORMAT: u32 = 1;

// The files of a compiled IPADIC, as lindera writes them into its directory.
pub const IPADIC_FILES: [&str; 9] =
    ["metadata.json", "char_def.bin", "matrix.mtx", "dict.trie", "dict.valsidx", "dict.vals", "dict.wordsidx", "dict.words", "unk.bin"];

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Word {
    // In chars of the text, not bytes or UTF-16 units.
    pub start: usize,
    pub len: usize,
    pub spelling: String,
    pub reading: String,
    pub meanings: Vec<String>,
    // JMdict's part-of-speech tags, such as v5r or adj-i.
    pub pos: Vec<String>,
    pub jmdict_id: Option<u32>,
}

impl Word {
    pub fn key(&self) -> WordKey {
        WordKey(format!("{}|{}", self.spelling, self.reading))
    }
}

pub struct Finder {
    segmenter: Segmenter,
    jmdict: Mutex<Jmdict>,
}

impl Finder {
    // From the dictionaries on disk: IPADIC's directory and JMdict's index.
    pub fn open(ipadic_dir: &Path, jmdict_path: &Path) -> Result<Self, String> {
        let dictionary = load_fs_dictionary(ipadic_dir).map_err(|e| format!("The word finder can't load: {e}"))?;
        let jmdict = Jmdict::open(jmdict_path).map_err(|e| format!("The dictionary can't open: {e}"))?;
        Ok(Self::with(dictionary, jmdict))
    }

    // From the dictionaries in memory: `ipadic` gives the bytes of each of IPADIC_FILES,
    // `jmdict` is the index's bytes. For where there is no file system, such as a browser.
    pub fn from_bytes(mut ipadic: impl FnMut(&str) -> Option<Vec<u8>>, jmdict: &[u8]) -> Result<Self, String> {
        let mut file = |name: &str| ipadic(name).ok_or_else(|| format!("The word finder's {name} is missing"));
        let bad = |e: lindera_dictionary::error::LinderaError| format!("The word finder can't load: {e}");
        let metadata = Metadata::load(&file("metadata.json")?).map_err(bad)?;
        metadata.validate_format_version().map_err(bad)?;
        let character_definition = CharacterDefinition::load(&file("char_def.bin")?).map_err(bad)?;
        let connection_cost_matrix = ConnectionCostMatrix::load(file("matrix.mtx")?).map_err(bad)?;
        let prefix_dictionary = PrefixDictionary::load(
            file("dict.trie")?,
            file("dict.valsidx")?,
            file("dict.vals")?,
            file("dict.wordsidx")?,
            file("dict.words")?,
        )
        .map_err(bad)?;
        let unknown_dictionary = UnknownDictionary::load(&file("unk.bin")?).map_err(bad)?;
        let dictionary = Dictionary {
            prefix_dictionary: Arc::new(prefix_dictionary),
            connection_cost_matrix: Arc::new(connection_cost_matrix),
            character_definition: Arc::new(character_definition),
            unknown_dictionary: Arc::new(unknown_dictionary),
            metadata: Arc::new(metadata),
        };
        let jmdict = Jmdict::from_bytes(jmdict).map_err(|e| format!("The dictionary can't open: {e}"))?;
        Ok(Self::with(dictionary, jmdict))
    }

    fn with(dictionary: Dictionary, jmdict: Jmdict) -> Self {
        Finder { segmenter: Segmenter::new(Mode::Normal, dictionary, None), jmdict: Mutex::new(jmdict) }
    }

    fn morphs(&self, text: &str) -> Vec<Morph> {
        let Ok(tokens) = self.segmenter.segment(Cow::Borrowed(text)) else { return Vec::new() };
        // Lindera counts bytes; the reader counts chars.
        let mut morphs = Vec::with_capacity(tokens.len());
        let mut chars_before = 0;
        let mut byte_at = 0;
        for mut t in tokens {
            chars_before += text[byte_at..t.byte_start].chars().count();
            let surface = t.surface.to_string();
            let len = surface.chars().count();
            let d = t.details();
            let field = |i: usize| d.get(i).filter(|v| **v != "*").map(|v| v.to_string()).unwrap_or_default();
            morphs.push(Morph {
                start: chars_before,
                len,
                pos: [field(0), field(1), field(2)],
                base: field(6),
                reading: field(7),
                surface,
            });
            chars_before += len;
            byte_at = t.byte_end;
        }
        morphs
    }

    pub fn word_at(&self, text: &str, at: usize) -> Option<Word> {
        let merged = merge(&self.morphs(text));
        let w = merged.into_iter().find(|w| (w.start..w.start + w.len).contains(&at))?;
        let jmdict = self.jmdict.lock().unwrap_or_else(|e| e.into_inner());
        Some(found(&jmdict, text, &w))
    }

    // The words worth a colour: particles, endings and symbols are left out.
    pub fn words(&self, text: &str) -> Vec<Word> {
        let merged = merge(&self.morphs(text));
        let jmdict = self.jmdict.lock().unwrap_or_else(|e| e.into_inner());
        merged
            .iter()
            .filter(|w| !matches!(w.pos.as_str(), "助詞" | "助動詞" | "記号" | ""))
            .filter(|w| text.chars().skip(w.start).take(w.len).any(is_japanese))
            .map(|w| found(&jmdict, text, w))
            .filter(|w| w.jmdict_id.is_some())
            .collect()
    }

    // JMdict's entry for a word, by its spelling and, when known, its reading.
    pub fn lookup(&self, spelling: &str, reading: Option<&str>) -> Option<Entry> {
        self.jmdict.lock().unwrap_or_else(|e| e.into_inner()).lookup(spelling, reading)
    }

    pub fn jmdict_meta(&self, key: &str) -> Option<String> {
        self.jmdict.lock().unwrap_or_else(|e| e.into_inner()).meta(key)
    }
}

fn is_japanese(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30FF}' | '\u{3400}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}' | '\u{FF66}'..='\u{FF9F}')
}

fn found(jmdict: &Jmdict, text: &str, w: &Merged) -> Word {
    let surface: String = text.chars().skip(w.start).take(w.len).collect();
    let reading = to_hiragana(&w.reading);
    let entry = lookup(jmdict, w, &surface, &reading);
    word(w, &surface, &reading, entry.as_ref())
}

fn lookup(jmdict: &Jmdict, w: &Merged, surface: &str, reading: &str) -> Option<Entry> {
    let base = w.base.as_str();
    let hint = (base == surface && !reading.is_empty()).then_some(reading);
    jmdict
        .lookup_as(base, hint, jmdict_pos(&w.pos))
        // JMdict has 勉強 (a noun taking する), not 勉強する.
        .or_else(|| base.strip_suffix("する").filter(|n| !n.is_empty()).and_then(|n| jmdict.lookup_as(n, None, &["vs"])))
        .or_else(|| (base != surface).then(|| jmdict.lookup(surface, None)).flatten())
}

fn jmdict_pos(ipadic: &str) -> &'static [&'static str] {
    match ipadic {
        "名詞" => &["n", "pn", "adj-no", "adj-na", "vs"],
        "動詞" => &["v"],
        "形容詞" => &["adj-i", "adj-ix"],
        "副詞" => &["adv"],
        "助詞" => &["prt"],
        "助動詞" => &["aux", "cop"],
        "連体詞" => &["adj-pn"],
        "接続詞" => &["conj"],
        "感動詞" => &["int"],
        "接頭詞" => &["pref"],
        _ => &[],
    }
}

fn word(w: &Merged, surface: &str, reading: &str, entry: Option<&Entry>) -> Word {
    let mut out = Word { start: w.start, len: w.len, spelling: w.base.clone(), ..Word::default() };
    match entry {
        Some(e) => {
            out.spelling = e
                .kanji
                .iter()
                .find(|k| *k == &w.base)
                .or_else(|| e.kana.iter().find(|k| *k == &w.base))
                .or(e.kanji.first())
                .or(e.kana.first())
                .cloned()
                .unwrap_or_else(|| w.base.clone());
            let hint = if w.base == surface { reading } else { "" };
            out.reading = e.kana.iter().find(|k| *k == hint).or(e.kana.first()).cloned().unwrap_or_default();
            out.meanings = e.senses.clone();
            out.jmdict_id = Some(e.id);
            out.pos = e.pos.clone();
        }
        None => {
            out.reading = if reading.is_empty() && surface.chars().all(is_katakana) { to_hiragana(surface) } else { reading.to_owned() };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // With the dictionaries installed (RUBIYOMI_DICT: a folder holding ipadic/ and
    // jmdict.sqlite, as Rubiyomi unpacks them), the words found from memory are those found
    // from disk. Skipped without them.
    #[test]
    fn memory_and_disk_find_the_same_words() {
        let Some(dir) = std::env::var_os("RUBIYOMI_DICT").map(std::path::PathBuf::from) else { return };
        let ipadic = dir.join("ipadic");
        let jmdict = dir.join("jmdict.sqlite");
        let disk = Finder::open(&ipadic, &jmdict).unwrap();
        let bytes = std::fs::read(&jmdict).unwrap();
        let memory = Finder::from_bytes(|name| std::fs::read(ipadic.join(name)).ok(), &bytes).unwrap();
        // 芥川龍之介「羅生門」, public domain.
        let text = "ある日の暮方の事である。一人の下人が、羅生門の下で雨やみを待っていた。";
        let words = memory.words(text);
        assert_eq!(words, disk.words(text));
        let spelt: Vec<&str> = words.iter().map(|w| w.spelling.as_str()).collect();
        assert!(spelt.contains(&"下人") && spelt.contains(&"待つ"), "{spelt:?}");
        let wait = words.iter().find(|w| w.spelling == "待つ").unwrap();
        assert_eq!(text.chars().skip(wait.start).take(wait.len).collect::<String>(), "待っていた");
        assert!(!wait.meanings.is_empty());
    }
}
