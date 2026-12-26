// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! rubiyomi-words in the browser. What rubiyomi-words counts in chars this counts in UTF-16
//! units, as JavaScript strings do; values cross as JSON.

use std::io::Read;

use rubiyomi_words::finder::IPADIC_FILES;
use rubiyomi_words::{CardState, Finder, Word, anki, jpdb};
use serde::Serialize;
use wasm_bindgen::prelude::*;

#[derive(Serialize)]
struct JsWord<'a> {
    start: usize,
    len: usize,
    spelling: &'a str,
    reading: &'a str,
    meanings: &'a [String],
    pos: &'a [String],
    jmdict_id: Option<u32>,
}

// UTF-16 offset of each char boundary of `text`, the end included.
fn utf16_at(text: &str) -> Vec<usize> {
    let mut out = Vec::with_capacity(text.len() + 1);
    let mut at = 0;
    out.push(0);
    for c in text.chars() {
        at += c.len_utf16();
        out.push(at);
    }
    out
}

fn js_words(text: &str, words: &[Word]) -> Vec<serde_json::Value> {
    let at = utf16_at(text);
    let last = at.len() - 1;
    words
        .iter()
        .map(|w| {
            let start = at[w.start.min(last)];
            let end = at[(w.start + w.len).min(last)];
            serde_json::to_value(JsWord {
                start,
                len: end - start,
                spelling: &w.spelling,
                reading: &w.reading,
                meanings: &w.meanings,
                pos: &w.pos,
                jmdict_id: w.jmdict_id,
            })
            .unwrap_or_default()
        })
        .collect()
}

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen]
pub struct Words {
    finder: Finder,
}

#[wasm_bindgen]
impl Words {
    /// `ipadic` is an object of the IPADIC files' bytes by name (`ipadicFiles()`), `jmdict`
    /// the bytes of jmdict.sqlite.
    #[wasm_bindgen(constructor)]
    pub fn new(ipadic: &js_sys::Object, jmdict: &[u8]) -> Result<Words, JsError> {
        let get = |name: &str| {
            let v = js_sys::Reflect::get(ipadic, &JsValue::from_str(name)).ok()?;
            v.dyn_into::<js_sys::Uint8Array>().ok().map(|a| a.to_vec())
        };
        Ok(Words { finder: Finder::from_bytes(get, jmdict).map_err(err)? })
    }

    /// The words of each text (a JSON array of strings), as JSON: one array of words per text.
    pub fn words(&self, texts_json: &str) -> Result<String, JsError> {
        let texts: Vec<String> = serde_json::from_str(texts_json).map_err(err)?;
        let out: Vec<Vec<serde_json::Value>> = texts.iter().map(|t| js_words(t, &self.finder.words(t))).collect();
        serde_json::to_string(&out).map_err(err)
    }

    /// The word over UTF-16 offset `at` of `text`, particles included, as JSON or "null".
    #[wasm_bindgen(js_name = wordAt)]
    pub fn word_at(&self, text: &str, at: usize) -> Result<String, JsError> {
        let units = utf16_at(text);
        let char_at = units.iter().rposition(|&u| u <= at).unwrap_or(0);
        let found = self.finder.word_at(text, char_at);
        serde_json::to_string(&found.map(|w| js_words(text, &[w]).remove(0))).map_err(err)
    }

    /// JMdict's entry for a spelling (and reading, when not empty), as JSON or "null".
    pub fn lookup(&self, spelling: &str, reading: &str) -> Result<String, JsError> {
        let e = self.finder.lookup(spelling, (!reading.is_empty()).then_some(reading));
        let json = e.map(|e| serde_json::json!({ "id": e.id, "kanji": e.kanji, "kana": e.kana, "pos": e.pos, "senses": e.senses, "common": e.common }));
        serde_json::to_string(&json).map_err(err)
    }

    /// The dictionary's version, source and licence, as JSON.
    pub fn about(&self) -> String {
        let m = |k: &str| self.finder.jmdict_meta(k).unwrap_or_default();
        serde_json::json!({ "version": m("version"), "date": m("date"), "source": m("source"), "licence": m("licence") }).to_string()
    }
}

/// The names of the files IPADIC is made of.
#[wasm_bindgen(js_name = ipadicFiles)]
pub fn ipadic_files() -> Vec<String> {
    IPADIC_FILES.iter().map(|s| s.to_string()).collect()
}

/// Unpacks an .xz file.
#[wasm_bindgen(js_name = unxz)]
pub fn unxz(data: &[u8]) -> Result<Vec<u8>, JsError> {
    let mut out = Vec::with_capacity(data.len() * 4);
    lzma_rs::xz_decompress(&mut std::io::BufReader::new(data), &mut out).map_err(|e| err(format!("{e:?}")))?;
    Ok(out)
}

/// The regular files of a .tar, as an object of bytes by file name (folders dropped).
#[wasm_bindgen(js_name = untar)]
pub fn untar(data: &[u8]) -> Result<js_sys::Object, JsError> {
    let out = js_sys::Object::new();
    let mut archive = tar::Archive::new(data);
    for entry in archive.entries().map_err(err)? {
        let mut entry = entry.map_err(err)?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path().map_err(err)?.into_owned();
        let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_owned) else { continue };
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).map_err(err)?;
        js_sys::Reflect::set(&out, &JsValue::from_str(&name), &js_sys::Uint8Array::from(&bytes[..])).map_err(|_| err("untar"))?;
    }
    Ok(out)
}

/// The body of jpdb.io's "parse" call for these texts (JSON array of strings).
#[wasm_bindgen(js_name = jpdbParseWordsRequest)]
pub fn jpdb_parse_words_request(texts_json: &str) -> Result<String, JsError> {
    let texts: Vec<String> = serde_json::from_str(texts_json).map_err(err)?;
    Ok(jpdb::parse_words_request(&texts).to_string())
}

/// jpdb.io's answer to that call, as the same words `Words.words` gives.
#[wasm_bindgen(js_name = jpdbParseWordsAnswer)]
pub fn jpdb_parse_words_answer(texts_json: &str, answer_json: &str) -> Result<String, JsError> {
    let texts: Vec<String> = serde_json::from_str(texts_json).map_err(err)?;
    let answer: serde_json::Value = serde_json::from_str(answer_json).map_err(err)?;
    let words = jpdb::parse_words_answer(&answer);
    let out: Vec<Vec<serde_json::Value>> = texts.iter().enumerate().map(|(i, t)| js_words(t, words.get(i).map_or(&[][..], |w| w))).collect();
    serde_json::to_string(&out).map_err(err)
}

/// The one state to show of jpdb.io's states for a card (JSON array of names).
#[wasm_bindgen(js_name = primaryState)]
pub fn primary_state(states_json: &str) -> String {
    let states: Vec<String> = serde_json::from_str(states_json).unwrap_or_default();
    let states: Vec<CardState> = states.iter().map(|s| CardState::from_wire(s)).collect();
    if states.is_empty() { CardState::NotInDeck } else { CardState::primary_of(&states) }.wire().to_owned()
}

/// What an Anki field holds, as a word: no HTML, no furigana, no spaces.
#[wasm_bindgen(js_name = ankiPlain)]
pub fn anki_plain(field: &str) -> String {
    anki::plain(field)
}

/// The search for a deck's notes of a note type.
#[wasm_bindgen(js_name = ankiSearch)]
pub fn anki_search(deck: &str, note_type: &str) -> String {
    anki::search(deck, note_type)
}

/// The sentence for a new Anki note, the word in bold.
#[wasm_bindgen(js_name = ankiSentence)]
pub fn anki_sentence(sentence: &str, spelling: &str) -> String {
    anki::sentence_field(sentence, spelling)
}

/// Which fields (JSON array) take the word, reading, meaning and sentence.
#[wasm_bindgen(js_name = ankiGuessRoles)]
pub fn anki_guess_roles(fields_json: &str) -> Result<Vec<String>, JsError> {
    let fields: Vec<String> = serde_json::from_str(fields_json).map_err(err)?;
    Ok(anki::guess_roles(&fields).to_vec())
}
