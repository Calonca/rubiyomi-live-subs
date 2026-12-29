// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! The word finder (word-parser) and the helpers of the flashcard services (rubiyomi-words) in the
//! browser. Places are in UTF-16 units, as in JavaScript strings; values cross as JSON.

use rubiyomi_words::{CardState, anki};
use serde::Serialize;
use wasm_bindgen::prelude::*;

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

#[derive(Serialize)]
struct JsWord<'a> {
    start: usize,
    len: usize,
    spelling: String,
    reading: String,
    meanings: Vec<&'a str>,
    pos: Vec<&'static str>,
    jmdict_id: Option<u32>,
    inflection: &'a [String],
}

#[wasm_bindgen]
pub struct Words {
    parser: word_parser::Parser,
}

#[wasm_bindgen]
impl Words {
    /// `pack` is the bytes of words.pack; taken over, not copied.
    #[wasm_bindgen(constructor)]
    pub fn new(pack: Vec<u8>) -> Result<Words, JsError> {
        let pack = word_parser::pack::Pack::load(pack).map_err(err)?;
        Ok(Words { parser: word_parser::Parser::new(pack).map_err(err)? })
    }

    fn js(&self, w: &word_parser::Word) -> serde_json::Value {
        let card = self.parser.card(w);
        let (spelling, reading) = card.map_or_else(|| (w.lemma.clone(), w.lemma_reading.clone()), |c| (c.spelling, c.reading));
        serde_json::to_value(JsWord {
            start: w.start,
            len: w.end - w.start,
            spelling,
            reading,
            meanings: w.entry.map(|e| self.parser.pack.gloss(e).lines().collect()).unwrap_or_default(),
            pos: w.entry.map(|e| word_parser::pos::names(self.parser.pack.pos(e)).collect()).unwrap_or_default(),
            jmdict_id: w.seq,
            inflection: &w.inflection,
        })
        .unwrap_or_default()
    }

    /// The words of each text (a JSON array of strings) that the dictionary has, particles and
    /// endings included, as JSON.
    pub fn words(&self, texts_json: &str) -> Result<String, JsError> {
        let texts: Vec<String> = serde_json::from_str(texts_json).map_err(err)?;
        let out: Vec<Vec<serde_json::Value>> =
            texts.iter().map(|t| self.parser.words(t).iter().filter(|w| w.is_listed()).map(|w| self.js(w)).collect()).collect();
        serde_json::to_string(&out).map_err(err)
    }
}

/// Unpacks an .xz file.
#[wasm_bindgen(js_name = unxz)]
pub fn unxz(data: &[u8]) -> Result<Vec<u8>, JsError> {
    let mut out = Vec::with_capacity(data.len() * 4);
    lzma_rs::xz_decompress(&mut std::io::BufReader::new(data), &mut out).map_err(|e| err(format!("{e:?}")))?;
    Ok(out)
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
