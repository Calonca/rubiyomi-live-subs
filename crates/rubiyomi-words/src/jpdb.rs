// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// jpdb.io's API without the network: the bodies to send and what its answers mean. The caller
// posts each body to BASE + path with `Authorization: Bearer <key>`, one call at a time and
// MINIMUM_GAP_MS apart, as jpdb.io asks.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::cards::{CardState, JpdbIds, Word};

pub const BASE: &str = "https://jpdb.io/api/v1/";
pub const MINIMUM_GAP_MS: u64 = 250;
// Cards asked for in one lookup-vocabulary call.
pub const LOOKUP_CHUNK: usize = 200;

// The grades, as their buttons read and as jpdb.io takes them.
pub const GRADES: [(&str, &str); 5] = [("Nothing", "nothing"), ("Something", "something"), ("Hard", "hard"), ("Okay", "okay"), ("Easy", "easy")];

// Lists that are not real decks but are added to as one.
pub const NEVER_FORGET: &str = "never-forget";
pub const BLACKLIST: &str = "blacklist";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Deck {
    pub id: String,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vocabulary {
    pub ids: JpdbIds,
    pub spelling: String,
    pub reading: String,
    pub states: Vec<CardState>,
}

// jpdb.io's vocabulary ids are JMdict's.
pub fn vocabulary_url(word: &Word) -> Option<String> {
    let spelling: String = word
        .spelling
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') { (b as char).to_string() } else { format!("%{b:02X}") }
        })
        .collect();
    Some(format!("https://jpdb.io/vocabulary/{}/{spelling}", word.jmdict_id?))
}

// What an answer other than 200 (or a second 429) means, for the user.
pub fn error_message(status: u16, body: &str) -> String {
    let json: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let code = json.get("error").and_then(Value::as_str).unwrap_or("");
    if matches!(status, 401 | 403) || code == "bad_key" {
        return "jpdb.io refused the API key".into();
    }
    if status == 429 {
        return "jpdb.io asked to slow down".into();
    }
    let message = json.get("error_message").and_then(Value::as_str).filter(|m| !m.is_empty()).unwrap_or(if code.is_empty() {
        "the request failed"
    } else {
        code
    });
    format!("jpdb.io: {message}")
}

// path "parse": the cards of a sentence's words, to find a word's ids.
pub fn parse_request(text: &str) -> Value {
    json!({
        "text": text,
        "token_fields": ["vocabulary_index"],
        "vocabulary_fields": ["vid", "sid", "spelling", "reading", "card_state"],
    })
}

pub fn parse_answer(json: &Value) -> Vec<Vocabulary> {
    rows(json, "vocabulary")
        .iter()
        .filter_map(|r| {
            Some(Vocabulary {
                ids: JpdbIds { vid: r.first()?.as_u64()?, sid: r.get(1)?.as_u64()? },
                spelling: text_at(r, 2),
                reading: text_at(r, 3),
                states: states(r.get(4)),
            })
        })
        .collect()
}

// The ids of `word` among a sentence's cards: by JMdict id, then spelling, then reading.
pub fn find_ids(word: &Word, found: &[Vocabulary]) -> Option<JpdbIds> {
    let by_id = word.jmdict_id.and_then(|id| found.iter().find(|v| v.ids.vid == id as u64));
    by_id
        .or_else(|| found.iter().find(|v| v.spelling == word.spelling))
        .or_else(|| found.iter().find(|v| !word.reading.is_empty() && v.reading == word.reading))
        .map(|v| v.ids)
}

// path "lookup-vocabulary", at most LOOKUP_CHUNK at a time.
pub fn lookup_request(list: &[JpdbIds]) -> Value {
    let pairs: Vec<[u64; 2]> = list.iter().map(|i| [i.vid, i.sid]).collect();
    json!({ "list": pairs, "fields": ["spelling", "reading", "card_state"] })
}

pub fn lookup_answer(list: &[JpdbIds], json: &Value) -> Vec<Option<Vocabulary>> {
    let rows = json.get("vocabulary_info").and_then(Value::as_array).cloned().unwrap_or_default();
    list.iter()
        .enumerate()
        .map(|(i, ids)| {
            let row = rows.get(i).and_then(Value::as_array);
            row.map(|r| Vocabulary { ids: *ids, spelling: text_at(r, 0), reading: text_at(r, 1), states: states(r.get(2)) })
        })
        .collect()
}

// path "review".
pub fn review_request(ids: JpdbIds, grade: &str) -> Value {
    json!({ "vid": ids.vid, "sid": ids.sid, "grade": grade })
}

// path "deck/add-vocabulary"; `deck` may also be NEVER_FORGET or BLACKLIST.
pub fn add_request(deck: &str, ids: JpdbIds) -> Value {
    json!({ "id": deck_id(deck), "vocabulary": [[ids.vid, ids.sid]], "occurences": [1] })
}

// path "set-card-sentence".
pub fn sentence_request(ids: JpdbIds, sentence: &str) -> Value {
    json!({ "vid": ids.vid, "sid": ids.sid, "sentence": sentence })
}

// path "list-user-decks".
pub fn decks_request() -> Value {
    json!({ "fields": ["id", "name"] })
}

pub fn decks_answer(json: &Value) -> Vec<Deck> {
    rows(json, "decks").iter().filter(|r| r.len() >= 2).map(|r| Deck { id: plain(&r[0]), name: plain(&r[1]) }).collect()
}

// path "deck/list-vocabulary".
pub fn deck_vocabulary_request(deck: &str) -> Value {
    json!({ "id": deck_id(deck), "fetch_occurences": false })
}

pub fn deck_vocabulary_answer(json: &Value) -> Vec<JpdbIds> {
    rows(json, "vocabulary").iter().filter_map(|r| Some(JpdbIds { vid: r.first()?.as_u64()?, sid: r.get(1)?.as_u64()? })).collect()
}

fn deck_id(deck: &str) -> Value {
    deck.trim().parse::<u64>().map(Value::from).unwrap_or_else(|_| Value::from(deck.trim()))
}

fn rows(json: &Value, key: &str) -> Vec<Vec<Value>> {
    json.get(key).and_then(Value::as_array).map(|l| l.iter().filter_map(|r| r.as_array().cloned()).collect()).unwrap_or_default()
}

fn text_at(row: &[Value], i: usize) -> String {
    row.get(i).and_then(Value::as_str).unwrap_or_default().to_owned()
}

fn plain(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn states(v: Option<&Value>) -> Vec<CardState> {
    v.and_then(Value::as_array).map(|l| l.iter().filter_map(Value::as_str).map(CardState::from_wire).collect()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_found_by_jmdict_id_then_spelling() {
        let found = parse_answer(&json!({ "vocabulary": [[300, 9, "犬", "いぬ", ["not-in-deck"]], [100, 7, "猫", "ねこ", ["learning"]]] }));
        let cat = Word { spelling: "猫".into(), jmdict_id: Some(100), ..Word::default() };
        assert_eq!(find_ids(&cat, &found), Some(JpdbIds { vid: 100, sid: 7 }));
        let dog = Word { spelling: "犬".into(), jmdict_id: Some(1), ..Word::default() };
        assert_eq!(find_ids(&dog, &found), Some(JpdbIds { vid: 300, sid: 9 }));
        assert_eq!(CardState::primary_of(&found[1].states), CardState::Learning);
        assert_eq!(add_request("5", JpdbIds { vid: 1, sid: 2 })["id"], 5);
        assert_eq!(error_message(403, ""), "jpdb.io refused the API key");
    }
}
