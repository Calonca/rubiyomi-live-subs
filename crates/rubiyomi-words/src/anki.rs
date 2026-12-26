// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// What needs no Anki to work out: the search for the chosen deck and note type, the word in a
// note's field, and which fields take which role. The calls to AnkiConnect are the caller's.

mod fields;

pub use fields::plain;

use crate::cards::CardState;

// Grades as Anki takes them (ease 1 to 4).
pub const GRADES: [(&str, u8); 4] = [("Again", 1), ("Hard", 2), ("Good", 3), ("Easy", 4)];

// A note's state comes from these searches, each within the deck's: weakest first, so the
// strongest claim wins. A note in none of them is Known.
pub const STATE_SEARCHES: [(&str, CardState); 4] =
    [("is:new", CardState::New), ("is:due", CardState::Due), ("is:learn", CardState::Learning), ("is:suspended", CardState::Suspended)];

// The notes of this note type in this deck.
pub fn search(deck: &str, note_type: &str) -> String {
    format!("deck:\"{}\" note:\"{}\"", escape(deck), escape(note_type))
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

// The sentence for a new note, with the word in bold.
pub fn sentence_field(sentence: &str, spelling: &str) -> String {
    html_escape(sentence).replacen(&html_escape(spelling), &format!("<b>{}</b>", html_escape(spelling)), 1)
}

// Which field takes the word, reading, meaning and sentence, guessed from their names.
pub fn guess_roles(fields: &[String]) -> [String; 4] {
    let hints: [&[&str]; 4] = [
        &["word", "expression", "vocab", "term", "kanji", "単語", "語彙", "front"],
        &["reading", "kana", "furigana", "読み", "yomi"],
        &["meaning", "definition", "gloss", "english", "意味", "back"],
        &["sentence", "example", "context", "例文", "文"],
    ];
    let mut roles: [String; 4] = Default::default();
    for (role, words) in hints.iter().enumerate() {
        let free = |f: &&String| !roles.contains(f);
        let pick = words.iter().find_map(|w| fields.iter().filter(free).find(|f| f.to_lowercase().contains(w))).cloned();
        if let Some(f) = pick {
            roles[role] = f;
        }
    }
    if roles[0].is_empty()
        && let Some(f) = fields.iter().find(|f| !roles.contains(f))
    {
        roles[0] = f.clone();
    }
    roles
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_follow_the_field_names_and_never_share_a_field() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(guess_roles(&names(&["Front", "Back"])), ["Front", "", "Back", ""].map(String::from));
        let jpdb = names(&["Expression", "Reading", "Meaning", "Sentence"]);
        assert_eq!(guess_roles(&jpdb), ["Expression", "Reading", "Meaning", "Sentence"].map(String::from));
        assert_eq!(guess_roles(&names(&["Notes", "Extra"]))[0], "Notes", "something holds the word");
    }

    #[test]
    fn searches_and_sentences() {
        assert_eq!(search("日本語", "Vo\"cab"), "deck:\"日本語\" note:\"Vo\\\"cab\"");
        assert_eq!(sentence_field("猫<が>いた", "猫"), "<b>猫</b>&lt;が&gt;いた");
    }
}
