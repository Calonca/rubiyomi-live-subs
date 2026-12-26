// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! Rubiyomi's words: finding the words of Japanese text offline (IPADIC through lindera,
//! JMdict for meanings), reading jpdb.io's parse of it as the same words, and the states of
//! the words' flashcards (Anki or jpdb.io) that colour them.
//!
//! No input or output of its own: the caller hands it the dictionaries' bytes or paths and
//! does the network calls, so it builds for desktop, Android and the browser (wasm32) alike.

pub mod anki;
pub mod cards;
pub mod finder;
pub mod jmdict;
pub mod jpdb;
pub mod kana;
pub mod merge;

pub use cards::{CardState, JpdbIds, WordKey};
pub use finder::{Finder, Word};
