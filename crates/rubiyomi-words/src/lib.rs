// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! Rubiyomi's flashcard services: the states of the words' cards (Anki or jpdb.io) that colour
//! them, Anki's notes and jpdb.io's requests and answers.
//!
//! No input or output of its own: the caller does the network calls, so it builds for desktop,
//! Android and the browser (wasm32) alike. The words themselves are found by word-parser of rubiyomi-core.

pub mod anki;
pub mod cards;
pub mod jpdb;

pub use cards::{CardState, JpdbIds, Word};
