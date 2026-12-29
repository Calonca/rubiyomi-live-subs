// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

//! Finds the words of Japanese text as a learner looks them up: where each is, its dictionary
//! form, how it is read here, how it is inflected and which JMdict entry it is.
//!
//! No input or output of its own: the caller gives it the bytes of the dictionary that
//! `build-words` makes. docs/word-parser.md explains how it works.

pub mod deconjugate;
pub mod kana;
pub mod morph;
pub mod normal;
pub mod numbers;
pub mod pack;
pub mod pos;
pub mod words;

pub use words::{Kind, Parser, Word};
