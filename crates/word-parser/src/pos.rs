// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// JMdict's parts of speech as bits, and the groups the parser asks about.

pub const NAMES: [&str; 49] = [
    "n", "pn", "num", "ctr", "adj-i", "adj-ix", "adj-na", "adj-no", "adj-pn", "adj-t", "adj-f", "adv", "adv-to", "aux", "aux-v", "aux-adj",
    "conj", "cop", "exp", "int", "pref", "suf", "n-pref", "n-suf", "prt", "unc", "v1", "v1-s", "v5aru", "v5b", "v5g", "v5k", "v5k-s", "v5m",
    "v5n", "v5r", "v5r-i", "v5s", "v5t", "v5u", "v5u-s", "vk", "vs", "vs-i", "vs-s", "vz", "old", "vt", "vi",
];

const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut i = 0;
    while i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1;
    }
    i == a.len() && i == b.len()
}

// The bits of the names in a list such as &["n", "pn"]; a wrong name does not compile.
pub const fn bits(names: &[&str]) -> u64 {
    let (mut out, mut i) = (0, 0);
    while i < names.len() {
        let mut j = 0;
        while !same(NAMES[j], names[i]) {
            j += 1;
        }
        out |= 1 << j;
        i += 1;
    }
    out
}

pub const NOUN: u64 = bits(&["n", "pn", "num", "adj-na", "adj-no", "adj-t", "adj-f", "n-pref", "n-suf", "vs", "ctr"]);
pub const VERB: u64 = bits(&[
    "v1", "v1-s", "v5aru", "v5b", "v5g", "v5k", "v5k-s", "v5m", "v5n", "v5r", "v5r-i", "v5s", "v5t", "v5u", "v5u-s", "vk", "vs-i", "vs-s", "vz",
]);
pub const ADJ: u64 = bits(&["adj-i", "adj-ix"]);
pub const AUX: u64 = bits(&["aux", "aux-v", "aux-adj", "cop"]);
pub const PRT: u64 = bits(&["prt"]);
pub const COP: u64 = bits(&["cop"]);
pub const CTR: u64 = bits(&["ctr"]);
pub const EXP: u64 = bits(&["exp"]);
pub const CONJ: u64 = bits(&["conj"]);
pub const INT: u64 = bits(&["int"]);
pub const ADV: u64 = bits(&["adv", "adv-to"]);
pub const RENTAI: u64 = bits(&["adj-pn", "adj-f"]);
pub const PREF: u64 = bits(&["pref", "n-pref"]);
pub const SUF: u64 = bits(&["suf", "n-suf"]);
pub const VS: u64 = bits(&["vs"]);

pub fn names(p: u64) -> impl Iterator<Item = &'static str> {
    NAMES.iter().enumerate().filter(move |(i, _)| p >> i & 1 == 1).map(|x| *x.1).filter(|n| *n != "old")
}

// What SudachiDict calls a morpheme, as far as the parser cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Class {
    Noun,
    SuruNoun,
    Pronoun,
    Number,
    Counter,
    Place,
    Surname,
    GivenName,
    OtherName,
    Verb,
    HelperVerb,
    Adjective,
    NaAdjective,
    Adverb,
    Adnominal,
    Conjunction,
    Interjection,
    Filler,
    Prefix,
    NounSuffix,
    VerbSuffix,
    AdjectiveSuffix,
    NaSuffix,
    CaseParticle,
    TopicParticle,
    AdverbialParticle,
    JoiningParticle,
    FinalParticle,
    NominalParticle,
    Auxiliary,
    Copula,
    AuxiliaryStem,
    Symbol,
    Space,
}

impl Class {
    pub fn from(b: u8) -> Class {
        use Class::*;
        const ALL: [Class; 34] = [
            Noun, SuruNoun, Pronoun, Number, Counter, Place, Surname, GivenName, OtherName, Verb, HelperVerb, Adjective, NaAdjective, Adverb,
            Adnominal, Conjunction, Interjection, Filler, Prefix, NounSuffix, VerbSuffix, AdjectiveSuffix, NaSuffix, CaseParticle,
            TopicParticle, AdverbialParticle, JoiningParticle, FinalParticle, NominalParticle, Auxiliary, Copula, AuxiliaryStem, Symbol, Space,
        ];
        ALL.get(b as usize).copied().unwrap_or(Symbol)
    }

    pub fn is_name(self) -> bool {
        matches!(self, Class::Place | Class::Surname | Class::GivenName | Class::OtherName)
    }

    pub fn is_particle(self) -> bool {
        self as u8 >= Class::CaseParticle as u8 && self as u8 <= Class::NominalParticle as u8
    }

    // Particles, endings and marks: what carries grammar and not a thing.
    pub fn is_grammar(self) -> bool {
        self as u8 >= Class::CaseParticle as u8 && self as u8 <= Class::AuxiliaryStem as u8
    }

    // The JMdict parts of speech a word that begins with this morpheme may have.
    pub fn fits(self) -> u64 {
        use Class::*;
        match self {
            Noun | SuruNoun => NOUN | ADV | SUF | EXP | PREF,
            Pronoun => bits(&["pn", "n", "adv", "int"]) | RENTAI | EXP,
            Number => bits(&["num", "n", "ctr", "adv", "pref"]) | EXP,
            Counter => bits(&["ctr", "suf", "n-suf", "n"]) | EXP,
            Place | Surname | GivenName | OtherName => bits(&["n"]),
            Verb => VERB | EXP,
            HelperVerb => VERB | EXP | bits(&["aux-v", "aux"]),
            Adjective => ADJ | EXP | bits(&["aux-adj"]),
            NaAdjective => bits(&["adj-na", "adj-no", "adj-t", "adv", "n", "adj-f", "adv-to", "exp"]),
            Adverb => ADV | EXP | bits(&["n", "adj-na", "adj-no", "conj"]),
            Adnominal => RENTAI | EXP,
            Conjunction => CONJ | EXP | bits(&["adv"]),
            Interjection | Filler => INT | EXP,
            Prefix => PREF | EXP | bits(&["n"]),
            NounSuffix => SUF | CTR | bits(&["n"]),
            VerbSuffix => bits(&["suf", "aux-v"]) | VERB,
            AdjectiveSuffix => bits(&["suf", "aux-adj"]) | ADJ,
            NaSuffix => bits(&["suf", "adj-na", "aux"]),
            CaseParticle | TopicParticle | AdverbialParticle | JoiningParticle | FinalParticle | NominalParticle => PRT | CONJ | EXP,
            Auxiliary => AUX | EXP | bits(&["adj-i", "suf"]),
            Copula => COP | EXP | CONJ | bits(&["aux", "aux-v", "prt"]),
            AuxiliaryStem => bits(&["aux", "adj-na", "suf", "n", "exp"]),
            Symbol | Space => 0,
        }
    }
}
