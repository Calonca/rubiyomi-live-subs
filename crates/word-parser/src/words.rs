// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// Chooses the words. Candidates come from the dictionary: every stretch of the text that is a
// JMdict form, or that the deconjugation rules take back to one. Each costs what its place in
// the best morpheme cut says (morph.rs), plus a little per word, less for usual words. The
// cheapest row of words wins, so a doubtful cut in one place is settled by the whole line.

use crate::deconjugate::{Form, Rules};
use crate::kana::{fold, fold_all, is_kana, is_kanji, text, units};
use crate::morph::{FAR, Lattice, Node};
use crate::normal::{Normal, normal};
use crate::numbers;
use crate::pack::{ENTRY_KANA, ENTRY_OLD, Pack, REF_FOLDED, REF_KANJI, REF_RARE};
use crate::pos::{self, Class};

const NA: u16 = 0x306A;
const SURU: [u16; 2] = [0x3059, 0x308B];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Word,
    Particle,
    Name,
    Number,
    // Japanese, but in no dictionary.
    Unknown,
    // The first sound said twice (わ、わたし).
    Stutter,
    // Punctuation, spaces, Latin letters.
    Other,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Word => "word",
            Kind::Particle => "particle",
            Kind::Name => "name",
            Kind::Number => "number",
            Kind::Unknown => "unknown",
            Kind::Stutter => "stutter",
            Kind::Other => "other",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Word {
    // In UTF-16 units of the text.
    pub start: usize,
    pub end: usize,
    pub kind: Kind,
    // The dictionary form, spelt as in the text where the dictionary has that spelling.
    pub lemma: String,
    // The lemma is a noun of the dictionary with する (勉強する).
    pub suru: bool,
    pub lemma_reading: String,
    // How the word is read as it stands here, in hiragana.
    pub reading: String,
    // From the dictionary form outwards: causative, passive, negative, past.
    pub inflection: Vec<String>,
    // For `Pack`'s questions about entries, and JMdict's own number.
    pub entry: Option<u32>,
    pub seq: Option<u32>,
    // Other entries that could be meant, the likeliest first.
    pub others: Vec<u32>,
}

// The costs, in the units of SudachiDict's morphemes. Chosen on the tuning data only.
#[derive(Clone, Debug)]
pub struct Costs {
    pub word: i32,
    pub misfit: i32,
    pub prior: i32,
    pub kana: i32,
    pub rare: i32,
    pub old: i32,
    pub folded: i32,
    pub reading: i32,
    pub no_entry: i32,
    pub grammar_join: i32,
    pub undone: i32,
    pub short: i32,
    pub glued: i32,
    pub rank: i32,
    pub apart: i32,
    pub trailing: i32,
}

impl Default for Costs {
    fn default() -> Self {
        Costs {
            word: 5500,
            misfit: 2300,
            prior: 30,
            kana: 900,
            rare: 800,
            old: 1600,
            folded: 500,
            reading: 2000,
            no_entry: 12000,
            grammar_join: 1000,
            undone: 600,
            short: 500,
            glued: 3000,
            rank: 500,
            apart: 800,
            trailing: 2500,
        }
    }
}

pub struct Parser {
    pub pack: Pack,
    pub costs: Costs,
    rules: Rules,
}

#[derive(Clone, Debug)]
enum What {
    // An entry, by a form of its own or one of `forms`.
    Entry { entry: u32, form: Option<(usize, usize)>, suru: bool },
    Node(usize),
    Number(numbers::Counted),
    Stutter,
}

#[derive(Clone, Debug)]
struct Edge {
    end: usize,
    cost: i32,
    what: What,
}

// Cuts that make a text's best morpheme cost worse than this are not looked at.
const REACH: i32 = 9000;
const LONGEST: usize = 24;

// Steps a learner sees as a word of their own, or that hold for hardly any real text.
const NOT_JOINED: [&str; 4] = ["imperative negative", "about to", "as if to", "imperative (ksb)"];

// How very common words are read in speech where the lexicon prefers the formal reading.
const USUAL: [(&str, &str); 14] = [
    ("私", "わたし"),
    ("私たち", "わたしたち"),
    ("私達", "わたしたち"),
    ("明日", "あした"),
    ("昨日", "きのう"),
    ("今日", "きょう"),
    ("今朝", "けさ"),
    ("日本", "にほん"),
    ("何時", "なんじ"),
    ("他", "ほか"),
    ("家", "いえ"),
    ("側", "がわ"),
    ("良い", "いい"),
    ("一日", "いちにち"),
];

// The usual reading of `s` before the letter `next`, if one is known.
fn usual(s: &[u16], next: Option<u16>) -> Option<Vec<u16>> {
    let is = |w: &str| s.iter().copied().eq(w.encode_utf16());
    if is("何") {
        // なん before the sounds of t, d and n, as in 何だ, 何の, 何て.
        let n = next.and_then(|c| char::from_u32(fold(c) as u32)).is_some_and(|c| "だでとどなのにて".contains(c));
        return Some(units(if n { "なん" } else { "なに" }));
    }
    USUAL.iter().find(|u| is(u.0)).map(|u| units(u.1))
}

// The rules' names for their steps as a learner's grammar calls them. Names in brackets are
// steps on the way and count only at the end of the word.
fn plain_names(chain: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, name) in chain.iter().enumerate() {
        let last = i + 1 == chain.len();
        let plain = match *name {
            "(te)" if last => "て form",
            "(masu stem)" if last => "stem",
            "(adverbial stem)" if last => "adverb",
            "(stem)" if last => "stem",
            "" => continue,
            n if n.starts_with('(') => continue,
            "teiru" | "teru" => "ている",
            "teoru" | "toru" => "ておる",
            "honorific teiru" => "ていらっしゃる",
            "tearu" => "てある",
            "teiku" | "teku" => "ていく",
            "tekuru" => "てくる",
            "for now" | "toku (for now)" => "ておく",
            "finish/completely/end up" => "てしまう",
            "statement/request" => "てくれる",
            "get someone do" => "てもらう",
            "do for someone" => "てあげる",
            "try doing" => "てみる",
            "topic/condition" => "ては",
            "tari" => "たり",
            "garu" => "がる",
            // 食べさせられる is all but always passive.
            "passive/potential/honorific" | "passive/potential" if out.iter().any(|n| n == "causative") => "passive",
            "passive/potential/honorific" | "passive/potential" => "passive or potential",
            "short causative" => "causative",
            "provisional conditional" => "if",
            "conditional" | "formal conditional" => "if, when",
            "polite request" => "please",
            "seemingness" | "seeming" => "looks like",
            "excess" => "too much",
            "want" => "want to",
            "easy" => "easy to",
            "difficult" => "hard to",
            "contracted" | "slurred" | "casual" | "rough casual" | "ksb" => "casual",
            "slurred negative" => "negative",
            n => n,
        };
        if out.last().is_none_or(|l| l != plain) {
            out.push(plain.to_owned());
        }
    }
    out
}

struct Line<'a> {
    p: &'a Parser,
    n: Normal,
    l: Lattice,
    folded: Vec<u16>,
    // The forms the text up to each place can be taken back to.
    forms: Vec<Vec<Form>>,
    // Whether the best cut has a boundary at each place, and which of its nodes begins there.
    on_path: Vec<bool>,
    path_at: Vec<Option<usize>>,
}

// A word as a dictionary's page and a flashcard name it.
pub struct Card {
    pub spelling: String,
    pub reading: String,
    pub seq: u32,
}

impl Word {
    // Whether there is something to show for it: particles and endings too, as they are in the
    // dictionary. No mark, no name, and nothing else without an entry.
    pub fn is_listed(&self) -> bool {
        self.kind != Kind::Other && self.entry.is_some()
    }
}

impl Parser {
    // The headword of a word's entry, spelt as in the text where the entry has that spelling;
    // None for a word without an entry.
    pub fn card(&self, w: &Word) -> Option<Card> {
        let entry = w.entry?;
        let strip = |s: &str| units(if w.suru { s.strip_suffix("する").unwrap_or(s) } else { s });
        let (lemma, reading) = (strip(&w.lemma), strip(&w.lemma_reading));
        let kana: Vec<Vec<u16>> = self.pack.kana(entry).map(|k| k.0).collect();
        let kanji: Vec<Vec<u16>> = self.pack.kanji(entry).collect();
        let spelling = kanji.iter().chain(&kana).find(|k| **k == lemma).or(kanji.first()).or(kana.first())?;
        let read = kana.iter().find(|k| fold_all(k) == fold_all(&reading)).or(kana.first())?;
        Some(Card { spelling: text(spelling), reading: text(read), seq: self.pack.seq(entry) })
    }

    pub fn new(pack: Pack) -> Result<Parser, String> {
        let rules = Rules::load(pack.rules()).ok_or("The word parser's rules can't be read")?;
        Ok(Parser { pack, costs: Costs::default(), rules })
    }

    pub fn words(&self, s: &str) -> Vec<Word> {
        let units: Vec<u16> = s.encode_utf16().collect();
        let mut out = Vec::new();
        // Line by line: a morpheme never reaches across.
        let mut start = 0;
        for line in units.split(|&c| c == '\n' as u16) {
            // Very long lines in pieces, cut after a full stop where there is one.
            let mut rest = line;
            while !rest.is_empty() {
                let cut = if rest.len() <= 400 {
                    rest.len()
                } else {
                    rest[..400].iter().rposition(|&c| c == 0x3002 || c == 0x3001 || c == 0x300D).map_or(400, |i| i + 1)
                };
                self.line(&rest[..cut], start, &mut out);
                start += cut;
                rest = &rest[cut..];
            }
            start += 1;
        }
        out
    }

    fn line(&self, s: &[u16], offset: usize, out: &mut Vec<Word>) {
        let (n, l) = normal(&self.pack, s);
        let len = n.text.len();
        if len == 0 {
            return;
        }
        let reachable = |i: usize| l.boundary[i] < REACH;
        let forms = (0..=len)
            .map(|j| if j > 0 && reachable(j) && is_kana(n.text[j - 1]) { self.rules.undo(&n.text[j.saturating_sub(LONGEST)..j]) } else { Vec::new() })
            .collect();
        let mut on_path = vec![false; len + 1];
        let mut path_at = vec![None; len + 1];
        on_path[len] = true;
        for &k in &l.path {
            on_path[l.nodes[k as usize].start as usize] = true;
            path_at[l.nodes[k as usize].start as usize] = Some(k as usize);
        }
        let line = Line { p: self, folded: fold_all(&n.text), forms, on_path, path_at, n, l };
        line.choose(offset, out);
    }
}

impl Line<'_> {
    fn choose(&self, offset: usize, out: &mut Vec<Word>) {
        let len = self.n.text.len();
        let edges: Vec<Vec<Edge>> = (0..len).map(|i| if self.l.boundary[i] < REACH { self.edges(i) } else { Vec::new() }).collect();
        // From the back, so that the row can be read off from the front.
        let mut best = vec![(FAR, usize::MAX); len + 1];
        best[len] = (0, usize::MAX);
        for i in (0..len).rev() {
            for (k, e) in edges[i].iter().enumerate() {
                let c = best[e.end].0.saturating_add(e.cost);
                if c < best[i].0 {
                    best[i] = (c, k);
                }
            }
        }
        let mut i = 0;
        while i < len {
            let Some(e) = edges[i].get(best[i].1) else {
                // No way through: cannot happen while the best cut is among the candidates.
                i += 1;
                continue;
            };
            let mut others: Vec<(i32, u32)> = Vec::new();
            if let What::Entry { entry, .. } = e.what {
                for o in &edges[i] {
                    if let What::Entry { entry: x, .. } = o.what
                        && o.end == e.end
                        && x != entry
                        && !others.iter().any(|y| y.1 == x)
                    {
                        others.push((o.cost, x));
                    }
                }
                others.sort();
                others.truncate(5);
            }
            let mut w = self.word(i, e);
            w.others = others.into_iter().map(|x| x.1).collect();
            w.start = self.n.from[i] as usize + offset;
            w.end = self.n.from[e.end] as usize + offset;
            out.push(w);
            i = e.end;
        }
    }

    // The least a word that begins at i and ends at j costs in morphemes, if its part of speech
    // is one of `pos`.
    fn evidence(&self, i: usize, j: usize, pos: u64, potential: bool) -> i32 {
        let mut fit = FAR;
        for k in self.l.at(i) {
            let n = &self.l.nodes[k];
            // UniDic has 書ける as a verb of its own; here it is a form of 書く.
            let row = self.p.pack.id_pos(n.id);
            let same_row = row == 0 || pos & pos::VERB == 0 || pos & row != 0 || (potential && row & pos::bits(&["v1"]) != 0);
            if n.end as usize <= j && same_row && n.class.fits() & pos != 0 {
                fit = fit.min(self.l.excess(k));
            }
        }
        // Without a morpheme of its kind the word may still be right: the lexicon's idea of a
        // part of speech is not JMdict's.
        let open = if self.l.boundary[i] >= FAR { FAR } else { self.l.boundary[i].max(self.l.boundary[j]) + self.p.costs.misfit };
        fit.min(open)
    }

    fn edges(&self, i: usize) -> Vec<Edge> {
        let (pack, c) = (&self.p.pack, &self.p.costs);
        let s = &self.n.text;
        let len = s.len();
        let mut out = Vec::new();

        // Forms as they stand in the dictionary, in the text's own kana and in hiragana.
        for (t, folded) in [(s, false), (&self.folded, true)] {
            let mut w = pack.walk();
            let mut differs = false;
            // The walks by length, for the inflected forms below.
            let mut walks = vec![Some(w)];
            for j in i..len.min(i + LONGEST) {
                differs |= folded && self.folded[j] != s[j];
                let Some(next) = pack.step(w, t[j]) else { break };
                w = next;
                walks.push(Some(w));
                let end = j + 1;
                if folded && !differs || self.l.boundary[end] >= REACH {
                    continue;
                }
                if !folded && s[end..].starts_with(&SURU) && self.l.boundary[(end + 2).min(len)] < REACH {
                    self.suru(i, end + 2, end - i, w, None, 0, &mut out);
                }
                if let Some(key) = pack.ends(w) {
                    for r in pack.refs(key) {
                        if folded && r.flags & REF_KANJI != 0 && s[i..end].iter().all(|&x| is_kana(x)) {
                            continue;
                        }
                        let mut cost = self.entry_cost(i, end, r.entry, r.flags, pack.pos(r.entry), None, false) + if folded { c.folded } else { 0 };
                        // 高っ is 高い cut short, not the noun 高.
                        if self.n.cut.contains(&end) && pack.pos(r.entry) & pos::NOUN != 0 {
                            cost += 3 * c.trailing;
                        }
                        out.push(Edge { end, cost, what: What::Entry { entry: r.entry, form: None, suru: false } });
                    }
                }
            }
            for end in i + 1..=len.min(i + LONGEST) {
                let seen = end.min(LONGEST);
                for (k, f) in self.forms[end].iter().enumerate() {
                    let size = end - i;
                    if size < f.least || f.taken > size || (f.whole && f.taken != size) || f.taken > seen {
                        continue;
                    }
                    let stem = size - f.taken;
                    if folded && self.folded[i..i + stem] == s[i..i + stem] {
                        continue;
                    }
                    let Some(Some(w)) = walks.get(stem) else { continue };
                    self.inflected(i, end, k, f, *w, stem, &mut out);
                }
            }
        }

        // The morphemes of the best cut: there is always a way through.
        for k in self.l.at(i) {
            let n = &self.l.nodes[k];
            let e = self.l.excess(k);
            if e > 0 && !(n.class.is_name() && !n.unknown && e < 3000) {
                continue;
            }
            let extra = match n.class {
                Class::Symbol | Class::Space => 0,
                x if x.is_name() && !n.unknown => c.no_entry / 2,
                _ => c.no_entry,
            };
            out.push(Edge { end: n.end as usize, cost: e + c.word + extra, what: What::Node(k) });
        }

        if let Some(n) = numbers::at(pack, s, i) {
            let e = self.l.boundary[i].max(self.l.boundary[n.end]);
            if e < REACH * 2 {
                out.push(Edge { end: n.end, cost: e.min(REACH) + c.word - 2500, what: What::Number(n) });
            }
        }
        // わ、わたし: one sound, a pause, and the same sound again.
        if i + 2 < len && is_kana(s[i]) && matches!(s[i + 1], 0x3001 | 0x2026 | 0x30FB | 0x2D | 0x2C) {
            let again = self.path_at.get(i + 2).copied().flatten().is_some_and(|k| self.node_reading(k).first() == Some(&self.folded[i]));
            if again && (i == 0 || !is_kana(s[i - 1])) {
                out.push(Edge { end: i + 1, cost: self.l.boundary[i + 1] + c.word - 1500, what: What::Stutter });
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn inflected(&self, i: usize, end: usize, k: usize, f: &Form, w: crate::pack::Walk, stem: usize, out: &mut Vec<Edge>) {
        let (pack, c) = (&self.p.pack, &self.p.costs);
        let mut full = Some(w);
        for &x in &f.ending {
            full = full.and_then(|w| pack.step(w, x));
        }
        let key = full.and_then(|w| pack.ends(w));
        // 勉強しました: a noun that する makes a verb of. JMdict has only the noun.
        let suru = f.pos & pos::bits(&["vs-i"]) != 0 && stem > 0 && f.ending == SURU;
        if key.is_none() && !suru {
            return;
        }
        let chain = self.p.rules.chain(f);
        let outer = *chain.last().unwrap_or(&"");
        // A bare stem is a word only where speech cut the rest off (やばっ).
        if matches!(outer, "(stem)" | "(ka stem)" | "(ke stem)") && !(outer == "(stem)" && self.n.cut.contains(&end)) {
            return;
        }
        if chain.iter().any(|n| NOT_JOINED.contains(n)) {
            return;
        }
        let potential = chain.contains(&"potential");
        let steps = chain.iter().filter(|n| !n.starts_with('(')).count() as i32;
        let cost = |entry: u32, flags: u8, pos: u64| self.entry_cost(i, end, entry, flags, pos, Some(stem), potential) + c.undone * steps;
        if let Some(key) = key {
            for r in pack.refs(key) {
                let p = pack.pos(r.entry);
                // できる is a verb of its own, and だろう and でしょう are words of their own.
                let own = f.taken == end - i && f.pos & pos::bits(&["vs-i"]) != 0 && matches!(self.folded[i], 0x3067) || p & pos::COP != 0 && outer == "conjectural";
                if p & f.pos != 0 && !own {
                    out.push(Edge { end, cost: cost(r.entry, r.flags, p & (f.pos | pos::EXP)), what: What::Entry { entry: r.entry, form: Some((end, k)), suru: false } });
                }
            }
        }
        if suru {
            self.suru(i, end, stem, w, Some((end, k)), steps, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn suru(&self, i: usize, end: usize, stem: usize, w: crate::pack::Walk, form: Option<(usize, usize)>, steps: i32, out: &mut Vec<Edge>) {
        let pack = &self.p.pack;
        let Some(key) = pack.ends(w) else { return };
        if self.l.boundary[i + stem] >= REACH {
            return;
        }
        for r in pack.refs(key) {
            if pack.pos(r.entry) & pos::VS != 0 {
                let cost = self.entry_cost(i, i + stem, r.entry, r.flags, pos::VS, None, false) + self.l.boundary[i + stem] + self.p.costs.undone * steps;
                out.push(Edge { end, cost, what: What::Entry { entry: r.entry, form, suru: true } });
            }
        }
    }

    fn entry_cost(&self, i: usize, j: usize, entry: u32, flags: u8, pos: u64, stem: Option<usize>, potential: bool) -> i32 {
        let (pack, c) = (&self.p.pack, &self.p.costs);
        let s = &self.n.text[i..j];
        let mut cost = self.evidence(i, j, pos, potential) + c.word - c.prior * pack.prior(entry);
        let has_kanji = s.iter().any(|&x| is_kanji(x));
        if !has_kanji && flags & REF_FOLDED == 0 && pack.entry_flags(entry) & ENTRY_KANA == 0 && pack.kanji(entry).next().is_some() {
            cost += c.kana;
        }
        if flags & REF_RARE != 0 {
            cost += c.rare;
        }
        if pack.entry_flags(entry) & ENTRY_OLD != 0 {
            cost += c.old;
        }
        // One kana alone is a particle or an ending far more often than a noun.
        if s.len() == 1 && !has_kanji && pos & (pos::PRT | pos::AUX) == 0 {
            cost += 2 * c.short;
        } else if s.len() == 2 && !has_kanji && pos & (pos::PRT | pos::AUX) == 0 {
            cost += c.short;
        }
        if self.on_path[i] && self.on_path[j] {
            // になる, とする: a particle and the verb after it are two words; という and such, which
            // have become one, are no verbs for JMdict.
            if self.path_at[i].is_some_and(|k| self.l.nodes[k].class.is_particle() && (self.l.nodes[k].end as usize) < j) && pos & (pos::VERB | pos::ADJ) != 0 {
                cost += c.glued;
            }
            let inside = self.l.path.iter().map(|&k| &self.l.nodes[k as usize]).filter(|n| n.start as usize >= i && n.end as usize <= j);
            // には, ではないか: grammar in a row is one word only if it is a usual one.
            if stem.is_none() && inside.clone().count() > 1 && inside.clone().all(|n| n.class.is_grammar()) {
                cost += c.grammar_join;
            }
            // それは, お腹がすく: words the dictionary also lists together.
            let more = inside.clone().skip(1).filter(|n| !matches!(n.class, Class::Auxiliary | Class::Copula | Class::HelperVerb | Class::JoiningParticle | Class::AuxiliaryStem));
            cost += c.apart * more.count() as i32;
            // ここに, それは: with a particle at its end it is one word only if it has become an
            // adverb or a conjunction (本当に, だから).
            let last = inside.clone().last().is_some_and(|n| n.class.is_particle() && n.start as usize > i && !matches!(n.class, Class::JoiningParticle));
            if last && stem.is_none() && pos & (pos::ADV | pos::CONJ | pos::PRT) == 0 {
                cost += c.trailing;
            }
        }
        if has_kanji {
            cost += self.reading_cost(i, j, entry, stem);
        }
        cost
    }

    // How much speaks against the entry's readings here.
    fn reading_cost(&self, i: usize, j: usize, entry: u32, stem: Option<usize>) -> i32 {
        let (pack, c) = (&self.p.pack, &self.p.costs);
        let s = &self.n.text[i..j];
        if stem.is_none() {
            if let Some(u) = usual(s, self.n.text.get(j).copied()) {
                return if pack.kana(entry).any(|(k, _)| k == u) { 0 } else { c.reading };
            }
            // Where the lexicon has the text as one morpheme it chose among its readings.
            let here = self.l.at(i).filter(|&x| self.l.nodes[x].end as usize == j && self.l.excess(x) < FAR);
            let mut known = false;
            let mut least = c.reading;
            for x in here {
                known = true;
                let read = self.node_reading(x);
                if pack.kana(entry).any(|(k, _)| fold_all(&k) == read) {
                    least = least.min(self.l.excess(x));
                }
            }
            if known {
                return least;
            }
        }
        if !(self.on_path[i] && self.on_path[j]) {
            return 0;
        }
        let read = self.path_reading(i, j);
        let fits = pack.kana(entry).any(|(k, _)| {
            let k = fold_all(&k);
            if stem.is_none() { k == read } else { k.first() == read.first() && k.iter().zip(&read).take_while(|(a, b)| a == b).count() + 2 >= k.len().min(read.len()) }
        });
        if fits { 0 } else { c.reading }
    }

    fn node_reading(&self, k: usize) -> Vec<u16> {
        let n: &Node = &self.l.nodes[k];
        self.p.pack.reading(n.reading, &self.n.text[n.start as usize..n.end as usize])
    }

    fn path_reading(&self, i: usize, j: usize) -> Vec<u16> {
        let mut out = Vec::new();
        for &k in &self.l.path {
            let n = &self.l.nodes[k as usize];
            if n.start as usize >= i && n.end as usize <= j {
                out.extend(self.node_reading(k as usize));
            }
        }
        out
    }

    fn word(&self, i: usize, e: &Edge) -> Word {
        let s = &self.n.text[i..e.end];
        let mut w = Word {
            start: 0,
            end: 0,
            kind: Kind::Word,
            lemma: text(s),
            suru: false,
            lemma_reading: String::new(),
            reading: String::new(),
            inflection: Vec::new(),
            entry: None,
            seq: None,
            others: Vec::new(),
        };
        match &e.what {
            What::Stutter => {
                w.kind = Kind::Stutter;
                w.reading = text(&self.folded[i..e.end]);
                w.lemma_reading = w.reading.clone();
            }
            What::Node(k) => {
                let n = &self.l.nodes[*k];
                w.reading = text(&self.node_reading(*k));
                w.lemma_reading = w.reading.clone();
                w.kind = match n.class {
                    Class::Symbol | Class::Space => Kind::Other,
                    c if c.is_name() && !n.unknown => Kind::Name,
                    c if c.is_particle() => Kind::Particle,
                    Class::Number => Kind::Number,
                    _ if !s.iter().any(|&c| is_kana(c) || is_kanji(c)) => Kind::Other,
                    _ if n.unknown => Kind::Unknown,
                    _ => Kind::Unknown,
                };
            }
            What::Number(n) => {
                w.kind = Kind::Number;
                w.reading = n.reading.clone();
                w.lemma_reading = n.reading.clone();
                w.entry = n.entry;
            }
            What::Entry { entry, form, suru } => {
                self.entry_word(i, e.end, *entry, *form, *suru, &mut w);
                // 綺麗な花: a form of だ, and not the particle of 行くな.
                if s == [NA] && let Some(da) = self.copula(i) {
                    w.kind = Kind::Word;
                    w.entry = Some(da);
                    w.lemma = "だ".into();
                    w.lemma_reading = w.lemma.clone();
                    w.inflection = vec!["before a noun".into()];
                }
            }
        }
        w.seq = w.entry.map(|e| self.p.pack.seq(e));
        w
    }

    // JMdict's だ, where the morpheme at `i` is a な that belongs to it.
    fn copula(&self, i: usize) -> Option<u32> {
        let is = |&k: &u32| {
            let n = &self.l.nodes[k as usize];
            n.start as usize == i && n.end as usize == i + 1 && n.class == Class::Copula
        };
        self.l.path.iter().any(is).then_some(())?;
        let pack = &self.p.pack;
        pack.refs(pack.find(&units("だ"))?).map(|r| r.entry).find(|&e| pack.pos(e) & pos::COP != 0)
    }

    fn entry_word(&self, i: usize, j: usize, entry: u32, form: Option<(usize, usize)>, suru: bool, w: &mut Word) {
        let pack = &self.p.pack;
        let s = &self.n.text[i..j];
        let p = pack.pos(entry);
        if p & (pos::PRT | pos::COP | pos::bits(&["aux", "aux-v", "conj"])) != 0 && p & (pos::NOUN & !pos::bits(&["n-suf", "adj-no"])) == 0 && s.iter().all(|&c| is_kana(c)) {
            w.kind = if p & pos::PRT != 0 { Kind::Particle } else { Kind::Word };
        }
        // んだ, には, でしょうか: an expression of nothing but particles and endings.
        let grammar = |&k: &u32| {
            let n = &self.l.nodes[k as usize];
            n.end as usize <= i || n.start as usize >= j || n.class.is_grammar()
        };
        if p & pos::EXP != 0 && p & !(pos::EXP | pos::PRT | pos::AUX) == 0 && self.on_path[i] && self.on_path[j] && self.l.path.iter().all(grammar) {
            w.kind = Kind::Particle;
        }
        let form = form.map(|(a, b)| &self.forms[a][b]);
        // The part of the text that is the word itself, and the dictionary's ending for it.
        let (stem, ending) = match form {
            Some(f) => (s.len() - f.taken, f.ending.clone()),
            None if suru => (s.len() - 2, Vec::new()),
            None => (s.len(), Vec::new()),
        };
        let bent = form.is_some() || suru;
        let mut lemma = s[..stem].to_vec();
        if !suru {
            lemma.extend(&ending);
        }
        if let Some(f) = form {
            w.inflection = plain_names(&self.p.rules.chain(f));
        }
        // Which of the entry's readings: one this spelling can have, best the one the
        // morphemes gave.
        let folded = fold_all(&lemma);
        let spelt = pack.kanji(entry).position(|k| k == lemma || fold_all(&k) == folded);
        let kana: Vec<Vec<u16>> = pack.kana(entry).filter(|(_, l)| spelt.is_none_or(|p| p >= 16 || l >> p & 1 == 1)).map(|k| k.0).collect();
        let whole = self.on_path[i] && self.on_path[j];
        let read = if whole { self.path_reading(i, j) } else { Vec::new() };
        let cut = if suru { 0 } else { ending.len() };
        let head = |k: &Vec<u16>| fold_all(&k[..k.len().saturating_sub(cut)]);
        let reading = if lemma.iter().all(|&c| is_kana(c)) {
            kana.iter().find(|k| fold_all(k) == folded).cloned().unwrap_or(lemma.clone())
        } else if bent {
            kana.iter().find(|k| read.starts_with(&head(k)) && !read.is_empty()).or(kana.first()).cloned().unwrap_or_default()
        } else {
            // The dictionary puts the usual reading first; the morphemes know the neighbours.
            // A reading the lexicon does not have at all is no choice it made against it.
            let known = |k: &Vec<u16>| self.l.at(i).any(|x| self.l.nodes[x].end as usize == j && self.node_reading(x) == *k);
            let usual = usual(s, self.n.text.get(j).copied());
            let cost = |rank: usize, k: &Vec<u16>| {
                let k = fold_all(k);
                if usual.as_ref() == Some(&k) {
                    return -1;
                }
                if rank == 0 && !known(&k) && kana.len() > 1 {
                    return 0;
                }
                let one = self.l.at(i).filter(|&x| self.l.nodes[x].end as usize == j && self.node_reading(x) == k).map(|x| self.l.excess(x)).min();
                let several = (read == k).then_some(0);
                one.or(several).unwrap_or(4000).min(4000) + self.p.costs.rank * rank as i32
            };
            kana.iter().enumerate().min_by_key(|(r, k)| cost(*r, k)).map(|x| x.1.clone()).unwrap_or_default()
        };
        let agreed = whole && read.starts_with(&head(&reading)) && !read.iter().any(|&c| is_kanji(c));
        w.reading = if !bent && !reading.is_empty() {
            text(&fold_all(&reading))
        } else if agreed && !read.is_empty() {
            text(&read)
        } else {
            let mut r = head(&reading);
            r.extend(s[stem..].iter().map(|&c| fold(c)));
            text(&r)
        };
        // CD, and not cd.
        if s.iter().all(|&c| c < 0x80) && form.is_none() && !suru {
            lemma = s.to_vec();
        }
        // すごーい is すごい.
        let odd = pack.find(&lemma).is_some_and(|k| pack.refs(k).any(|r| r.entry == entry && r.flags & (REF_RARE | REF_KANJI) == REF_RARE));
        if odd && let Some((k, _)) = pack.kana(entry).next() {
            lemma = k;
        }
        w.lemma = text(&lemma);
        w.lemma_reading = text(&fold_all(&reading));
        if suru {
            w.suru = true;
            w.lemma.push_str("する");
            w.lemma_reading.push_str("する");
        }
        w.entry = Some(entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(kind: Kind, entry: Option<u32>) -> Word {
        Word {
            start: 0,
            end: 1,
            kind,
            lemma: String::new(),
            suru: false,
            lemma_reading: String::new(),
            reading: String::new(),
            inflection: Vec::new(),
            entry,
            seq: entry,
            others: Vec::new(),
        }
    }

    #[test]
    fn particles_are_listed_and_what_has_no_entry_is_not() {
        for kind in [Kind::Word, Kind::Particle, Kind::Number] {
            assert!(word(kind, Some(1)).is_listed());
            assert!(!word(kind, None).is_listed());
        }
        for kind in [Kind::Name, Kind::Unknown, Kind::Stutter] {
            assert!(!word(kind, None).is_listed());
        }
        assert!(!word(Kind::Other, Some(1)).is_listed());
    }
}
