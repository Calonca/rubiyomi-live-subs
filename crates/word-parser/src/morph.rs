// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// Cuts a text into SudachiDict's morphemes, and says how good every other cut is: for each
// place and each morpheme, how much worse the best cut of the whole text gets if it has a
// boundary there or uses that morpheme. The words are then chosen with this as evidence.

use crate::kana::{is_hiragana, is_kanji, is_katakana};
use crate::pack::{NO_READING, Pack};
use crate::pos::Class;

pub const FAR: i32 = i32::MAX / 4;
const LONGEST: usize = 24;

// Connection ids and costs for words the lexicon lacks, from Sudachi's unk.def.
const NOUN: u16 = 5139;
const NAME: u16 = 4785;
const NUMBER: u16 = 4794;
const MARK: u16 = 5968;
const SPACE: u16 = 5966;
const CRY: u16 = 5687;
pub const UNKNOWN_IDS: [u16; 6] = [NOUN, NAME, NUMBER, MARK, SPACE, CRY];

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub start: u32,
    pub end: u32,
    pub id: u16,
    pub class: Class,
    pub reading: u32,
    pub unknown: bool,
    cost: i32,
    before: i32,
    after: i32,
    prev: u32,
}

pub struct Lattice {
    pub nodes: Vec<Node>,
    // The nodes starting at i are nodes[starts[i]..starts[i + 1]].
    starts: Vec<u32>,
    pub best: i32,
    pub path: Vec<u32>,
    // How much worse the best cut gets with a boundary here.
    pub boundary: Vec<i32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Letters {
    Kanji,
    Hiragana,
    Katakana,
    Latin,
    Digit,
    Space,
    Mark,
}

fn letters(c: u16) -> Letters {
    match c {
        0x20 | 0x3000 | 0x09..=0x0D => Letters::Space,
        0x30..=0x39 => Letters::Digit,
        0x41..=0x5A | 0x61..=0x7A | 0xC0..=0x24F | 0x370..=0x52F | 0xD800..=0xDFFF => Letters::Latin,
        c if is_kanji(c) => Letters::Kanji,
        c if is_hiragana(c) => Letters::Hiragana,
        c if is_katakana(c) => Letters::Katakana,
        _ => Letters::Mark,
    }
}

impl Lattice {
    pub fn new(pack: &Pack, s: &[u16]) -> Lattice {
        let n = s.len();
        let mut nodes: Vec<Node> = Vec::with_capacity(n * 12);
        let mut starts = Vec::with_capacity(n + 1);
        for i in 0..n {
            starts.push(nodes.len() as u32);
            let mut node = |len: usize, id: u16, class: Class, cost: i32, reading: u32, unknown: bool| {
                nodes.push(Node {
                    start: i as u32,
                    end: (i + len) as u32,
                    id,
                    class,
                    reading,
                    unknown,
                    cost,
                    before: FAR,
                    after: FAR,
                    prev: u32::MAX,
                });
            };
            let mut known = false;
            let mut w = pack.walk();
            for (d, &c) in s[i..].iter().take(LONGEST).enumerate() {
                let Some(next) = pack.step(w, c) else { break };
                w = next;
                if let Some(k) = pack.ends(w) {
                    for m in pack.morphemes(k) {
                        node(d + 1, m.id, Class::from(m.class), m.cost, m.reading, false);
                        known = true;
                    }
                }
            }
            let kind = letters(s[i]);
            let run = s[i..].iter().take(LONGEST).take_while(|&&c| letters(c) == kind).count();
            let after_same = i > 0 && letters(s[i - 1]) == kind;
            let mut unknown = |len: usize, id: u16, class: Class, cost: i32| node(len, id, class, cost, NO_READING, true);
            match kind {
                Letters::Katakana if !after_same => {
                    unknown(run, NOUN, Class::Noun, 10980);
                    unknown(run, NAME, Class::OtherName, 13451);
                }
                Letters::Latin if !after_same => unknown(run, NOUN, Class::Noun, 11633),
                Letters::Digit if !after_same => unknown(run, NUMBER, Class::Number, 12450),
                Letters::Space if !after_same => unknown(run, SPACE, Class::Space, 6056),
                Letters::Hiragana => {
                    for len in 2..=run.min(4) {
                        unknown(len, NOUN, Class::Noun, 16012 + 1500 * len as i32);
                        unknown(len, CRY, Class::Interjection, 17786 + 1500 * len as i32);
                    }
                }
                Letters::Kanji => {
                    unknown(1, NOUN, Class::Noun, 14657);
                    if run > 1 {
                        unknown(2, NOUN, Class::Noun, 14657);
                    }
                }
                _ => {}
            }
            if !known {
                match kind {
                    Letters::Mark => unknown(1, MARK, Class::Symbol, 3857),
                    Letters::Kanji => {}
                    // Never without a way on, even from the middle of a run.
                    _ => unknown(1, NOUN, Class::Noun, 20000),
                }
            }
        }
        starts.push(nodes.len() as u32);
        let mut l = Lattice { nodes, starts, best: 0, path: Vec::new(), boundary: vec![FAR; n + 1] };
        l.solve(pack, n);
        l
    }

    pub fn at(&self, i: usize) -> std::ops::Range<usize> {
        self.starts[i] as usize..self.starts[i + 1] as usize
    }

    // How much worse the best cut gets if it uses this node.
    pub fn excess(&self, node: usize) -> i32 {
        let n = &self.nodes[node];
        if n.before >= FAR || n.after >= FAR { FAR } else { n.before + n.after - self.best }
    }

    fn solve(&mut self, pack: &Pack, n: usize) {
        if n == 0 {
            self.boundary[0] = 0;
            return;
        }
        // The nodes ending at each place.
        let mut ending: Vec<Vec<u32>> = vec![Vec::new(); n + 1];
        for (i, x) in self.nodes.iter().enumerate() {
            ending[x.end as usize].push(i as u32);
        }
        for i in 0..n {
            for k in self.at(i) {
                let (id, cost) = (self.nodes[k].id, self.nodes[k].cost);
                let (mut best, mut prev) = (FAR, u32::MAX);
                if i == 0 {
                    best = pack.connect(0, id);
                }
                for &p in &ending[i] {
                    let b = self.nodes[p as usize].before;
                    if b < FAR {
                        let c = b + pack.connect(self.nodes[p as usize].id, id);
                        if c < best {
                            (best, prev) = (c, p);
                        }
                    }
                }
                if best < FAR {
                    self.nodes[k].before = best + cost;
                    self.nodes[k].prev = prev;
                }
            }
        }
        let (mut last, mut total) = (u32::MAX, FAR);
        for &e in &ending[n] {
            let x = &self.nodes[e as usize];
            if x.before < FAR {
                let c = x.before + pack.connect(x.id, 0);
                if c < total {
                    (last, total) = (e, c);
                }
            }
        }
        self.best = total;
        while last != u32::MAX {
            self.path.push(last);
            last = self.nodes[last as usize].prev;
        }
        self.path.reverse();
        // Backwards: from the end of each node to the end of the text.
        for i in (1..=n).rev() {
            for &e in &ending[i] {
                let id = self.nodes[e as usize].id;
                let mut best = if i == n { pack.connect(id, 0) } else { FAR };
                if i < n {
                    for k in self.at(i) {
                        let x = &self.nodes[k];
                        if x.after < FAR {
                            best = best.min(x.after + x.cost + pack.connect(id, x.id));
                        }
                    }
                }
                self.nodes[e as usize].after = best;
            }
        }
        for k in 0..self.nodes.len() {
            let e = self.excess(k);
            let (a, b) = (self.nodes[k].start as usize, self.nodes[k].end as usize);
            self.boundary[a] = self.boundary[a].min(e);
            self.boundary[b] = self.boundary[b].min(e);
        }
    }
}
