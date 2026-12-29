// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// The dictionary in one block of bytes: the morphemes and costs that find where words begin,
// and JMdict. Text and number columns are read in place; only sparse offsets are added, so
// the memory used stays close to the size of the file. All numbers are little-endian.

use crate::kana::{fold, fold_all, is_kana};

pub const MAGIC: &[u8; 8] = b"WORDPK01";
pub const IDS: usize = 5981;
// One step of a connection cost in the matrix, and the value of its zero.
pub const COST_STEP: i32 = 64;
pub const COST_ZERO: i32 = 128;
// "The reading is the text itself."
pub const NO_READING: u32 = 0xFF_FFFF;

// The columns of the file, in their order.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Col {
    Meta,
    KeyLen,
    KeyText,
    MorphCount,
    MorphId,
    MorphCost,
    MorphClass,
    MorphReading,
    ReadingLen,
    ReadingText,
    Left,
    Right,
    Matrix,
    IdForm,
    IdPos,
    RefCount,
    RefEntry,
    RefFlags,
    EntrySeq,
    EntryPos,
    EntryFlags,
    EntryPrior,
    EntryKanji,
    EntryKana,
    FormKey,
    FormLimit,
    GlossLen,
    Gloss,
    Rules,
    End,
}

pub const COLS: usize = Col::End as usize;

#[derive(Default)]
pub struct Writer {
    pub cols: Vec<Vec<u8>>,
}

impl Writer {
    pub fn new() -> Self {
        Writer { cols: vec![Vec::new(); COLS] }
    }

    pub fn u8(&mut self, c: Col, v: u8) {
        self.cols[c as usize].push(v);
    }

    pub fn u16(&mut self, c: Col, v: u16) {
        self.cols[c as usize].extend_from_slice(&v.to_le_bytes());
    }

    pub fn u24(&mut self, c: Col, v: u32) {
        self.cols[c as usize].extend_from_slice(&v.to_le_bytes()[..3]);
    }

    pub fn bytes(&mut self, c: Col, v: &[u8]) {
        self.cols[c as usize].extend_from_slice(v);
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for c in &self.cols {
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        }
        for c in &self.cols {
            out.extend_from_slice(c);
        }
        out
    }
}

// Where item i of a column of variable-size items begins: a sum kept for every eighth item.
struct Starts(Vec<u32>);

const EVERY: usize = 8;

impl Starts {
    fn new(lens: &[u8]) -> Self {
        let mut at = 0;
        let mut out = Vec::with_capacity(lens.len() / EVERY + 2);
        for block in lens.chunks(EVERY) {
            out.push(at);
            at += block.iter().map(|&l| l as u32).sum::<u32>();
        }
        out.push(at);
        Starts(out)
    }

    fn range(&self, lens: &[u8], i: usize) -> (usize, usize) {
        let first = i - i % EVERY;
        let start = self.0[i / EVERY] as usize + lens[first..i].iter().map(|&l| l as usize).sum::<usize>();
        (start, start + lens[i] as usize)
    }
}

pub struct Pack {
    data: Vec<u8>,
    at: [(usize, usize); COLS],
    keys: Starts,
    morphs: Starts,
    readings: Starts,
    refs: Starts,
    // Entry i's forms begin at the sum of the kanji and kana counts before it.
    forms: Vec<u32>,
    glosses: Vec<u32>,
    first: Vec<u32>,
    rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Morpheme {
    pub id: u16,
    pub cost: i32,
    pub class: u8,
    pub reading: u32,
}

pub const REF_KANJI: u8 = 1; // the form is one with kanji
pub const REF_FOLDED: u8 = 2; // the dictionary writes it in katakana, the key is in hiragana
pub const REF_RARE: u8 = 4; // marked irregular, outdated, rare or search-only
pub const REF_COMMON: u8 = 8;

#[derive(Clone, Copy, Debug)]
pub struct Ref {
    pub entry: u32,
    pub flags: u8,
}

pub const ENTRY_KANA: u8 = 1; // usually written with kana
pub const ENTRY_OLD: u8 = 2; // every sense archaic, obsolete or rare

// A walk down the sorted keys, one UTF-16 unit at a time.
#[derive(Clone, Copy)]
pub struct Walk {
    lo: u32,
    hi: u32,
    depth: u32,
}

impl Pack {
    pub fn load(data: Vec<u8>) -> Result<Pack, String> {
        let bad = || "The word parser's dictionary is damaged or of another version".to_owned();
        if data.get(..8) != Some(MAGIC) {
            return Err(bad());
        }
        let mut at = [(0, 0); COLS];
        let mut begin = 8 + 4 * COLS;
        for (i, a) in at.iter_mut().enumerate() {
            let h = data.get(8 + 4 * i..12 + 4 * i).ok_or_else(bad)?;
            let len = u32::from_le_bytes([h[0], h[1], h[2], h[3]]) as usize;
            *a = (begin, begin + len);
            begin += len;
        }
        if begin != data.len() {
            return Err(bad());
        }
        let col = |c: Col| &data[at[c as usize].0..at[c as usize].1];
        let keys = Starts::new(col(Col::KeyLen));
        let morphs = Starts::new(col(Col::MorphCount));
        let readings = Starts::new(col(Col::ReadingLen));
        let refs = Starts::new(col(Col::RefCount));
        let mut forms = Vec::with_capacity(col(Col::EntryKanji).len() + 1);
        let mut n = 0;
        for (a, b) in col(Col::EntryKanji).iter().zip(col(Col::EntryKana)) {
            forms.push(n);
            n += *a as u32 + *b as u32;
        }
        forms.push(n);
        let mut glosses = Vec::with_capacity(forms.len());
        let mut n = 0;
        for l in col(Col::GlossLen).chunks_exact(2) {
            glosses.push(n);
            n += u16::from_le_bytes([l[0], l[1]]) as u32;
        }
        glosses.push(n);
        let rows = col(Col::Meta).iter().position(|&b| b == b'\n').and_then(|e| std::str::from_utf8(&col(Col::Meta)[..e]).ok()?.parse().ok()).ok_or_else(bad)?;
        let mut pack = Pack { at, keys, morphs, readings, refs, forms, glosses, first: Vec::new(), rows, data };
        let mut first = vec![0u32; 0x1_0001];
        for i in 0..pack.key_count() {
            first[pack.key_unit(i, 0) as usize + 1] = i as u32 + 1;
        }
        for i in 1..first.len() {
            first[i] = first[i].max(first[i - 1]);
        }
        pack.first = first;
        Ok(pack)
    }

    fn col(&self, c: Col) -> &[u8] {
        let (a, b) = self.at[c as usize];
        &self.data[a..b]
    }

    fn u16_at(&self, c: Col, i: usize) -> u16 {
        let c = self.col(c);
        u16::from_le_bytes([c[2 * i], c[2 * i + 1]])
    }

    fn u24_at(&self, c: Col, i: usize) -> u32 {
        let c = self.col(c);
        u32::from_le_bytes([c[3 * i], c[3 * i + 1], c[3 * i + 2], 0])
    }

    // The deconjugation rules, for `Rules::load`.
    pub fn rules(&self) -> &str {
        std::str::from_utf8(self.col(Col::Rules)).unwrap_or_default()
    }

    // What the dictionary was made from: one "name: value" per line.
    pub fn about(&self) -> &str {
        std::str::from_utf8(self.col(Col::Meta)).unwrap_or_default().split_once('\n').map_or("", |x| x.1)
    }

    pub fn key_count(&self) -> usize {
        self.col(Col::KeyLen).len()
    }

    fn key_unit(&self, i: usize, depth: usize) -> u16 {
        self.u16_at(Col::KeyText, self.keys.range(self.col(Col::KeyLen), i).0 + depth)
    }

    pub fn key(&self, i: usize) -> Vec<u16> {
        let (a, b) = self.keys.range(self.col(Col::KeyLen), i);
        (a..b).map(|j| self.u16_at(Col::KeyText, j)).collect()
    }

    pub fn walk(&self) -> Walk {
        Walk { lo: 0, hi: self.key_count() as u32, depth: 0 }
    }

    pub fn step(&self, w: Walk, c: u16) -> Option<Walk> {
        if w.depth == 0 {
            let (lo, hi) = (self.first[c as usize], self.first[c as usize + 1]);
            return (lo < hi).then_some(Walk { lo, hi, depth: 1 });
        }
        let lens = self.col(Col::KeyLen);
        // The unit at this depth, 0 for a key that ends here; those come first.
        let unit = |i: u32| {
            let (a, b) = self.keys.range(lens, i as usize);
            if b - a > w.depth as usize { self.u16_at(Col::KeyText, a + w.depth as usize) } else { 0 }
        };
        let find = |mut lo: u32, mut hi: u32, over: bool| {
            while lo < hi {
                let mid = (lo + hi) / 2;
                let u = unit(mid);
                if u < c || (over && u == c) { lo = mid + 1 } else { hi = mid }
            }
            lo
        };
        let lo = find(w.lo, w.hi, false);
        if lo == w.hi || unit(lo) != c {
            return None;
        }
        Some(Walk { lo, hi: find(lo, w.hi, true), depth: w.depth + 1 })
    }

    // The key that ends exactly here.
    pub fn ends(&self, w: Walk) -> Option<usize> {
        let (a, b) = self.keys.range(self.col(Col::KeyLen), w.lo as usize);
        (b - a == w.depth as usize).then_some(w.lo as usize)
    }

    pub fn find(&self, s: &[u16]) -> Option<usize> {
        if s.is_empty() {
            return None;
        }
        self.ends(s.iter().try_fold(self.walk(), |w, &c| self.step(w, c))?)
    }

    pub fn morphemes(&self, key: usize) -> impl Iterator<Item = Morpheme> + '_ {
        let (a, b) = self.morphs.range(self.col(Col::MorphCount), key);
        (a..b).map(|i| Morpheme {
            id: self.u16_at(Col::MorphId, i),
            cost: self.u16_at(Col::MorphCost, i) as i16 as i32,
            class: self.col(Col::MorphClass)[i],
            reading: self.u24_at(Col::MorphReading, i),
        })
    }

    // The reading, in hiragana, of a morpheme whose text is `surface`: the pack leaves out
    // the kana the two end in.
    pub fn reading(&self, r: u32, surface: &[u16]) -> Vec<u16> {
        if r == NO_READING {
            return fold_all(surface);
        }
        let (a, b) = self.readings.range(self.col(Col::ReadingLen), r as usize);
        let mut out: Vec<u16> = self.col(Col::ReadingText)[a..b].iter().map(|&c| 0x3000 + c as u16).collect();
        let tail = surface.iter().rev().take_while(|&&c| is_kana(c)).count();
        out.extend(surface[surface.len() - tail..].iter().map(|&c| fold(c)));
        out
    }

    // The cost of `next` coming right after `prev`, both connection ids.
    pub fn connect(&self, prev: u16, next: u16) -> i32 {
        let row = self.u16_at(Col::Left, next as usize) as usize;
        let col = self.u16_at(Col::Right, prev as usize) as usize;
        (self.col(Col::Matrix)[row * self.rows + col] as i32 - COST_ZERO) * COST_STEP
    }

    pub fn id_form(&self, id: u16) -> u8 {
        self.col(Col::IdForm)[id as usize]
    }

    // The JMdict parts of speech that inflect as morphemes with this id do; 0 for no limit.
    pub fn id_pos(&self, id: u16) -> u64 {
        let c = &self.col(Col::IdPos)[8 * id as usize..8 * id as usize + 8];
        u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
    }

    pub fn refs(&self, key: usize) -> impl Iterator<Item = Ref> + '_ {
        let (a, b) = self.refs.range(self.col(Col::RefCount), key);
        (a..b).map(|i| Ref { entry: self.u24_at(Col::RefEntry, i), flags: self.col(Col::RefFlags)[i] })
    }

    pub fn entry_count(&self) -> usize {
        self.col(Col::EntryKanji).len()
    }

    // JMdict's own number of the entry.
    pub fn seq(&self, e: u32) -> u32 {
        self.u24_at(Col::EntrySeq, e as usize)
    }

    pub fn pos(&self, e: u32) -> u64 {
        let c = &self.col(Col::EntryPos)[8 * e as usize..8 * e as usize + 8];
        u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
    }

    pub fn entry_flags(&self, e: u32) -> u8 {
        self.col(Col::EntryFlags)[e as usize]
    }

    // How usual the word is, in eighths of a power of two; 0 for no sign of use.
    pub fn prior(&self, e: u32) -> i32 {
        self.col(Col::EntryPrior)[e as usize] as i32
    }

    pub fn kanji(&self, e: u32) -> impl Iterator<Item = Vec<u16>> + '_ {
        let a = self.forms[e as usize] as usize;
        (a..a + self.col(Col::EntryKanji)[e as usize] as usize).map(|i| self.key(self.u24_at(Col::FormKey, i) as usize))
    }

    // The readings with the kanji forms each belongs to, one bit for each of the first 16.
    pub fn kana(&self, e: u32) -> impl Iterator<Item = (Vec<u16>, u16)> + '_ {
        let a = self.forms[e as usize] as usize + self.col(Col::EntryKanji)[e as usize] as usize;
        (a..a + self.col(Col::EntryKana)[e as usize] as usize)
            .map(|i| (self.key(self.u24_at(Col::FormKey, i) as usize), self.u16_at(Col::FormLimit, i)))
    }

    // One line per sense.
    pub fn gloss(&self, e: u32) -> &str {
        let (a, b) = (self.glosses[e as usize] as usize, self.glosses[e as usize + 1] as usize);
        std::str::from_utf8(&self.col(Col::Gloss)[a..b]).unwrap_or_default()
    }
}
