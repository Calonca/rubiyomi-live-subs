// SPDX-License-Identifier: MIT
// Copyright (C) 2026 Alessandro La Conca

// Takes an inflected word back to the dictionary forms it can come from, with the rules of JL
// and Nazeka (see rules/README.md). Whether a result is a word is for the dictionary to say.
//
// A rule only ever changes the end of a word, so the text up to a place is taken apart once,
// for all the words that could end there: a result says how many letters it replaces at the
// end and by what, and any beginning before them will do.

use std::rc::Rc;

use crate::pos::bits;

#[derive(Clone, Copy, PartialEq, Eq)]
enum When {
    Any,
    First, // only as the outermost step
    Later, // never as the outermost step
    Whole, // only if the ending is the whole text
}

struct Rule {
    when: When,
    from: Vec<u16>,
    to: Vec<u16>,
    from_tag: u8,
    to_tag: u8,
    name: u8,
}

pub struct Rules {
    rules: Vec<Rule>,
    names: Vec<String>,
    // For each tag, the parts of speech it stands for; 0 for an inner step.
    tags: Vec<u64>,
    // The rules that may follow each tag; the last is for the untouched text.
    after: Vec<Follow>,
}

// Rules by the letter their ending ends in, each list in the order of the file: nearly all rules
// fail at that letter.
#[derive(Default)]
struct Follow {
    // Sorted by letter. The rules without an ending are in every list.
    by_last: Vec<(u16, Vec<u16>)>,
    no_ending: Vec<u16>,
}

impl Follow {
    fn of(list: &[u16], rules: &[Rule]) -> Follow {
        let last = |r: u16| rules[r as usize].from.last().copied();
        let mut letters: Vec<u16> = list.iter().filter_map(|&r| last(r)).collect();
        letters.sort_unstable();
        letters.dedup();
        let with = |c: Option<u16>| list.iter().copied().filter(|&r| last(r).is_none() || last(r) == c).collect();
        Follow { by_last: letters.into_iter().map(|c| (c, with(Some(c)))).collect(), no_ending: with(None) }
    }

    fn at(&self, last: Option<u16>) -> &[u16] {
        last.and_then(|c| self.by_last.binary_search_by_key(&c, |x| x.0).ok()).map_or(&self.no_ending, |i| &self.by_last[i].1)
    }
}

fn tag_pos(t: &str) -> u64 {
    match t {
        "v1" => bits(&["v1"]),
        "v1-s" => bits(&["v1-s"]),
        "v5aru" => bits(&["v5aru"]),
        "v5b" => bits(&["v5b"]),
        "v5g" => bits(&["v5g"]),
        "v5k" => bits(&["v5k"]),
        "v5k-s" => bits(&["v5k-s"]),
        "v5m" => bits(&["v5m"]),
        "v5n" => bits(&["v5n"]),
        "v5r" => bits(&["v5r"]),
        "v5r-i" => bits(&["v5r-i"]),
        "v5s" => bits(&["v5s"]),
        "v5t" => bits(&["v5t"]),
        "v5u" => bits(&["v5u"]),
        "v5u-s" => bits(&["v5u-s"]),
        "vk" => bits(&["vk"]),
        "vs-i" => bits(&["vs-i"]),
        "vs-s" => bits(&["vs-s"]),
        "vz" => bits(&["vz"]),
        "adj-i" => bits(&["adj-i", "aux-adj"]),
        "adj-ix" => bits(&["adj-ix"]),
        "cop" => bits(&["cop"]),
        _ => 0,
    }
}

#[derive(Clone, Debug)]
struct Step {
    name: u8,
    before: Option<Rc<Step>>,
}

#[derive(Clone, Debug)]
pub struct Form {
    // The letters taken from the end of the text, and what stands in their place.
    pub taken: usize,
    pub ending: Vec<u16>,
    // At least this many letters lie between the word's beginning and the end of the text.
    pub least: usize,
    // The word begins exactly where `taken` does.
    pub whole: bool,
    pub pos: u64,
    tag: u8,
    steps: u8,
    chain: Rc<Step>,
}

impl Rules {
    // One rule per line: kind, ending found, ending put, tag needed, tag given, name; by tabs.
    pub fn load(lines: &str) -> Option<Rules> {
        let mut out = Rules { rules: Vec::new(), names: Vec::new(), tags: Vec::new(), after: Vec::new() };
        let mut tag_names: Vec<String> = Vec::new();
        let place = |list: &mut Vec<String>, s: &str| -> Option<u8> {
            let i = list.iter().position(|x| x == s).unwrap_or_else(|| {
                list.push(s.to_owned());
                list.len() - 1
            });
            u8::try_from(i).ok()
        };
        for l in lines.lines().filter(|l| !l.is_empty()) {
            let f: Vec<&str> = l.split('\t').collect();
            let [when, from, to, from_tag, to_tag, name] = f.as_slice() else { return None };
            out.rules.push(Rule {
                when: match *when {
                    "stdrule" => When::Any,
                    "onlyfinalrule" => When::First,
                    "neverfinalrule" => When::Later,
                    "rewriterule" => When::Whole,
                    _ => return None,
                },
                from: from.encode_utf16().collect(),
                to: to.encode_utf16().collect(),
                from_tag: place(&mut tag_names, from_tag)?,
                to_tag: place(&mut tag_names, to_tag)?,
                name: place(&mut out.names, name)?,
            });
        }
        out.tags = tag_names.iter().map(|t| tag_pos(t)).collect();
        let mut after = vec![Vec::new(); tag_names.len() + 1];
        for (i, r) in out.rules.iter().enumerate() {
            if r.when != When::First {
                after[r.from_tag as usize].push(i as u16);
            }
            if r.when != When::Later {
                after[tag_names.len()].push(i as u16);
            }
        }
        out.after = after.iter().map(|l| Follow::of(l, &out.rules)).collect();
        Some(out)
    }

    // All forms the end of `s` can be taken back to.
    pub fn undo(&self, s: &[u16]) -> Vec<Form> {
        let mut done: Vec<Form> = Vec::new();
        let mut now: Vec<Form> = Vec::new();
        for &r in self.after[self.tags.len()].at(s.last().copied()) {
            self.apply(s, r, None, &mut now);
        }
        while !now.is_empty() {
            let mut next = Vec::new();
            for f in &now {
                if f.steps <= 7 {
                    let last = f.ending.last().or(s[..s.len() - f.taken].last()).copied();
                    for &r in self.after[f.tag as usize].at(last) {
                        self.apply(s, r, Some(f), &mut next);
                    }
                }
            }
            for f in now {
                if f.pos == 0 {
                    continue;
                }
                // The shortest way to the same form is the one that is meant.
                match done.iter_mut().find(|d| d.taken == f.taken && d.ending == f.ending && d.tag == f.tag && d.whole == f.whole) {
                    Some(d) if d.steps > f.steps => *d = f,
                    Some(_) => {}
                    None => done.push(f),
                }
            }
            now = next;
        }
        done
    }

    fn apply(&self, s: &[u16], rule: u16, form: Option<&Form>, out: &mut Vec<Form>) {
        let r = &self.rules[rule as usize];
        let (taken, ending, least, whole) = form.map_or((0, &[][..], 1, false), |f| (f.taken, &f.ending, f.least, f.whole));
        let extra = r.from.len().saturating_sub(ending.len());
        if taken + extra > s.len() || (whole && extra > 0) {
            return;
        }
        let (out_of_text, in_ending) = r.from.split_at(extra);
        if !ending.ends_with(in_ending) || !s[..s.len() - taken].ends_with(out_of_text) {
            return;
        }
        let left = &ending[..ending.len() - in_ending.len()];
        let taken = taken + extra;
        let whole = whole || r.when == When::Whole;
        if r.when == When::Whole && !left.is_empty() {
            return;
        }
        let mut ending = left.to_vec();
        ending.extend(&r.to);
        // Something of the word must be left.
        let least = least.max(if ending.is_empty() { taken + 1 } else { taken });
        let real = !self.names[r.name as usize].starts_with('(') as u8;
        let chain = Rc::new(Step { name: r.name, before: form.map(|f| f.chain.clone()) });
        let f = Form { taken, ending, least, whole, pos: self.tags[r.to_tag as usize], tag: r.to_tag, steps: form.map_or(0, |f| f.steps) + real, chain };
        if !out.iter().any(|o| o.taken == f.taken && o.tag == f.tag && o.ending == f.ending && o.steps <= f.steps && o.whole == f.whole) {
            out.push(f);
        }
    }

    // The names of the steps from the dictionary form outwards.
    pub fn chain(&self, f: &Form) -> Vec<&str> {
        let mut out = Vec::new();
        let mut at = Some(&f.chain);
        while let Some(s) = at {
            out.push(self.names[s.name as usize].as_str());
            at = s.before.as_ref();
        }
        out
    }

    // The name of the outermost step.
    pub fn outer(&self, f: &Form) -> &str {
        let mut at = &f.chain;
        while let Some(b) = &at.before {
            at = b;
        }
        &self.names[at.name as usize]
    }
}
