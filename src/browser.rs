use crate::display::Block;
use regex::{Regex, RegexBuilder};
use std::{fmt::Write, mem};
use teleprint::tty::{KeyCode as K, KeyEvent, KeyModifiers as M};

#[derive(PartialEq)]
pub enum Edit { Source, Reply, Retry }
pub enum Action { Stay, Leave, Type, Toggle(usize), Skip(String), Edit(String, Edit), Copy(String) }

#[derive(Default)]
pub enum Focus { #[default] Browse, Compose, Search(String) }

#[derive(Default)]
pub struct Browser {
    key: Option<String>, // None follows new output.
    top: usize, visible: usize, total: usize, pub focus: Focus, pattern: Option<Regex>, backward: bool, reveal_match: bool, feedback: String,
}

fn lines(blocks: &[Block]) -> impl Iterator<Item = (usize, &str)> { blocks.iter().enumerate().flat_map(|(i, b)| b.text.split('\n').map(move |line| (i, line))) }

fn pattern(query: &str) -> Option<Regex> {
    if query.is_empty() { return None; }
    let compile = |pat: &str| RegexBuilder::new(pat).case_insensitive(!query.chars().any(char::is_uppercase)).build();
    compile(query).or_else(|_| compile(&regex::escape(query))).ok()
}

fn without_gutter(plain: &str, gutter: bool) -> &str { if gutter { &plain[plain.char_indices().nth(4).map_or(plain.len(), |(i, _)| i)..] } else { plain } }

// Offsets are in printable text, so a match can cross style changes inside a line.
fn marked(line: &str, selected: bool, pattern: Option<&Regex>, gutter: bool) -> String {
    if !selected && pattern.is_none() { return line.into(); }
    let plain = teleprint::plain(line);
    let body = plain.len() - without_gutter(&plain, gutter).len();
    let marker = selected.then_some(0..if gutter { body } else { plain.len() });
    let mut spans = marker.into_iter()
        .chain(pattern.into_iter().flat_map(|re| re.find_iter(&plain[body..])).filter(|m| !m.is_empty()).map(|m| body + m.start()..body + m.end())).peekable();
    let (mut out, mut pos) = (String::new(), 0);
    for (style, run) in teleprint::runs(line) {
        let mut active = None;
        for c in run.chars() {
            while spans.peek().is_some_and(|s| s.end <= pos) { spans.next(); }
            let s = if spans.peek().is_some_and(|s| s.start <= pos) { style.invert() } else { style };
            if active != Some(s) {
                write!(out, "\x1b[0m{s}").unwrap();
                active = Some(s);
            }
            out.push(c);
            pos += c.len_utf8();
        }
    }
    out += "\x1b[0m";
    out
}

impl Browser {
    fn index(&self, blocks: &[Block]) -> usize {
        self.key.as_ref().and_then(|key| blocks.iter().position(|b| &b.key == key)).unwrap_or_else(|| blocks.len().saturating_sub(1))
    }

    fn select(&mut self, b: &Block) { self.key = Some(b.key.clone()); }

    pub fn scroll(&mut self, blocks: &[Block], rows: isize) {
        self.top = self.top.saturating_add_signed(rows).min(self.total.saturating_sub(self.visible));
        if let Some((i, _)) = lines(blocks).nth(self.top) { self.select(&blocks[i]); }
    }

    pub fn click<'a>(&mut self, blocks: &'a [Block], row: usize) -> Option<&'a Block> {
        if row >= self.visible { return None; }
        let (i, _) = lines(blocks).nth(self.top + row)?;
        self.select(&blocks[i]);
        Some(&blocks[i])
    }

    fn find(&mut self, blocks: &[Block], reverse: bool) -> Action {
        let Some(pattern) = &self.pattern else { return Action::Stay };
        let (start, n) = (self.index(blocks), blocks.len());
        let mut others = (1..=n).map(|delta| if reverse { (start + n - delta) % n } else { (start + delta) % n });
        let Some(i) = others.find(|&i| pattern.is_match(&blocks[i].source)) else { self.feedback = "No match".into(); return Action::Stay; };
        self.select(&blocks[i]);
        self.reveal_match = true;
        if blocks[i].folded == Some(true) { Action::Toggle(i) } else { Action::Stay }
    }

    pub fn key(&mut self, blocks: &[Block], k: KeyEvent) -> Action {
        self.feedback.clear();
        let modded = k.modifiers.intersects(M::ALT | M::CONTROL);
        if let Focus::Search(term) = &mut self.focus {
            match k.code {
                K::Esc => self.focus = Focus::Browse,
                K::Backspace => { term.pop(); }
                K::Char(c) if !modded => term.push(c),
                K::Enter => {
                    self.pattern = pattern(term);
                    self.focus = Focus::Browse;
                    return self.find(blocks, self.backward);
                }
                _ => (),
            }
            return Action::Stay;
        }
        if k.code == K::Esc { return Action::Leave; }
        if modded { return Action::Type; }
        if k.code == K::Char('q') { return Action::Leave; }
        if k.code == K::Char('i') { self.focus = Focus::Compose; return Action::Stay; }
        let i = self.index(blocks);
        let Some(b) = blocks.get(i) else { return Action::Type };
        match k.code {
            K::Enter | K::Char(' ') => Action::Toggle(i),
            K::Char('h') => b.cell.clone().map_or(Action::Stay, Action::Skip),
            K::Char('e') => b.cell.clone().map_or(Action::Stay, |id| Action::Edit(id, if b.output { Edit::Reply } else { Edit::Source })),
            K::Char('E' | 'r') => b.cell.clone().map_or(Action::Stay, |id| Action::Edit(id, Edit::Retry)),
            K::Char('y') => { self.feedback = "Copied selection".into(); Action::Copy(b.source.clone()) }
            K::Up | K::Down if k.modifiers == M::SHIFT => {
                let input = |b: &&Block| b.cell.is_some() && !b.output;
                if let Some(b) = if k.code == K::Up { blocks[..i].iter().rfind(input) } else { blocks[i + 1..].iter().find(input) } { self.select(b); }
                Action::Stay
            }
            K::Up | K::Char('k') => { self.select(&blocks[i.saturating_sub(1)]); Action::Stay }
            K::Down | K::Char('j') => { self.select(blocks.get(i + 1).unwrap_or(b)); Action::Stay }
            K::Home | K::Char('g') => {
                self.select(&blocks[0]);
                self.top = 0;
                Action::Stay
            }
            K::End | K::Char('G') => { self.key = None; Action::Stay }
            K::PageUp | K::PageDown => { self.scroll(blocks, self.visible.max(1) as isize * if k.code == K::PageUp { -1 } else { 1 }); Action::Stay }
            K::Char('/' | '?') => {
                self.focus = Focus::Search(String::new());
                self.backward = k.code == K::Char('?');
                Action::Stay
            }
            K::Char('n' | 'N') => self.find(blocks, self.backward ^ (k.code == K::Char('N'))),
            _ => Action::Type,
        }
    }

    fn footer(&self, selected: Option<&Block>) -> String {
        match (&self.focus, selected) {
            (Focus::Search(query), _) => format!("{}{query}", if self.backward { '?' } else { '/' }), _ if !self.feedback.is_empty() => self.feedback.clone(),
            (Focus::Compose, _) => "Esc to browse".into(),
            (_, Some(Block { cell: Some(id), output, .. })) => format!("[{id}] {}  e edit  h skip  / find", if *output { "output" } else { "input" }),
            (_, Some(_)) => "notice  y copy  / find".into(), (_, None) => "i compose  / find".into()
        }
    }

    /// The visible rows, the footer and `tail`, with the cursor's position. `cursor` is its position in `tail`.
    pub fn page(&mut self, blocks: &[Block], width: u16, height: u16, tail: &str, cursor: usize) -> (String, usize) {
        let selected = self.index(blocks);
        let page = usize::from(height).saturating_sub(1 + teleprint::tail_height(tail, width, Some(cursor)));
        let lines: Vec<_> = lines(blocks).collect();
        self.total = lines.len();
        self.visible = self.total.min(page);
        let first = lines.partition_point(|&(i, _)| i < selected);
        let end = lines.partition_point(|&(i, _)| i <= selected);
        if self.key.is_none() { self.top = self.total; }
        else if mem::take(&mut self.reveal_match) && let Some(pattern) = &self.pattern {
            let matches = |line: &str| pattern.is_match(without_gutter(&teleprint::plain(line), blocks[selected].gutter));
            self.top = first + lines[first..end].iter().position(|(_, line)| matches(line)).unwrap_or(0);
        } else if self.top >= end { self.top = first; }
        else if first >= self.top + page { self.top = end.saturating_sub(page).min(first); }
        self.top = self.top.min(self.total.saturating_sub(page));
        let mut text = String::new();
        for (row, (i, line)) in lines.into_iter().enumerate().skip(self.top).take(page) {
            text += &marked(line, row == first, self.pattern.as_ref(), blocks[i].gutter);
            text.push('\n');
        }
        text += &teleprint::wrap(&self.footer(blocks.get(selected)), width).first().cloned().unwrap_or_default();
        let cursor = if matches!(self.focus, Focus::Search(_)) { text.len() } else { text.len() + 1 + cursor };
        text.push('\n');
        text += tail;
        (text, cursor)
    }

    pub fn tail_start(&self) -> usize { self.visible + 1 }
}
