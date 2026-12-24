//! Notebook content as keyed terminal blocks. Folding is local; source and outputs remain untouched.
use crate::view::{Cell, View};
use aihist::{output::text_str, reply};
use serde_json::Value;
use std::{collections::HashMap, mem};
use teleprint::{kitty, plain, wrap};

/// One input, output or notice. `gutter` means that the first four columns of each row mark its cell.
pub struct Block {
    pub key: String, pub cell: Option<String>, pub source: String, pub output: bool, pub text: String, pub folded: Option<bool>, pub gutter: bool
}

#[derive(Clone, Copy, PartialEq)]
enum Fold { Never, Tall, Tool }
struct Part { key: String, cell: String, source: String, output: bool, rows: Vec<String>, glyph: char, color: &'static str, fold: Fold }
pub fn input_mark(mode: &str) -> (char, &'static str) {
    match mode { "shell" => ('$', "1;33"), "prompt" => ('›', "1;35"), "note" => ('·', "1;36"), _ => ('»', "1;32") }
}

impl Part {
    fn new(c: &Cell, key: &str, source: String, mut rows: Vec<String>, kind: &str, fold: Fold) -> Self {
        if c.skipped() { for row in &mut rows { *row = format!("\x1b[2m{}\x1b[0m", row.replace("\x1b[0m", "\x1b[0;2m")); } }
        let (glyph, color) = match kind {
            "reply" => ('‹', "35"), "tool" => ('≡', "33"), "error" => ('«', "31"), "out" => ('«', "94"), "image" => ('«', "35"), _ => input_mark(kind)
        };
        Self { key: format!("{}:{key}", c.id()), cell: c.id().into(), source, output: matches!(kind, "reply" | "tool" | "error" | "out" | "image"), rows, glyph,
            color, fold }
    }

    /// The first row, cut to leave space for the number of rows after it
    fn summary(&self, width: u16) -> String {
        let mut notice = format!(" … (+{} lines)", self.rows.len() - 1);
        if notice.chars().count() >= usize::from(width) { notice = "…".into(); }
        let space = width.saturating_sub(notice.chars().count() as u16);
        let first = if space > 0 { wrap(&self.rows[0], space).into_iter().next().unwrap_or_default() } else { String::new() };
        format!("{first}\x1b[2m{notice}\x1b[0m")
    }
}

struct Picture { img: kitty::Image, id: u32, width: u16, grid: String }

pub struct Display {
    cache: HashMap<(usize, u16), Vec<Part>>, toggles: HashMap<String, bool>, pictures: HashMap<String, Option<Picture>>, kitty: bool, tmux: bool,
    /// Image definitions that the terminal needs before it draws the rendered blocks
    pub transmissions: String,
}
impl Default for Display {
    fn default() -> Self {
        Self { cache: HashMap::new(), toggles: HashMap::new(), pictures: HashMap::new(), kitty: kitty::supported(), tmux: std::env::var_os("TMUX").is_some(),
            transmissions: String::new() }
    }
}
impl Display {
    pub fn toggle(&mut self, block: &Block) -> bool {
        let Some(folded) = block.folded else { return false; };
        self.toggles.insert(block.key.clone(), !folded);
        true
    }
    pub fn toggle_digit(&mut self, blocks: &[Block], digit: usize) -> bool {
        blocks.iter().rev().filter(|b| b.folded.is_some()).nth(digit).is_some_and(|b| self.toggle(b))
    }

    // Kitty stores image definitions separately on the primary and alternate screen.
    pub fn invalidate_images(&mut self) {
        if !self.kitty || self.pictures.is_empty() { return; }
        for p in self.pictures.values_mut().flatten() { p.width = 0; }
        self.cache.clear();
    }

    fn image(&mut self, payload: String, width: u16) -> (String, Vec<String>) {
        let picture = self.pictures.entry(payload.clone()).or_insert_with(|| {
            kitty::Image::decode(&payload).map(|img| Picture { img, id: (uuid::Uuid::new_v4().as_u128() as u32 & 0xffffff).max(1), width: 0, grid: String::new()
            })
        });
        let Some(p) = picture else { return ("[invalid image]".into(), wrap("[invalid image]", width)); };
        let (w, h) = p.img.size();
        let label = format!("[image {w}x{h}px]");
        if !self.kitty { return (label.clone(), wrap(&label, width)); }
        let cols = width.clamp(1, 40);
        if p.width != cols {
            let (transmit, grid) = p.img.render(p.id, cols, self.tmux);
            self.transmissions.push_str(&transmit);
            p.grid = grid;
            p.width = cols;
        }
        (label, wrap(&p.grid, width))
    }

    fn cell(&mut self, c: &Cell, width: u16) -> Vec<Part> {
        let (mode, source) = (c.input_mode(), c.input_text());
        let mut rows = match mode {
            "code" => mdhtml2term::highlight(&source, "python", width), "note" => mdhtml2term::render(&source, width), _ => wrap(&source, width)
        };
        if rows.is_empty() { rows.push(String::new()); }
        let mut parts = vec![Part::new(c, if mode == "prompt" { "ask" } else { "in" }, source, rows, mode, Fold::Never)];
        parts.extend(self.outputs(c, width));
        parts
    }

    fn outputs(&mut self, c: &Cell, width: u16) -> Vec<Part> {
        if c.kind() == "prompt" { return reply_parts(c, width); }
        let outputs = c.outputs();
        let mut parts = vec![];
        for (i, run) in outputs.chunk_by(|a, b| a["output_type"] == "stream" && b["output_type"] == "stream" && a["name"] == b["name"]).enumerate() {
            let o = &run[0];
            let typ = o["output_type"].as_str().unwrap_or_default();
            let (kind, src, rows, fold) = match typ {
                "stream" => {
                    let s: String = run.iter().map(|o| text_str(&o["text"])).collect();
                    let s = s.trim_end_matches('\n');
                    if s.is_empty() { continue; }
                    let rows = if o["name"] == "stderr" { wrap(&format!("\x1b[31m{s}\x1b[0m"), width) } else { wrap(s, width) };
                    ("out", plain(s), rows, Fold::Tall)
                }
                "error" => {
                    let s = o["traceback"].as_array().filter(|a| !a.is_empty()).map(|a| a.iter().map(text_str).collect::<Vec<_>>().join("\n"))
                        .unwrap_or_else(|| format!("{}: {}", text_str(&o["ename"]), text_str(&o["evalue"])));
                    ("error", plain(&s), wrap(&s, width), Fold::Never)
                }
                "display_data" | "execute_result" => {
                    let data = &o["data"];
                    if let Some(img) = image_payload(o) {
                        // A cell can both display a figure and return it.
                        let displayed = |o: &Value| o["output_type"] == "display_data" && image_payload(o).as_ref() == Some(&img);
                        if typ == "execute_result" && outputs.iter().any(displayed) { continue; }
                        let (src, rows) = self.image(img, width);
                        ("image", src, rows, Fold::Never)
                    } else if let Some(md) = data.get("text/markdown") {
                        let s = text_str(md);
                        let rows = mdhtml2term::render(&s, width);
                        ("out", s, rows, Fold::Tall)
                    } else if let Some(text) = data.get("text/plain") {
                        let s = text_str(text);
                        ("out", plain(&s), wrap(&s, width), Fold::Tall)
                    } else if let Some(html) = data.get("text/html") {
                        let rows = mdhtml2term::render_html(&text_str(html), width);
                        ("out", plain(&rows.join("\n")), rows, Fold::Tall)
                    } else {
                        let Some(mime) = data.as_object().and_then(|d| d.keys().next()) else { continue };
                        let s = format!("[{mime}]");
                        let rows = wrap(&s, width);
                        ("out", s, rows, Fold::Never)
                    }
                }
                _ => continue,
            };
            if !rows.is_empty() { parts.push(Part::new(c, &format!("out{i}"), src, rows, kind, fold)); }
        }
        parts
    }

    /// The plain text of each of `c`'s outputs, for output that isn't a terminal.
    pub fn output_text(&mut self, c: &Cell) -> String { self.outputs(c, 80).into_iter().map(|p| p.source).collect::<Vec<_>>().join("\n") }

    pub fn render(&mut self, view: &View, cols: u16, rows: u16) -> Vec<Block> {
        let gutter = cols > 4;
        let width = if gutter { cols - 4 } else { cols.max(1) };
        let threshold = usize::from((rows / 2).min(rows.saturating_sub(5)).max(3));
        let mut old = mem::take(&mut self.cache);
        for c in &view.cells {
            let key = (c.revision, width);
            let parts = old.remove(&key).unwrap_or_else(|| self.cell(c, width));
            self.cache.insert(key, parts);
        }
        let mut blocks = vec![];
        let mut digits = '0'..='9';
        for p in view.cells.iter().flat_map(|c| &self.cache[&(c.revision, width)]).rev() {
            let n = p.rows.len();
            let folded = (n > 1).then(|| self.toggles.get(&p.key).copied().unwrap_or(p.fold == Fold::Tool || p.fold == Fold::Tall && n > threshold));
            let digit = folded.and_then(|_| digits.next()).unwrap_or(p.glyph);
            let rows = if folded == Some(true) { vec![p.summary(width)] } else { p.rows.clone() };
            let text = rows.into_iter().enumerate().map(|(i, row)| {
                if !gutter { row }
                else if i == 0 { format!("\x1b[{}m{}{digit}{} \x1b[0m{row}", p.color, p.glyph, p.glyph) }
                else { format!("\x1b[2m··· \x1b[0m{row}") }
            }).collect::<Vec<_>>().join("\n");
            blocks.push(Block { key: p.key.clone(), cell: Some(p.cell.clone()), source: p.source.clone(), output: p.output, text, folded, gutter });
        }
        blocks.reverse();
        for (i, (anchor, message)) in view.notices.iter().enumerate().rev() {
            let after = anchor.as_ref().and_then(|id| blocks.iter().rposition(|b| b.cell.as_ref() == Some(id))).map_or(0, |n| n + 1);
            let text = wrap(&format!("\x1b[33m{message}\x1b[0m"), cols).join("\n");
            blocks.insert(after, Block { key: format!("notice:{i}"), cell: None, source: message.clone(), output: false, text, folded: None, gutter: false });
        }
        blocks
    }
}

/// A reply's prose, code and tool calls. The section still being written is dim and unformatted.
fn reply_parts(c: &Cell, width: u16) -> Vec<Part> {
    let reply = c.reply();
    let sections = mdhtml2term::sections(&reply, width);
    let last = sections.len().saturating_sub(1);
    sections.into_iter().enumerate().filter_map(|(i, section)| {
        if section.code {
            match reply::parse(&section.source).as_slice() {
                [reply::Block::Tool(t)] => {
                    let (mut src, result) = (tool_call(&t.name, &t.args), value_text(&t.result));
                    let mut rows = wrap(&format!("\x1b[1m{src}\x1b[0m"), width);
                    if !result.is_empty() {
                        rows.extend(wrap(&format!("\x1b[2m{result}\x1b[0m"), width));
                        src += &format!("\n{result}");
                    }
                    return Some(Part::new(c, &format!("tool:{}", t.id), src, rows, "tool", Fold::Tool));
                }
                [] => return None,
                _ => (),
            }
        }
        let src = section.source.trim_end_matches('\n');
        let pending = c.streaming() && i == last;
        let rows = if pending { wrap(&format!("\x1b[2m{src}"), width) } else { section.rows };
        let fold = if section.code || pending { Fold::Tall } else { Fold::Never };
        (!rows.is_empty()).then(|| Part::new(c, &format!("r{i}"), src.into(), rows, "reply", fold))
    }).collect()
}

fn image_payload(o: &Value) -> Option<String> {
    let data = &o["data"];
    let mut s = text_str(data.get("image/png").or_else(|| data.get("image/jpeg"))?);
    s.retain(|c| !c.is_ascii_whitespace());
    Some(s)
}

fn value_text(v: &Value) -> String { match v { Value::Null => String::new(), Value::String(s) => s.clone(), _ => v.to_string() } }

fn tool_call(name: &str, args: &Value) -> String {
    let fields = args.as_object().into_iter().flatten().map(|(k, v)| {
        let s = value_text(v).replace('\n', "\\n");
        let mut value: String = s.chars().take(40).collect();
        if value.len() < s.len() { value.push('…'); }
        format!("{k}={value}")
    }).collect::<Vec<_>>();
    format!("{name}({})", fields.join(", "))
}
