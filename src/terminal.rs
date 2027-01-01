use std::{borrow::Cow, collections::{HashSet, VecDeque}, future::Future, mem, pin::Pin, time::Duration};

use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use teleprint::{
    Entry, Hit, Transcript, tty::{Event, KeyCode as K, KeyEvent, KeyEventKind, KeyModifiers as M, MouseButton, MouseEvent, MouseEventKind, Tty, cursor_position}
};
use tokio::io::{AsyncBufReadExt, BufReader};

use crate::{browser::{Action, Browser, Edit, Focus}, display::{Block, Display}, editor::Draft, gateway::Session, suggestions::Suggestion, view::{Cell, View}};

const HELP: &str = "Alt-C code  Alt-P prompt  Alt-S shell  .prompt  ;code  !shell  Ctrl-T transcript  Ctrl-C interrupt\n:note TEXT   :run / :skip / :delete / :edit / :retry ID   :quit";
const SPINNER: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

struct Input { header: Value, prompt: String, password: bool, draft: Draft }
struct Query { id: String, source: String, pos: usize, enter: bool }
type Fim = Pin<Box<dyn Future<Output = Result<Option<String>>> + Send>>;
struct ModeBar { row: usize, hits: Vec<(std::ops::Range<usize>, &'static str)> }
impl ModeBar {
    fn mode_at(&self, row: usize, col: u16) -> Option<&'static str> {
        self.hits.iter().find(|(cols, _)| row == self.row && cols.contains(&col.into())).map(|(_, mode)| *mode)
    }
}
/// A command for the notebook's shell. A new shell first asks the kernel for its directory, and `cwd_request` is that request until its reply.
struct ShellCmd { text: String, target: Option<String>, cwd_request: Option<String> }

enum Reply { Pending, Ok, Failed(Option<(String, String)>) }
struct Run { cell: String, id: String, reply: Reply, idle: bool, unanswered: Option<String> }

impl Run {
    async fn start(s: &mut Session, cell: String, unanswered: Option<String>) -> Result<Self> {
        let id = s.execute(&cell).await.with_context(|| format!("saved cell {cell}, but could not send its execute request"))?;
        Ok(Self { cell, id, reply: Reply::Pending, idle: false, unanswered })
    }

    fn unreported_error(&self, view: &View) -> Option<String> {
        let Reply::Failed(Some((name, value))) = &self.reply else { return None };
        let shown = view.get(&self.cell).is_some_and(|c| {
            c.outputs().iter().any(|o| o["output_type"] == "error" && o["ename"] == name.as_str() && o["evalue"] == value.as_str())
                || (c.kind() == "prompt" && name == "KeyboardInterrupt" && c.reply().contains(aihist::reply::INTERRUPTED))
        });
        (!shown).then(|| format!("{name}: {value}"))
    }
}

fn route<'a>(line: &'a str, mode: &'static str) -> (&'static str, Cow<'a, str>) {
    if mode == "note" { return (mode, line.into()); }
    let s = line.trim_start();
    match s.as_bytes().first() {
        Some(b'.') if mode != "prompt" => ("prompt", s[1..].into()), Some(b';') if mode != "code" => ("code", line.replacen(';', "", 1).into()),
        Some(b'!') if mode != "shell" && !s[1..].trim().is_empty() => ("shell", s[1..].into()), Some(b'%') => ("code", line.into()), _ => (mode, line.into())
    }
}

fn literal_note(source: &str) -> Option<String> {
    use rustpython_parser::{Parse, ast::{Constant, Expr, Stmt, Suite}};
    if !source.contains(['\'', '"']) { return None; }
    let mut stmts = Suite::parse(source, "<input>").ok()?;
    if stmts.len() != 1 { return None; }
    let Stmt::Expr(stmt) = stmts.pop()? else { return None };
    let Expr::Constant(expr) = *stmt.value else { return None };
    match expr.value { Constant::Str(s) => Some(s), _ => None }
}

fn push_span(out: &mut String, text: &str, style: &str, continuation: &str) {
    for (i, line) in text.split('\n').enumerate() {
        if i > 0 { out.push_str(continuation); }
        if line.is_empty() { continue; }
        out.push_str(style);
        out.extend(line.chars().filter(|&c| c == '\t' || !c.is_control()));
        if !style.is_empty() { out.push_str("\x1b[0m"); }
    }
}

struct App {
    dirty_code: HashSet<String>, view: View, draft: Draft, mode: &'static str, busy: Option<Run>, shell: Option<ShellCmd>, edit: Option<(String, Edit)>,
    query: Option<Query>, queued: VecDeque<Event>, suggestion: Suggestion, fim: Option<Fim>, input: Option<Input>, history: Option<(usize, String)>,
    browse: Option<Browser>, fence_index: Option<(String, usize)>, context: Option<String>, spin: usize
}

impl Input {
    /// The prompt with the answer so far, which a password hides, and the cursor's position
    fn line(&self) -> (String, usize) {
        let Self { prompt, draft, .. } = self;
        if !self.password { return (format!("{prompt}{}", draft.text), prompt.len() + draft.pos); }
        (prompt.clone() + &"•".repeat(draft.text.chars().count()), prompt.len() + draft.cursor() * '•'.len_utf8())
    }
}

fn text<'a>(v: &'a Value, field: &str) -> &'a str { v[field].as_str().unwrap_or_default() }
fn message_type(m: &Value) -> &str { m["header"]["msg_type"].as_str().or(m["msg_type"].as_str()).unwrap_or_default() }

impl App {
    fn set_mode(&mut self, mode: &'static str) {
        (self.history, self.edit, self.query, self.fim, self.suggestion) = (None, None, None, None, Suggestion::None);
        self.mode = mode;
    }

    /// Whether an `Enter` is waiting for the kernel to say that the code is complete
    fn submitting(&self) -> bool { self.query.as_ref().is_some_and(|q| q.enter) }

    fn new(cells: &[Value]) -> Self {
        Self { view: View::new(cells), dirty_code: HashSet::new(), mode: "code", draft: Draft::default(), busy: None, shell: None, edit: None, query: None,
            input: None, history: None, browse: None, context: None, queued: VecDeque::new(), suggestion: Suggestion::None, fim: None, fence_index: None,
            spin: 0 }
    }

    async fn input(&mut self, s: &mut Session, kind: &str, content: &str, replace: Option<String>) -> Result<()> {
        if kind == "shell" {
            ensure!(s.interactive, "an interactive shell needs a TTY; use :code !command for kernel-captured shell output");
            ensure!(replace.is_none() || !content.trim().is_empty(), "empty shell command");
            let cwd_request = if s.shell.is_none() { Some(s.request_cwd().await?) } else { None };
            self.shell = Some(ShellCmd { text: content.into(), target: replace, cwd_request });
        } else {
            let cell = s.save_input(kind, content, replace.as_deref()).await?;
            if matches!(kind, "code" | "prompt") { self.busy = Some(Run::start(s, cell, (kind == "prompt").then(|| content.into())).await?); }
        }
        Ok(())
    }

    fn begin_edit(&mut self, id: &str, edit: Edit) -> Result<()> {
        let runnable = |c: &Cell| matches!(c.input_mode(), "code" | "prompt" | "shell");
        let cell = if edit == Edit::Retry && id.is_empty() { self.view.cells.iter().rev().find(|c| runnable(c)).context("no runnable input to recall")? }
        else { self.resolve(id)? };
        ensure!(edit != Edit::Retry || runnable(cell), "only code, prompts and shell commands can be retried");
        let edit = if edit == Edit::Reply && cell.kind() != "prompt" { Edit::Source } else { edit };
        let (id, mode) = (cell.id().to_owned(), cell.input_mode());
        self.draft.set(if edit == Edit::Reply { cell.reply() } else { cell.input_text() });
        self.mode = mode;
        self.edit = Some((id, edit));
        if let Some(b) = &mut self.browse { b.focus = Focus::Compose; }
        Ok(())
    }
    async fn submit(&mut self, s: &mut Session, line: &str) -> Result<bool> {
        if self.edit.is_none() && line.starts_with(':') {
            let (first, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            match first {
                ":quit" => return Ok(true),
                ":help" => self.view.notice(HELP),
                ":shell" => self.input(s, "shell", rest, None).await?,
                ":code" | ":prompt" | ":note" => {
                    let kind = match first { ":code" => "code", ":prompt" => "prompt", _ => "note" };
                    if rest.trim().is_empty() { self.set_mode(kind); } else { self.input(s, kind, rest, None).await?; }
                }
                ":retry" => self.begin_edit(rest.trim(), Edit::Retry)?,
                ":edit" => self.begin_edit(rest.trim(), Edit::Source)?,
                ":skip" => s.toggle_skip(self.resolve(rest.trim())?.id()).await?,
                ":delete" => s.delete(self.resolve(rest.trim())?.id()).await?,
                ":run" => {
                    let cell = self.resolve(rest.trim())?;
                    ensure!(matches!(cell.input_mode(), "code" | "prompt"), "only code or prompts can be run by ID");
                    self.busy = Some(Run::start(s, cell.id().into(), (cell.kind() == "prompt").then(|| cell.input_text())).await?);
                }
                _ => bail!("unknown command {first}; :help lists commands"),
            }
        } else if let Some((id, edit)) = &self.edit && *edit != Edit::Retry {
            let fields = if *edit == Edit::Reply { json!({"output": line}) }
            else if self.mode == "shell" { json!({"content": format!("!{line}")}) }
            else { json!({"content": line}) };
            s.update(id, fields, false).await?;
            self.edit = None;
        } else if !line.trim().is_empty() {
            let (kind, content) = route(line, self.mode);
            let replace = self.edit.as_ref().filter(|_| kind == self.mode).map(|(id, _)| id.clone());
            if kind == "code" && let Some(note) = literal_note(&content) { self.input(s, "note", &note, replace).await?; }
            else if !content.trim().is_empty() { self.input(s, kind, &content, replace).await?; }
            self.edit = None;
        }
        Ok(false)
    }

    fn resolve(&self, id: &str) -> Result<&Cell> {
        if id.is_empty() { return self.view.cells.last().ok_or_else(|| anyhow!("the notebook is empty")); }
        if let Some(cell) = self.view.get(id) { return Ok(cell); }
        let mut found = self.view.cells.iter().filter(|c| c.id().starts_with(id));
        let cell = found.next().ok_or_else(|| anyhow!("no cell matches {id}"))?;
        ensure!(found.next().is_none(), "ambiguous cell ID {id}");
        Ok(cell)
    }

    fn history(&mut self, up: bool) {
        if !up && self.history.is_none() { return; }
        let mut seen = HashSet::new();
        let choices: Vec<_> =
            self.view.cells.iter().rev().filter(|c| c.input_mode() == self.mode).map(Cell::input_text).filter(|s| seen.insert(s.clone())).collect();
        let (n, old) = self.history.get_or_insert_with(|| (0, self.draft.text.clone()));
        *n = (if up { *n + 1 } else { n.saturating_sub(1) }).min(choices.len());
        self.draft.set(if *n == 0 { old.clone() } else { choices[*n - 1].clone() });
    }

    fn ghost(&self) -> Option<String> {
        if let Suggestion::Ghost(s) = &self.suggestion { return Some(s.clone()); }
        if !matches!(self.suggestion, Suggestion::None) || self.draft.text.is_empty() || self.draft.pos != self.draft.text.len() || self.edit.is_some() {
            return None;
        }
        self.view.cells.iter().rev().filter(|c| c.input_mode() == self.mode)
            .find_map(|c| c.input_text().strip_prefix(&self.draft.text)?.lines().next().filter(|s| !s.is_empty()).map(str::to_owned))
    }

    fn mode_bar(&self, row: usize) -> (String, ModeBar) {
        let spin = if self.busy.is_some() { SPINNER[self.spin] } else { ' ' };
        let mut bar = format!("\x1b[33m{spin} \x1b[0;2m");
        let mut col = 2;
        let mut hits = Vec::new();
        for (mode, label) in [("code", "Alt-C code"), ("prompt", "Alt-P prompt"), ("shell", "Alt-S shell")] {
            let end = col + label.len() + 2;
            hits.push((col..end, mode));
            bar += &if mode == self.mode { format!("\x1b[4m[{label}]\x1b[24m") } else { format!(" {label} ") };
            bar += "  ";
            col = end + 2;
        }
        if self.busy.is_none() && let Some(ctx) = &self.context { bar += ctx; }
        bar.truncate(bar.trim_end().len());
        bar += "\x1b[0m";
        (bar, ModeBar { row, hits })
    }

    fn hint(&self) -> Option<String> {
        if let Some((id, edit)) = &self.edit {
            return Some(match edit {
                Edit::Retry => format!("retry {id} (discards later cells)"), Edit::Reply => format!("edit reply {id}"), Edit::Source => format!("edit {id}")
            });
        }
        if self.shell.is_some() { return Some("opening shell; Ctrl-C cancels".into()); }
        (self.mode == "note").then(|| "[note]".into())
    }

    /// The rows below the transcript and the cursor's position in them
    fn tail(&self, width: u16) -> (String, usize, Option<ModeBar>) {
        if let Some(i) = &self.input { let (line, pos) = i.line(); return (line, pos, None); }
        let mut rows = self.suggestion.rows(width);
        if let Some(s) = self.hint() { rows.extend(teleprint::wrap(&format!("\x1b[33m{s}\x1b[0m"), width)); }
        let (bar, status) = self.mode_bar(rows.len());
        rows.push(teleprint::wrap(&bar, width).into_iter().next().unwrap_or_default());
        let mut tail = rows.join("\n");
        let pos = self.push_draft(&mut tail);
        (tail, pos, Some(status))
    }

    /// Adds the prompt, the draft and any ghost text. Returns the cursor's position.
    fn push_draft(&self, tail: &mut String) -> usize {
        let (glyph, color) = crate::display::input_mark(self.mode);
        *tail += &format!("\n\x1b[{color}m{glyph}{glyph}{glyph} \x1b[0m");
        let cont = format!("\n\x1b[{color}m··· \x1b[0m");
        let spans = if self.mode == "code" && !self.draft.text.starts_with(':') && route(&self.draft.text, self.mode).0 == "code" {
            mdhtml2term::highlight_spans(&self.draft.text, "python")
        } else { vec![(String::new(), self.draft.text.as_str())] };

        // Split the original source spans, not the colored or tab-expanded display.
        let (mut remaining, mut right) = (self.draft.pos, String::new());
        for (style, s) in spans {
            let n = s.len().min(remaining);
            push_span(tail, &s[..n], &style, &cont);
            push_span(&mut right, &s[n..], &style, &cont);
            remaining -= n;
        }
        let pos = tail.len();
        if let Some(ghost) = self.ghost() { push_span(tail, &ghost, "\x1b[2m", &cont); }
        *tail += &right;
        pos
    }

    async fn send_draft(&mut self, s: &mut Session) -> Result<bool> {
        let line = std::mem::take(&mut self.draft.text);
        self.draft.pos = 0;
        self.history = None;
        let edit_in_place = matches!(self.edit, Some((_, Edit::Reply | Edit::Source)));
        let result = self.submit(s, &line).await;
        if result.is_err() { self.draft.set(line); }
        else if edit_in_place && let Some(b) = &mut self.browse { b.focus = Focus::Browse; }
        else { self.browse = None; }
        result
    }

    async fn refresh_code(&mut self, s: &Session) -> Result<bool> {
        let dirty = std::mem::take(&mut self.dirty_code);
        let ids: Vec<_> = dirty.iter().map(String::as_str).collect();
        Ok(self.view.code_outputs(s.code_outputs(&ids).await?))
    }

    /// Drops what was waiting for a kernel that has gone, and says why.
    fn kernel_lost(&mut self, notice: String) {
        (self.shell, self.query, self.input) = (None, None, None);
        if let Some(r) = &mut self.busy { (r.reply, r.idle) = (Reply::Failed(None), true); }
        self.view.notice(notice);
    }

    /// Uses the kernel's answer about the draft, unless the draft has changed since.
    async fn answer(&mut self, s: &mut Session, kind: &str, c: &Value) -> Result<bool> {
        let q = self.query.take().unwrap();
        if self.draft.text != q.source || self.draft.pos != q.pos { return Ok(false); }
        match kind {
            "is_complete_reply" if c["status"] == "incomplete" => {
                self.draft.insert("\n");
                if self.queued.is_empty() { self.draft.insert(text(c, "indent")); }
            }
            "is_complete_reply" => { self.send_draft(s).await?; }
            "complete_reply" => self.suggestion = Suggestion::completions(c, &mut self.draft),
            "inspect_reply" => self.suggestion = Suggestion::inspection(c),
            _ => (),
        }
        Ok(true)
    }

    /// Applies a gateway message. Returns whether to redraw, and the run that it finished.
    async fn message(&mut self, s: &mut Session, m: &Value) -> Result<(bool, Option<Run>)> {
        if let Some(warning) = crate::gateway::notice(m) { self.view.notice(warning); return Ok((true, None)); }
        if let Some(id) = self.view.dirty_code(m) { self.dirty_code.insert(id.into()); }
        let applied = self.view.apply(m);
        let parent = text(&m["parent_header"], "msg_id");
        let c = &m["content"];
        let own = self.busy.as_mut().filter(|r| r.id == parent);
        let redraw = match (text(m, "channel"), message_type(m)) {
            ("iopub", "stream") if c["name"] == "markdown" && !text(c, "text").is_empty() => { if let Some(r) = own { r.unanswered = None; } false }
            ("iopub", "status") if c["execution_state"] == "idle" => { if let Some(r) = own { r.idle = true; } false }
            ("iopub", "status") if c["execution_state"] == "dead" || c["execution_state"] == "restarting" => {
                self.kernel_lost(format!("Kernel {}", text(c, "execution_state")));
                true
            }
            ("iopub", "execution_lost") => {
                self.view.reload(&s.cells().await?);
                self.kernel_lost(format!("{}; request not replayed", text(c, "error")));
                true
            }
            ("shell", "execute_reply") if let Some(cmd) = self.shell.as_mut().filter(|cmd| cmd.cwd_request.as_deref() == Some(parent)) => {
                match crate::gateway::reply_cwd(c) {
                    Ok(cwd) => (s.cwd, cmd.cwd_request) = (cwd.into(), None),
                    Err(e) => {
                        self.shell = None;
                        self.view.notice(format!("Could not open shell in kernel's directory: {e}"));
                    }
                }
                true
            }
            ("shell", "execute_reply") => {
                if let Some(r) = own {
                    r.unanswered = None;
                    r.reply = if c["status"] == "ok" { Reply::Ok } else {
                        Reply::Failed(c["ename"].as_str().filter(|name| !name.is_empty()).map(|name| (name.to_owned(), text(c, "evalue").into())))
                    };
                    if self.view.get(&r.cell).is_some_and(|cell| cell.kind() == "prompt") {
                        let ctx = &m["metadata"]["context"];
                        self.context = ctx["input_tokens"].as_u64().zip(ctx["max_input_tokens"].as_u64().filter(|&n| n != 0))
                            .map(|(used, max)| format!("ctx {used}/{max} ({}%)", u128::from(used) * 100 / u128::from(max)));
                    }
                }
                false
            }
            ("shell", kind) if self.query.as_ref().is_some_and(|q| q.id == parent) => self.answer(s, kind, c).await?,
            ("stdin", "input_request") => {
                self.browse = None;
                self.input =
                    Some(Input { header: m["header"].clone(), prompt: text(c, "prompt").into(), password: c["password"] == true, draft: Draft::default() });
                true
            }
            _ => false,
        };
        let done = self.busy.take_if(|r| r.idle && !matches!(r.reply, Reply::Pending));
        if let Some(run) = &done {
            self.input = None;
            if !self.dirty_code.is_empty() { self.refresh_code(s).await?; }
            if let Some(message) = run.unreported_error(&self.view) { self.view.notice(message); }
        }
        Ok((applied || redraw || done.is_some(), done))
    }

    /// Opens the channels again after `err` and reloads the notebook. Requests aren't sent again.
    async fn reconnect(&mut self, s: &mut Session, err: anyhow::Error) -> Result<()> {
        s.reconnect().await.map_err(|e| anyhow!("{err}; could not reconnect: {e}"))?;
        self.view.reload(&s.cells().await?);
        self.dirty_code.clear();
        let model = s.model().await?;
        self.busy = self.busy.take().and_then(|mut r| {
            model["executions"].as_array()?.iter().find(|e| e["id"] == r.id)?;
            // The shell reply may have fallen in the gap. This execution's idle still follows the save.
            if matches!(r.reply, Reply::Pending) { r.reply = Reply::Ok; }
            r.unanswered = None;
            Some(r)
        });
        (self.query, self.shell, self.input) = (None, None, None);
        self.queued.clear();
        self.view.notice("Reconnected. Notebook reloaded; no request was replayed.");
        Ok(())
    }

    fn paste(&mut self, text: &str) {
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        if let Some(i) = &mut self.input { i.draft.insert(&text); }
        else if self.submitting() {
            self.queued.push_back(Event::Paste(text));
        } else if let Some(Focus::Search(term)) = self.browse.as_mut().map(|b| &mut b.focus) { term.push_str(&text); } else {
            if let Some(b) = &mut self.browse { b.focus = Focus::Compose; }
            self.draft.insert(&text);
            (self.history, self.query) = (None, None);
        }
        (self.suggestion, self.fim) = (Suggestion::None, None);
    }
}

fn edit_key(d: &mut Draft, k: KeyEvent) {
    match (k.modifiers, k.code) {
        (M::CONTROL, K::Char('a')) | (_, K::Home) => d.pos = 0, (M::CONTROL, K::Char('e')) | (_, K::End) => d.pos = d.text.len(),
        (M::CONTROL, K::Char('b')) | (_, K::Left) => d.left(), (M::CONTROL, K::Char('f')) | (_, K::Right) => d.right(),
        (M::ALT, K::Char('b' | 'f')) => d.pos = d.word(k.code == K::Char('b')),
        (M::CONTROL, K::Char('w')) | (M::ALT, K::Backspace) => d.cut(d.word(true), d.pos), (M::CONTROL, K::Char('u')) => d.cut(0, d.pos),
        (M::CONTROL, K::Char('k')) => d.cut(d.pos, d.text.len()), (M::CONTROL, K::Char('y')) => d.yank(), (_, K::Backspace) => d.backspace(),
        (M::CONTROL, K::Char('d')) | (_, K::Delete) => d.delete(),
        (m, K::Char(c)) if !m.intersects(M::CONTROL | M::ALT) => d.insert(c.encode_utf8(&mut [0; 4])), _ => ()
    }
}

impl App {
    /// `Ctrl-C`: interrupts the kernel if it's working, and otherwise clears the draft.
    async fn cancel(&mut self, s: &Session) -> Result<()> {
        (self.shell, self.suggestion) = (None, Suggestion::None);
        self.queued.clear();
        if self.busy.is_none() && self.input.is_none() { (self.draft, self.edit, self.query) = (Draft::default(), None, None); return Ok(()); }
        s.interrupt().await?;
        if self.input.take().is_none() && self.draft.text.is_empty() && self.edit.is_none()
            && let Some(prompt) = self.busy.as_mut().and_then(|r| r.unanswered.take()) {
                self.mode = "prompt";
                self.draft.set(prompt);
            }
        Ok(())
    }

    /// Handles a key. Returns true to quit.
    async fn key(&mut self, s: &mut Session, screen: &mut Screen, k: KeyEvent) -> Result<bool> {
        if k.kind == KeyEventKind::Release { return Ok(false); }
        self.fim = None;
        if !matches!(k.code, K::Up | K::Down) { self.history = None; }
        if k.modifiers == M::CONTROL && k.code == K::Char('c') { self.cancel(s).await?; return Ok(false); }
        if let Some(i) = &mut self.input {
            if k.code == K::Enter {
                s.input_reply(&i.header, &i.draft.text).await?;
                self.input = None;
            } else { edit_key(&mut i.draft, k); }
            return Ok(false);
        }
        if self.submitting() { self.queued.push_back(Event::Key(k)); return Ok(false); }
        let composing = self.browse.as_ref().is_none_or(|b| matches!(b.focus, Focus::Compose));
        if composing {
            if matches!(k.code, K::Tab | K::BackTab) && self.suggestion.cycle(k.code == K::BackTab, &mut self.draft) { return Ok(false); }
            if k.code == K::Enter && matches!(self.suggestion, Suggestion::Menu { .. }) { self.suggestion = Suggestion::None; return Ok(false); }
            if (matches!(k.code, K::Right | K::End) || (k.modifiers == M::CONTROL && k.code == K::Char('e'))) && let Some(g) = self.ghost() {
                self.draft.insert(&g);
                self.suggestion = Suggestion::None;
                return Ok(false);
            }
        }
        self.suggestion = Suggestion::None;
        let fold = match (k.modifiers, k.code) { (M::CONTROL, K::Char('o')) => Some(0), (M::ALT, K::Char(c)) => c.to_digit(10), _ => None };
        if let Some(i) = fold { screen.display.toggle_digit(&screen.blocks, i as usize); return Ok(false); }
        if k.modifiers == M::CONTROL && k.code == K::Char('t') {
            self.browse = self.browse.is_none().then(Browser::default);
            if self.edit.is_some() && let Some(b) = &mut self.browse { b.focus = Focus::Compose; }
            return Ok(false);
        }
        if let Some(b) = &mut self.browse && !composing {
            match b.key(&screen.blocks, k) {
                Action::Type => { b.focus = Focus::Compose; return self.compose(s, &mut screen.tty, k).await; } Action::Leave => self.browse = None,
                Action::Toggle(i) => { screen.display.toggle(&screen.blocks[i]); } Action::Skip(id) => s.toggle_skip(&id).await?,
                Action::Edit(id, edit) if self.busy.is_none() => self.begin_edit(&id, edit)?,
                Action::Copy(source) => screen.tty.write(&format!("\x1b]52;c;{}\x07", STANDARD.encode(source)))?, Action::Stay | Action::Edit(..) => ()
            }
            return Ok(false);
        }
        self.compose(s, &mut screen.tty, k).await
    }

    /// The runnable fences of the latest reply, with its cell's ID
    async fn fences(&self, s: &Session) -> Result<(String, Vec<String>)> {
        let Some(cell) = self.view.cells.iter().rev().find(|c| c.kind() == "prompt") else { return Ok(Default::default()) };
        Ok((cell.id().into(), s.fences(cell.id()).await?))
    }

    async fn compose(&mut self, s: &mut Session, tty: &mut Tty, k: KeyEvent) -> Result<bool> {
        match (k.modifiers, k.code) {
            (M::CONTROL, K::Char('d')) if self.draft.text.is_empty() => return Ok(true),
            (M::ALT, K::Char('p')) => self.set_mode("prompt"),
            (M::ALT, K::Char('c')) => self.set_mode("code"),
            (M::ALT, K::Char('s')) => self.set_mode("shell"),
            (M::ALT, K::Char('r')) if self.busy.is_none() => self.begin_edit("", Edit::Retry)?,
            (_, K::F(2)) if self.busy.is_none() && self.shell.is_none() => {
                self.browse = None;
                edit_external(tty, &mut self.draft, self.mode)?;
            }
            (_, K::Esc) => {
                if let Some(b) = &mut self.browse { b.focus = Focus::Browse; }
                if let Some((_, edit)) = self.edit.take() && edit != Edit::Retry { self.draft.set(String::new()); }
                self.query = None;
            }
            (M::ALT, K::Enter) => self.draft.insert("\n"),
            (_, K::Enter) if self.busy.is_none() && self.query.is_none() && self.shell.is_none() => {
                let (kind, code) = route(&self.draft.text, self.mode);
                if kind == "code" && self.edit.is_none() && !self.draft.text.starts_with(':') && !code.trim().is_empty() {
                    let id = s.is_complete(&code).await?;
                    self.query = Some(Query { id, source: self.draft.text.clone(), pos: self.draft.pos, enter: true });
                } else { return self.send_draft(s).await; }
            }
            (_, K::Tab | K::BackTab) if self.busy.is_none() => {
                let id = if k.code == K::Tab { s.complete(&self.draft.text, self.draft.cursor()).await? }
                else { s.inspect(&self.draft.text, self.draft.cursor()).await? };
                self.query = Some(Query { id, source: self.draft.text.clone(), pos: self.draft.pos, enter: false });
            }
            (M::ALT, K::Char('.')) if self.busy.is_none() => {
                let (pfx, sfx) = self.draft.text.split_at(self.draft.pos);
                let id = self.edit.as_ref().map_or("", |(id, _)| id);
                self.fim = Some(Box::pin(s.fim(id, self.mode, pfx, sfx)));
            }
            (m, K::Char(c)) if m.contains(M::ALT) && (c == 'W' || (m.contains(M::SHIFT) && c.is_ascii_digit()) || "!@#$%^&*(".contains(c)) => {
                let (_, fences) = self.fences(s).await?;
                if c == 'W' {
                    self.draft.insert(&fences.join("\n"));
                } else if let Some(code) = "123456789".find(c).or_else(|| "!@#$%^&*(".find(c)).and_then(|i| fences.get(i)) { self.draft.insert(code); }
            }
            (m, K::Up | K::Down) if m.contains(M::ALT | M::SHIFT) => {
                let (id, fences) = self.fences(s).await?;
                let (n, up) = (fences.len(), k.code == K::Up);
                if n > 0 {
                    let at = self.fence_index.as_ref().filter(|(old, _)| *old == id).map_or(if up { n - 1 } else { 0 }, |(_, i)| *i);
                    let i = (at + if up { 1 } else { n - 1 }) % n;
                    self.draft.set(fences[i].clone());
                    self.fence_index = Some((id, i));
                }
            }
            (m, K::Up | K::Down) => {
                let up = k.code == K::Up;
                if m == M::ALT || !self.draft.vertical(up) { self.history(up); } else { self.history = None; }
            }
            _ => {
                edit_key(&mut self.draft, k);
                self.query = None;
            }
        }
        Ok(false)
    }
}

fn edit_external(tty: &mut Tty, draft: &mut Draft, mode: &str) -> Result<()> {
    let suffix = match mode { "code" => ".py", "shell" => ".sh", _ => ".md" };
    let file = tempfile::Builder::new().suffix(suffix).tempfile()?;
    std::fs::write(file.path(), &draft.text)?;
    let editor = std::env::var("EDITOR").unwrap_or_else(|_| "vi".into());
    // A line editor also writes to its terminal. Keep those rows away from the main transcript.
    tty.alternate(true)?;
    let status = tty.cooked(|| std::process::Command::new("sh").arg("-c").arg(format!("exec {editor} \"$1\"")).arg("ipyai-editor").arg(file.path()).status());
    tty.alternate(false)?;
    let status = status?;
    if status.success() {
        let mut source = std::fs::read_to_string(file.path())?;
        if source.ends_with('\n') { source.pop(); }
        draft.set(source);
    } else { bail!("{editor} exited with {status}"); }
    Ok(())
}

impl App {
    /// Handles a mouse event. Returns whether to redraw.
    fn mouse(&mut self, m: MouseEvent, screen: &mut Screen) -> Result<bool> {
        match m.kind {
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                let rows = if m.kind == MouseEventKind::ScrollUp { -3 } else { 3 };
                if let Some(b) = &mut self.browse { b.scroll(&screen.blocks, rows); }
                else if rows > 0 || self.input.is_some() { return Ok(false); }
                else if let Some(pane) = std::env::var_os("TMUX_PANE") {
                    let r = std::process::Command::new("tmux").args(["copy-mode", "-eu", "-t"]).arg(pane).output()?;
                    ensure!(r.status.success(), "tmux copy-mode: {}", String::from_utf8_lossy(&r.stderr).trim());
                    return Ok(false);
                } else { self.browse = Some(Browser::default()); }
            }
            MouseEventKind::Down(MouseButton::Left) if self.input.is_none() && !self.submitting() => {
                let (_, y) = cursor_position()?;
                let hit = screen.browser.as_ref().unwrap_or(&screen.main).hit(m.row as isize - y as isize);
                match (hit, &screen.bar) {
                    (Some(Hit::Block(key)), _) if m.column < 3 => {
                        return Ok(screen.blocks.iter().find(|b| b.gutter && b.key == key).is_some_and(|b| screen.display.toggle(b)));
                    }
                    (Some(Hit::Tail(row)), Some(bar)) if let Some(mode) = bar.mode_at(row, m.column) => {
                        self.set_mode(mode);
                        if let Some(b) = &mut self.browse { b.focus = Focus::Compose; }
                    }
                    (Some(Hit::Tail(row)), _) if let Some(b) = &mut self.browse => {
                        if let Some(block) = b.click(&screen.blocks, row) { screen.display.toggle(block); }
                    }
                    _ => return Ok(false),
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// The terminal and what it shows. The browser has its own transcript, on the alternate screen.
struct Screen { tty: Tty, cols: u16, rows: u16, display: Display, blocks: Vec<Block>, main: Transcript, browser: Option<Transcript>, bar: Option<ModeBar> }

impl Screen {
    fn open() -> Result<Self> {
        let mut tty = Tty::open()?;
        tty.mouse(true)?;
        let (cols, rows) = tty.size()?;
        Ok(Self { tty, cols, rows, display: Display::default(), blocks: vec![], main: Transcript::new(cols, rows), browser: None, bar: None })
    }

    /// Lays out the notebook again, for the browser if it's open.
    fn layout(&mut self, app: &App) -> Result<()> {
        if self.browser.is_some() != app.browse.is_some() {
            self.tty.alternate(app.browse.is_some())?;
            self.browser = app.browse.as_ref().map(|_| Transcript::new(self.cols, self.rows));
            self.display.invalidate_images();
        }
        self.blocks = self.display.render(&app.view, self.cols, self.rows);
        let images = mem::take(&mut self.display.transmissions);
        if !images.is_empty() { self.tty.write(&images)?; }
        Ok(())
    }

    fn draw(&mut self, app: &mut App) -> Result<()> {
        let (tail, cursor, bar) = app.tail(self.cols);
        self.bar = bar;
        let update = if let (Some(b), Some(browser)) = (&mut app.browse, &mut self.browser) {
            let (page, cursor) = b.page(&self.blocks, self.cols, self.rows, &tail, cursor);
            if let Some(bar) = &mut self.bar { bar.row += b.tail_start(); }
            browser.sync_at(self.cols, self.rows, None::<Entry>, &page, Some(cursor))
        } else {
            let blocks = self.blocks.iter().map(|b| Entry { key: &b.key, source: &b.source, text: &b.text });
            self.main.sync_at(self.cols, self.rows, blocks, &tail, Some(cursor))
        };
        Ok(self.tty.write(&update)?)
    }

    /// Gives the terminal to the notebook's shell until it detaches.
    async fn shell(&mut self, s: &mut Session, app: &mut App, cmd: ShellCmd) -> Result<()> {
        self.tty.mouse(false)?;
        if self.browser.is_some() {
            self.tty.alternate(false)?;
            app.browse = None;
        }
        let text = (!cmd.text.is_empty()).then_some(cmd.text.as_str());
        if let Err(e) = crate::shell::enter(s, &mut self.tty, text, cmd.target).await { app.view.notice(format!("{e:#}")); }
        self.tty.mouse(true)?;
        (self.cols, self.rows) = self.tty.size()?;
        Ok(())
    }
}

async fn interactive(s: &mut Session, mut app: App) -> Result<()> {
    let mut screen = Screen::open()?;
    let mut redraw = true;
    let mut ticks = tokio::time::interval(Duration::from_millis(100));
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut next_refresh = tokio::time::Instant::now();
    loop {
        if let Some(cmd) = app.shell.take_if(|cmd| cmd.cwd_request.is_none()) {
            screen.shell(s, &mut app, cmd).await?;
            redraw = true;
        }
        if redraw {
            screen.layout(&app)?;
            screen.draw(&mut app)?;
        }
        redraw = true;
        let queued = if app.submitting() { None } else { app.queued.pop_front() };
        let event = if let Some(event) = queued { event } else {
            tokio::select! {
                _ = ticks.tick(), if app.busy.is_some() && app.input.is_none() => {
                    app.spin = (app.spin + 1) % SPINNER.len();
                    screen.draw(&mut app)?;
                    redraw = false;
                    continue;
                }
                _ = tokio::time::sleep_until(next_refresh), if !app.dirty_code.is_empty() => {
                    redraw = app.refresh_code(s).await?;
                    next_refresh = tokio::time::Instant::now() + Duration::from_millis(16);
                    continue;
                }
                suggestion = async { app.fim.as_mut().unwrap().await }, if app.fim.is_some() => {
                    app.fim = None;
                    match suggestion { Ok(Some(s)) => app.suggestion = Suggestion::Ghost(s), Ok(None) => (), Err(e) => app.view.notice(e.to_string()) }
                    continue;
                }
                msg = s.next() => {
                    redraw = match msg { Ok(msg) => app.message(s, &msg).await?.0, Err(err) => { app.reconnect(s, err).await?; true } };
                    continue;
                }
                event = screen.tty.events.next() => event?,
            }
        };
        match event {
            Event::Key(k) => match app.key(s, &mut screen, k).await { Ok(true) => break, Ok(false) => (), Err(e) => app.view.notice(format!("{e:#}")) },
            Event::Mouse(m) => match app.mouse(m, &mut screen) { Ok(dirty) => redraw = dirty, Err(e) => app.view.notice(format!("{e:#}")) },
            Event::Paste(text) => app.paste(&text), Event::Resize(w, h) => (screen.cols, screen.rows) = (w, h), _ => redraw = false
        }
    }
    screen.tty.alternate(false)?;
    screen.tty.write(&screen.main.finish())?;
    Ok(())
}

async fn batch(s: &mut Session, mut app: App) -> Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let (mut failed, mut display) = (false, Display::default());
    loop {
        tokio::select! {
            line = lines.next_line(), if app.busy.is_none() => {
                let Some(line) = line? else { break };
                if app.submit(s, &line).await? { break; }
            }
            msg = s.next() => {
                let msg = msg?;
                if let Some(done) = app.message(s, &msg).await?.1 {
                    failed |= matches!(done.reply, Reply::Failed(_));
                    if let Some(cell) = app.view.get(&done.cell) {
                        let out = if cell.kind() == "prompt" { cell.reply() } else { display.output_text(cell) };
                        if !out.is_empty() { println!("{}", teleprint::plain(out.trim_end_matches('\n'))); }
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => { if app.busy.is_some() { s.interrupt().await?; } else { break; } }
        }
        for (_, message) in app.view.notices.drain(..) { eprintln!("{message}"); }
    }
    ensure!(!failed, "a notebook execution failed");
    Ok(())
}

pub async fn run(s: &mut Session, prompt: bool) -> Result<()> {
    let mut app = App::new(&s.cells().await?);
    if prompt { app.mode = "prompt"; }
    if s.interactive { interactive(s, app).await } else { batch(s, app).await }
}
