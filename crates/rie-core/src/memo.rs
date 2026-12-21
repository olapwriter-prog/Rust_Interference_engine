//! MeMo query pipeline ("MeMo: Memory as a Model", Quek et al., arXiv:2605.15156).
//!
//! A small **Memory** model has been fine-tuned on question–answer pairs generated from a
//! document collection, so it answers short, self-contained questions about those
//! documents from its weights, with no retrieval. A larger **Executive** model never sees
//! the documents: it questions the Memory model in three stages and writes the answer.
//!
//! 1. **Grounding** (one Executive call): the question is split into atomic sub-questions,
//!    which the Memory model answers independently (no shared context between them).
//! 2. **Entity identification** (up to 7 calls): the Executive proposes candidate entities
//!    and checks them with follow-up questions until one is confirmed. A candidate whose
//!    checks keep coming back unanswered is reported to the Executive (the paper's
//!    uncertain-answer streak). Without a confirmed entity the best-ranked candidate is used
//!    as an unconfirmed guess; with no candidate at all, stage 3 is skipped.
//! 3. **Answer seeking** (up to 8 calls): with the entity fixed, the Executive asks for the
//!    facts still missing, may switch to another entity (marked unconfirmed), and decides
//!    when the evidence suffices. A **final synthesis** call then writes the answer from the
//!    Memory model's answers.
//!
//! Budgets and temperatures follow the paper's Table 14 (Executive 0.4 / 0.4 / 1.0, final
//! synthesis 0.3; Memory 0.1 / 0.1 / 0.3). The Memory model is prompted exactly as it was
//! trained: one user turn holding the question, nothing else. The paper's prompt texts are
//! not public; the instructions below implement its protocol with plain line tags (`ASK:`,
//! `CANDIDATES:`, `ENTITY:`, `NONE`, `ANSWER:`) that small local models follow reliably.

use crate::chat::{Message, Role};
use crate::engine::{Engine, GenerateParams};
use crate::error::Result;
use crate::sampler::SamplerParams;

/// A chat model the pipeline can query (an [`Engine`], or a stand-in in tests).
pub trait ChatModel {
    fn reply(&mut self, messages: &[Message], max_tokens: usize, temperature: f32) -> Result<String>;
    /// Whether `messages` plus a reply of `max_tokens` fit the context window.
    fn fits(&mut self, _messages: &[Message], _max_tokens: usize) -> bool {
        true
    }
}

/// The system prompt Qwen2.5's chat template adds when a conversation has none. Models
/// fine-tuned with that template (as the paper's memory models were) saw it in training.
const QWEN25_DEFAULT_SYSTEM: &str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";

/// A GGUF model in this process, prompted the way its own chat template would.
pub struct LocalModel<'a> {
    pub engine: &'a mut Engine,
    /// Let thinking models (templates with `enable_thinking`) reason before replying.
    /// Off by default: the reasoning is discarded anyway, and on a laptop each call
    /// would cost hundreds of extra tokens.
    pub think: bool,
    /// System prompt used when the messages have none (the template's own default).
    pub default_system: Option<String>,
}

impl<'a> LocalModel<'a> {
    pub fn new(engine: &'a mut Engine) -> Self {
        let tpl = engine.tokenizer.chat_template.as_deref().unwrap_or("");
        let default_system = tpl.contains(QWEN25_DEFAULT_SYSTEM).then(|| QWEN25_DEFAULT_SYSTEM.to_string());
        LocalModel { engine, think: false, default_system }
    }

    fn thinking_template(&self) -> bool {
        self.engine.tokenizer.chat_template.as_deref().is_some_and(|t| t.contains("enable_thinking"))
    }

    fn tokens(&self, messages: &[Message]) -> Vec<u32> {
        let mut msgs = Vec::with_capacity(messages.len() + 1);
        if let (Some(sys), false) = (&self.default_system, messages.iter().any(|m| m.role == Role::System)) {
            msgs.push(Message::new(Role::System, sys.clone()));
        }
        msgs.extend_from_slice(messages);
        let mut prompt = self.engine.template.render(&msgs, true);
        if !self.think && self.thinking_template() {
            // what the template renders with enable_thinking=false
            prompt.push_str("<think>\n\n</think>\n\n");
        }
        self.engine.tokenizer.encode(&prompt, true, true)
    }
}

impl ChatModel for LocalModel<'_> {
    fn fits(&mut self, messages: &[Message], max_tokens: usize) -> bool {
        self.tokens(messages).len() + max_tokens <= self.engine.n_ctx()
    }

    fn reply(&mut self, messages: &[Message], max_tokens: usize, temperature: f32) -> Result<String> {
        let tokens = self.tokens(messages);
        let params = GenerateParams { max_tokens, sampler: SamplerParams { temperature, ..Default::default() }, ..Default::default() };
        let mut out = String::new();
        self.engine.generate_from_tokens(&tokens, &params, |s| {
            out.push_str(s);
            true
        })?;
        Ok(out)
    }
}

/// Budgets and sampling of the three stages.
#[derive(Clone, Debug)]
pub struct MemoConfig {
    /// Most sub-questions in grounding (the Executive picks how many).
    pub max_subquestions: usize,
    /// Executive calls in stage 2 and stage 3.
    pub entity_rounds: usize,
    pub seek_rounds: usize,
    /// Most follow-up questions per Executive call in stages 2 and 3.
    pub asks_per_round: usize,
    /// Token limits of one Memory answer and one Executive reply.
    pub memory_tokens: usize,
    pub executive_tokens: usize,
    pub temp_exec_ground: f32,
    pub temp_exec_entity: f32,
    pub temp_exec_seek: f32,
    pub temp_exec_final: f32,
    pub temp_mem_ground: f32,
    pub temp_mem_entity: f32,
    pub temp_mem_seek: f32,
}

impl Default for MemoConfig {
    fn default() -> Self {
        MemoConfig {
            max_subquestions: 6,
            entity_rounds: 7,
            seek_rounds: 8,
            asks_per_round: 4,
            memory_tokens: 160,
            executive_tokens: 768,
            temp_exec_ground: 0.4,
            temp_exec_entity: 0.4,
            temp_exec_seek: 1.0,
            temp_exec_final: 0.3,
            temp_mem_ground: 0.1,
            temp_mem_entity: 0.1,
            temp_mem_seek: 0.3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Grounding,
    Entity,
    Seek,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Stage::Grounding => "grounding",
            Stage::Entity => "entity",
            Stage::Seek => "answer-seeking",
        }
    }
}

/// One question to the Memory model and its answer.
#[derive(Clone, Debug)]
pub struct MemoStep {
    pub stage: Stage,
    pub question: String,
    pub answer: String,
    /// The Memory model did not know (counted per candidate in stage 2).
    pub uncertain: bool,
}

/// Progress reported while the pipeline runs.
#[derive(Clone, Debug)]
pub enum MemoEvent {
    Step(MemoStep),
    Candidates(Vec<String>),
    Entity { name: String, confirmed: bool },
}

#[derive(Clone, Debug, Default)]
pub struct MemoResult {
    pub answer: String,
    /// The entity stage 3 worked on, and whether stage 2 confirmed it.
    pub entity: Option<(String, bool)>,
    pub steps: Vec<MemoStep>,
    pub executive_calls: usize,
    pub memory_calls: usize,
}

fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

impl MemoResult {
    /// `{"answer", "entity", "entity_confirmed", "executive_calls", "memory_calls", "steps": [{"stage", "question", "answer", "uncertain"}]}`
    pub fn to_json(&self) -> String {
        let steps: Vec<String> = self
            .steps
            .iter()
            .map(|s| {
                format!(
                    "{{\"stage\":{},\"question\":{},\"answer\":{},\"uncertain\":{}}}",
                    json_str(s.stage.name()),
                    json_str(&s.question),
                    json_str(&s.answer),
                    s.uncertain
                )
            })
            .collect();
        let (entity, confirmed) = match &self.entity {
            Some((e, c)) => (json_str(e), c.to_string()),
            None => ("null".into(), "false".into()),
        };
        format!(
            "{{\"answer\":{},\"entity\":{entity},\"entity_confirmed\":{confirmed},\"executive_calls\":{},\"memory_calls\":{},\"steps\":[{}]}}",
            json_str(&self.answer),
            self.executive_calls,
            self.memory_calls,
            steps.join(",")
        )
    }
}

const SYSTEM: &str = "You are the Executive of a question-answering system. A separate Memory model has memorized a private \
document collection that you cannot see. It answers short, self-contained questions from memory, sees none of this \
conversation, and can be wrong or say it does not know. Answer only from what the Memory model tells you. Follow the \
reply format exactly, one item per line, with no other text.";

fn ground_prompt(q: &str, max: usize) -> String {
    format!(
        "Question: {q}\n\nStage 1, grounding. Split the question into the atomic facts it depends on and write between 1 \
         and {max} sub-questions for the Memory model, one per line, each starting with \"ASK: \". Every sub-question must \
         stand on its own: name things explicitly and never refer to another sub-question."
    )
}

fn entity_prompt(q: &str, evidence: &str, streaks: &str, max: usize) -> String {
    format!(
        "Question: {q}\n\nMemory answers so far:\n{evidence}\n{streaks}Stage 2, entity identification. Which single entity \
         (person, organization, place, product, component, setting, document, event...) is the question about? Reply with \
         exactly one of:\n\
         ENTITY: <name>  - when the answers confirm one entity\n\
         CANDIDATES: <best> | <second> | ...  - followed by up to {max} lines \"ASK: <question>\" that check them; name the \
         candidate in each question\n\
         NONE  - when the question is not about one specific entity, or nothing points to one"
    )
}

fn seek_prompt(q: &str, entity: &str, confirmed: bool, evidence: &str, max: usize) -> String {
    format!(
        "Question: {q}\nEntity: {entity} ({})\n\nMemory answers so far:\n{evidence}\nStage 3, answer seeking. Reply with up \
         to {max} lines \"ASK: <question>\" for the facts still missing, or \"ENTITY: <name>\" if the answers show the \
         question is about a different entity, or \"ANSWER\" when the answers are enough to answer the question.",
        if confirmed { "confirmed" } else { "best guess, not confirmed" }
    )
}

fn final_prompt(q: &str, entity: Option<&(String, bool)>, evidence: &str) -> String {
    let ent = match entity {
        Some((e, true)) => format!("Entity: {e} (confirmed)\n"),
        Some((e, false)) => format!("Entity: {e} (best guess, not confirmed)\n"),
        None => String::new(),
    };
    format!(
        "Question: {q}\n{ent}\nMemory answers:\n{evidence}\nWrite the final answer from these answers only. Where they \
         contradict each other, prefer the ones that agree with the most others. Reply with \"ANSWER: <answer>\" on one \
         line, then at most two lines of justification."
    )
}

/// Remove reasoning blocks (`<think>…</think>`) that thinking models emit before the reply.
pub fn strip_thinking(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find("<think>") {
        out.push_str(&rest[..i]);
        match rest[i..].find("</think>") {
            Some(j) => rest = &rest[i + j + "</think>".len()..],
            // an unfinished block: everything after it is still reasoning
            None => return out,
        }
    }
    // a reply that starts inside a block (the template opened it)
    if let Some(j) = rest.find("</think>") {
        if !out.is_empty() || !rest[..j].contains("<think>") {
            rest = &rest[j + "</think>".len()..];
        }
    }
    out.push_str(rest);
    out
}

/// A line without list markers (`1.`, `-`, `*`) and markdown emphasis.
fn bare(line: &str) -> &str {
    line.trim()
        .trim_start_matches(|c: char| matches!(c, '-' | '*' | '•' | '#' | '`' | '.' | ')') || c.is_ascii_digit() || c.is_whitespace())
}

/// What follows `tag` on a line that starts with it, when the tag ends at a colon
/// (`ASK: …`, `**ASK:** …`, `ask : …`). `None` for other lines.
fn after_tag<'a>(line: &'a str, tag: &str) -> Option<&'a str> {
    let l = bare(line);
    if !l.get(..tag.len())?.eq_ignore_ascii_case(tag) {
        return None;
    }
    let rest = l[tag.len()..].trim_start_matches(['*', '`', ' ']);
    let rest = rest.strip_prefix(':')?;
    Some(rest.trim_matches(|c: char| c == '*' || c == '`' || c.is_whitespace()))
}

/// Values of every `tag: value` line.
fn tagged<'a>(text: &'a str, tag: &str) -> Vec<&'a str> {
    text.lines().filter_map(|l| after_tag(l, tag)).collect()
}

/// A line that is just the tag (`NONE`, `**ANSWER**.`) or starts with `tag:`.
fn has_tag(text: &str, tag: &str) -> bool {
    text.lines().any(|l| bare(l).trim_end_matches(['*', '`', '.', '!']).eq_ignore_ascii_case(tag) || after_tag(l, tag).is_some())
}

/// Whether a Memory answer says it does not know.
pub fn is_uncertain(answer: &str) -> bool {
    let a = answer.trim().to_lowercase();
    if a.is_empty() {
        return true;
    }
    const MARKERS: [&str; 12] = [
        "i don't know",
        "i do not know",
        "i'm not sure",
        "i am not sure",
        "not sure",
        "no information",
        "unknown",
        "cannot determine",
        "can't determine",
        "unable to",
        "not mentioned",
        "i don't have",
    ];
    MARKERS.iter().any(|m| a.contains(m))
}

struct Run<'a, E: ChatModel + ?Sized, M: ChatModel + ?Sized> {
    exec: &'a mut E,
    mem: &'a mut M,
    cfg: &'a MemoConfig,
    res: MemoResult,
    on_event: &'a mut dyn FnMut(&MemoEvent),
}

impl<E: ChatModel + ?Sized, M: ChatModel + ?Sized> Run<'_, E, M> {
    /// One Executive call; `make` builds the user turn around the Memory answers. When
    /// the prompt would not fit the Executive's context, unanswered questions are left out
    /// first, then the oldest answers.
    fn exec_call(&mut self, make: &dyn Fn(&str) -> String, temperature: f32) -> Result<String> {
        self.res.executive_calls += 1;
        let steps = &self.res.steps;
        let build = |keep: &[usize]| [Message::new(Role::System, SYSTEM), Message::new(Role::User, make(&evidence(steps, keep)))];
        let mut keep: Vec<usize> = (0..steps.len()).collect();
        let mut msgs = build(&keep);
        if !self.exec.fits(&msgs, self.cfg.executive_tokens) {
            keep.retain(|&i| !steps[i].uncertain);
            loop {
                msgs = build(&keep);
                if keep.is_empty() || self.exec.fits(&msgs, self.cfg.executive_tokens) {
                    break;
                }
                keep.remove(0);
            }
        }
        Ok(strip_thinking(&self.exec.reply(&msgs, self.cfg.executive_tokens, temperature)?))
    }

    /// Ask the Memory model one question in a fresh context; repeated questions reuse
    /// their earlier answer.
    fn ask(&mut self, stage: Stage, question: &str, temperature: f32) -> Result<MemoStep> {
        let q = question.trim();
        if let Some(s) = self.res.steps.iter().find(|s| s.question.eq_ignore_ascii_case(q)) {
            return Ok(s.clone());
        }
        self.res.memory_calls += 1;
        let answer =
            strip_thinking(&self.mem.reply(&[Message::new(Role::User, q)], self.cfg.memory_tokens, temperature)?).trim().to_string();
        let step = MemoStep { stage, question: q.to_string(), uncertain: is_uncertain(&answer), answer };
        self.res.steps.push(step.clone());
        (self.on_event)(&MemoEvent::Step(step.clone()));
        Ok(step)
    }
}

/// The Memory answers `keep` (indices into `steps`), numbered as asked.
fn evidence(steps: &[MemoStep], keep: &[usize]) -> String {
    let mut s = String::new();
    let left_out = steps.len() - keep.len();
    if left_out > 0 {
        s.push_str(&format!("({left_out} earlier or unanswered questions left out to fit the context)\n"));
    }
    for &i in keep {
        let st = &steps[i];
        s.push_str(&format!(
            "{}. Q: {}\n   A: {}\n",
            i + 1,
            st.question,
            if st.uncertain { "(the Memory model did not know)" } else { &st.answer }
        ));
    }
    if steps.is_empty() {
        s.push_str("(none yet)\n");
    }
    s
}

/// Answer `query` with the MeMo protocol: `executive` questions `memory` in three stages.
/// `on_event` sees every Memory answer, candidate list and entity decision as it happens.
pub fn memo_query<E: ChatModel + ?Sized, M: ChatModel + ?Sized>(
    executive: &mut E,
    memory: &mut M,
    query: &str,
    cfg: &MemoConfig,
    on_event: &mut dyn FnMut(&MemoEvent),
) -> Result<MemoResult> {
    let mut run = Run { exec: executive, mem: memory, cfg, res: MemoResult::default(), on_event };

    // ---- stage 1: grounding ----
    let reply = run.exec_call(&|_| ground_prompt(query, cfg.max_subquestions), cfg.temp_exec_ground)?;
    let mut subs: Vec<String> = tagged(&reply, "ASK").into_iter().filter(|s| !s.is_empty()).map(str::to_string).collect();
    if subs.is_empty() {
        // a model that ignored the format: its lines that end in '?' are the questions
        subs = reply.lines().map(str::trim).filter(|l| l.ends_with('?')).map(str::to_string).collect();
    }
    if subs.is_empty() {
        subs.push(query.to_string());
    }
    subs.truncate(cfg.max_subquestions.max(1));
    for s in &subs {
        run.ask(Stage::Grounding, s, cfg.temp_mem_ground)?;
    }

    // ---- stage 2: entity identification ----
    let mut candidates: Vec<String> = Vec::new();
    let mut streak: Vec<(String, usize)> = Vec::new();
    let mut entity: Option<(String, bool)> = None;
    let mut none = false;
    // replies that decided nothing and asked nothing (a model ignoring the format)
    let mut idle = 0;
    for _ in 0..cfg.entity_rounds {
        let streaks = if streak.iter().any(|(_, n)| *n > 0) {
            let list: Vec<String> = streak.iter().filter(|(_, n)| *n > 0).map(|(c, n)| format!("{c}: {n}")).collect();
            format!("Checks in a row the Memory model could not answer, per candidate: {}\n\n", list.join(", "))
        } else {
            String::new()
        };
        let reply = run.exec_call(&|ev| entity_prompt(query, ev, &streaks, cfg.asks_per_round), cfg.temp_exec_entity)?;
        if let Some(e) = tagged(&reply, "ENTITY").into_iter().find(|e| !e.is_empty()) {
            entity = Some((e.to_string(), true));
            break;
        }
        if let Some(c) = tagged(&reply, "CANDIDATES").into_iter().next() {
            let list: Vec<String> = c.split(['|', ';']).map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
            if !list.is_empty() {
                candidates = list;
                (run.on_event)(&MemoEvent::Candidates(candidates.clone()));
            }
        }
        let asks: Vec<String> =
            tagged(&reply, "ASK").into_iter().filter(|s| !s.is_empty()).take(cfg.asks_per_round).map(str::to_string).collect();
        if asks.is_empty() {
            if has_tag(&reply, "NONE") {
                // with candidates left, the best of them is still used below
                none = candidates.is_empty();
                break;
            }
            idle += 1;
            if idle == 2 {
                break;
            }
            continue;
        }
        idle = 0;
        for a in asks {
            let step = run.ask(Stage::Entity, &a, cfg.temp_mem_entity)?;
            let lower = a.to_lowercase();
            for c in &candidates {
                if lower.contains(&c.to_lowercase()) {
                    match streak.iter_mut().find(|(n, _)| n == c) {
                        Some((_, k)) => *k = if step.uncertain { *k + 1 } else { 0 },
                        None => streak.push((c.clone(), step.uncertain as usize)),
                    }
                }
            }
        }
    }
    if entity.is_none() && !none {
        // best candidate: the Executive's ranking, skipping ones it could never check
        entity = candidates
            .iter()
            .find(|c| streak.iter().find(|(n, _)| n == *c).is_none_or(|(_, k)| *k < 3))
            .or(candidates.first())
            .map(|c| (c.clone(), false));
    }
    if let Some((name, confirmed)) = &entity {
        (run.on_event)(&MemoEvent::Entity { name: name.clone(), confirmed: *confirmed });
    }

    // ---- stage 3: answer seeking ----
    if let Some(mut ent) = entity.clone() {
        for _ in 0..cfg.seek_rounds {
            let reply = run.exec_call(&|ev| seek_prompt(query, &ent.0, ent.1, ev, cfg.asks_per_round), cfg.temp_exec_seek)?;
            if let Some(e) = tagged(&reply, "ENTITY").into_iter().find(|e| !e.is_empty() && !e.eq_ignore_ascii_case(&ent.0)) {
                // pivot to another entity, unconfirmed
                ent = (e.to_string(), false);
                (run.on_event)(&MemoEvent::Entity { name: ent.0.clone(), confirmed: false });
                continue;
            }
            let asks: Vec<String> =
                tagged(&reply, "ASK").into_iter().filter(|s| !s.is_empty()).take(cfg.asks_per_round).map(str::to_string).collect();
            if asks.is_empty() || has_tag(&reply, "ANSWER") {
                for a in asks {
                    run.ask(Stage::Seek, &a, cfg.temp_mem_seek)?;
                }
                break;
            }
            let before = run.res.memory_calls;
            for a in asks {
                run.ask(Stage::Seek, &a, cfg.temp_mem_seek)?;
            }
            if run.res.memory_calls == before {
                // only repeated questions: nothing new will come
                break;
            }
        }
        entity = Some(ent);
    }

    // ---- final synthesis ----
    let reply = run.exec_call(&|ev| final_prompt(query, entity.as_ref(), ev), cfg.temp_exec_final)?;
    let answer = match tagged(&reply, "ANSWER").into_iter().find(|a| !a.is_empty()) {
        Some(a) => a.to_string(),
        None => reply.trim().to_string(),
    };
    run.res.answer = answer;
    run.res.entity = entity;
    Ok(run.res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    /// Replies from a script, recording what it was asked.
    struct Scripted {
        replies: VecDeque<String>,
        seen: Vec<Vec<Message>>,
        temps: Vec<f32>,
        fit: fn(&str) -> bool,
    }
    impl Scripted {
        fn new(r: &[&str]) -> Self {
            Scripted { replies: r.iter().map(|s| s.to_string()).collect(), seen: Vec::new(), temps: Vec::new(), fit: |_| true }
        }
    }
    impl ChatModel for Scripted {
        fn fits(&mut self, messages: &[Message], _max: usize) -> bool {
            (self.fit)(&messages.last().unwrap().content)
        }
        fn reply(&mut self, messages: &[Message], _max: usize, t: f32) -> Result<String> {
            self.seen.push(messages.to_vec());
            self.temps.push(t);
            Ok(self.replies.pop_front().unwrap_or_else(|| "I don't know.".into()))
        }
    }
    /// A memory that answers from a fixed table.
    struct Table(Vec<(&'static str, &'static str)>, Vec<Vec<Message>>);
    impl ChatModel for Table {
        fn reply(&mut self, messages: &[Message], _max: usize, _t: f32) -> Result<String> {
            self.1.push(messages.to_vec());
            let q = &messages.last().unwrap().content;
            Ok(self.0.iter().find(|(k, _)| q.contains(k)).map(|(_, a)| a.to_string()).unwrap_or_else(|| "I don't know.".into()))
        }
    }

    #[test]
    fn three_stages_with_a_confirmed_entity() {
        let mut exec = Scripted::new(&[
            "<think>split it</think>ASK: Which setting limits cube cache size?\n2. ASK: What is the default cube cache size?",
            "CANDIDATES: MaxCacheMB | CacheLimit\nASK: Is MaxCacheMB a server setting?",
            "ENTITY: MaxCacheMB",
            "ASK: In which file is MaxCacheMB set?",
            "ANSWER",
            "ANSWER: Set MaxCacheMB in server.cfg (default 512).\nIt limits the cube cache.",
        ]);
        let mut mem = Table(
            vec![
                ("limits cube cache", "MaxCacheMB"),
                ("default cube cache", "512 MB"),
                ("MaxCacheMB a server", "Yes, it is a server setting."),
                ("which file", "server.cfg"),
            ],
            Vec::new(),
        );
        let mut events = Vec::new();
        let r = memo_query(&mut exec, &mut mem, "How do I cap the cube cache?", &MemoConfig::default(), &mut |e| events.push(e.clone()))
            .unwrap();
        assert_eq!(r.answer, "Set MaxCacheMB in server.cfg (default 512).");
        assert_eq!(r.entity, Some(("MaxCacheMB".into(), true)));
        assert_eq!(r.memory_calls, 4);
        assert_eq!(r.executive_calls, 6);
        // the memory sees one user turn per question and nothing else
        assert!(mem.1.iter().all(|m| m.len() == 1 && m[0].role == Role::User));
        // Table 14 temperatures: grounding, entity, entity, seek, seek, final
        assert_eq!(exec.temps, vec![0.4, 0.4, 0.4, 1.0, 1.0, 0.3]);
        assert!(events.iter().any(|e| matches!(e, MemoEvent::Candidates(c) if c.len() == 2)));
    }

    #[test]
    fn no_entity_skips_answer_seeking() {
        let mut exec = Scripted::new(&["ASK: What is XQL?", "NONE", "ANSWER: A query language."]);
        let mut mem = Table(vec![("XQL", "The product's query language.")], Vec::new());
        let r = memo_query(&mut exec, &mut mem, "What is XQL?", &MemoConfig::default(), &mut |_| {}).unwrap();
        assert_eq!(r.entity, None);
        assert_eq!(r.executive_calls, 3);
        assert_eq!(r.answer, "A query language.");
    }

    #[test]
    fn unconfirmed_best_candidate_and_budgets() {
        // stage 2 never confirms: after the budget the first candidate whose checks were
        // not all unanswered becomes an unconfirmed guess; stage 3 runs out of budget too
        let mut replies = vec!["ASK: Who wrote the admin guide?"];
        replies.extend(std::iter::repeat_n("CANDIDATES: Alice | Bob\nASK: Did Alice write it?\nASK: Did Bob write it?", 7));
        let mut exec = Scripted::new(&replies);
        let mut mem = Table(vec![("Did Bob", "Bob wrote chapter 2.")], Vec::new());
        let cfg = MemoConfig { seek_rounds: 2, ..Default::default() };
        let r = memo_query(&mut exec, &mut mem, "Who wrote it?", &cfg, &mut |_| {}).unwrap();
        // Alice's checks were never answered; repeated questions reuse their answers
        assert_eq!(r.entity, Some(("Bob".into(), false)));
        assert_eq!(r.memory_calls, 3);
        // grounding + 7 entity rounds + seek rounds (stopped early: nothing new) + final
        assert!(r.executive_calls <= 1 + 7 + 2 + 1);
    }

    #[test]
    fn unformatted_replies_still_work() {
        // two replies that decide nothing end stage 2 (no entity, so no stage 3)
        let mut exec =
            Scripted::new(&["What port does the server use?\nWhich protocol?", "", "Asking about ports helps.", "The port is 8080."]);
        let mut mem = Table(vec![("port", "8080"), ("protocol", "HTTP")], Vec::new());
        let r = memo_query(&mut exec, &mut mem, "How do I connect?", &MemoConfig::default(), &mut |_| {}).unwrap();
        assert_eq!(r.memory_calls, 2);
        assert_eq!(r.executive_calls, 4);
        assert_eq!(r.entity, None);
        assert_eq!(r.answer, "The port is 8080.");
    }

    #[test]
    fn tags_need_a_colon_and_tolerate_markdown() {
        let text = "1. ASK: a?\n- **ASK:** b?\nAsking about c\n**ask** : d?\nASKS: e";
        assert_eq!(tagged(text, "ASK"), vec!["a?", "b?", "d?"]);
        assert!(has_tag("**NONE**.", "NONE"));
        assert!(!has_tag("None of these fit", "NONE"));
        assert!(has_tag("ANSWER: 42", "ANSWER"));
        assert!(!has_tag("Answers so far are thin", "ANSWER"));
        // non-ASCII text right where a tag would end must not panic
        assert!(tagged("Aé: x\né", "ASK").is_empty());
    }

    #[test]
    fn long_evidence_drops_unanswered_then_oldest() {
        let mut exec = Scripted::new(&["ASK: q one?\nASK: q two?\nASK: q three?", "NONE", "ANSWER: done"]);
        // a context that holds one answer at most, and never an unanswered one
        exec.fit = |p| p.matches("Q: ").count() <= 1 && !p.contains("did not know");
        let mut mem = Table(vec![("one", "first"), ("three", "third")], Vec::new());
        let r = memo_query(&mut exec, &mut mem, "q?", &MemoConfig::default(), &mut |_| {}).unwrap();
        assert_eq!(r.answer, "done");
        let last = &exec.seen.last().unwrap()[1].content;
        assert!(last.contains("3. Q: q three?") && last.contains("third"), "{last}");
        assert!(!last.contains("q one") && !last.contains("q two"), "{last}");
        assert!(last.contains("(2 earlier or unanswered questions left out"), "{last}");
        // the full evidence is used when it fits
        let mut exec = Scripted::new(&["ASK: q one?\nASK: q two?", "NONE", "ANSWER: done"]);
        let mut mem = Table(vec![("one", "first")], Vec::new());
        memo_query(&mut exec, &mut mem, "q?", &MemoConfig::default(), &mut |_| {}).unwrap();
        let last = &exec.seen.last().unwrap()[1].content;
        assert!(last.contains("1. Q: q one?") && last.contains("2. Q: q two?") && !last.contains("left out"), "{last}");
    }

    #[test]
    fn thinking_blocks_are_removed() {
        assert_eq!(strip_thinking("<think>a\nb</think>ANSWER: x"), "ANSWER: x");
        assert_eq!(strip_thinking("reasoning...</think>\nASK: y"), "\nASK: y");
        assert_eq!(strip_thinking("ok <think>unfinished"), "ok ");
        assert_eq!(strip_thinking("plain"), "plain");
    }

    #[test]
    fn result_json_escapes() {
        let r = MemoResult {
            answer: "a \"b\"\nc".into(),
            entity: Some(("X\\Y".into(), true)),
            steps: vec![MemoStep { stage: Stage::Seek, question: "q\t?".into(), answer: "\u{1}".into(), uncertain: false }],
            executive_calls: 2,
            memory_calls: 1,
        };
        assert_eq!(
            r.to_json(),
            r#"{"answer":"a \"b\"\nc","entity":"X\\Y","entity_confirmed":true,"executive_calls":2,"memory_calls":1,"steps":[{"stage":"answer-seeking","question":"q\t?","answer":"\u0001","uncertain":false}]}"#
        );
    }

    #[test]
    fn uncertain_answers_are_recognized() {
        assert!(is_uncertain("I don't know."));
        assert!(is_uncertain(""));
        assert!(!is_uncertain("server.cfg"));
    }
}
