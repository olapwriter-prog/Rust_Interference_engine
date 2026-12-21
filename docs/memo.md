# MeMo: a fine-tuned model as the memory

[MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) (Quek et al., 2026) keeps a
document collection in the weights of a small model instead of a retrieval index:

- The **memory model** is a small instruction model (the paper uses Qwen2.5-1.5B/14B,
  Gemma3-1B and LFM2.5-1.2B) fine-tuned on question–answer pairs generated from the
  documents. It answers short, self-contained questions about them, and nothing else.
- The **Executive** is a larger model that never sees the documents. It questions the
  memory model and writes the answer.

MeMo adds no new layer type: both models are ordinary transformers that RIE already runs.
What RIE adds is the **query protocol**, with both models running locally as GGUF files.

## The protocol

| Stage | Executive calls | What happens | Temperature (Executive / memory) |
|---|---|---|---|
| 1. Grounding | 1 | The question is split into atomic sub-questions; the memory model answers each in a fresh context | 0.4 / 0.1 |
| 2. Entity identification | up to 7 | The Executive proposes candidate entities and checks them with follow-up questions until one is confirmed | 0.4 / 0.1 |
| 3. Answer seeking | up to 8 | With the entity fixed, the Executive asks for the facts still missing, may switch entity, and decides when it has enough | 1.0 / 0.3 |
| Final synthesis | 1 | The Executive writes the answer from the memory model's answers only | 0.3 |

Budgets and temperatures are the paper's (its Table 14), and so are these rules:

- Stage 2 tracks the questions about each candidate that the memory model could not answer.
  That streak is shown to the Executive so it can drop candidates.
- When no entity is confirmed, the best-ranked candidate becomes an unconfirmed guess, and
  stage 3 is told so.
- An entity switch in stage 3 is also marked unconfirmed.
- A question that is not about one entity skips stage 3.

The memory model gets exactly what it was trained on: one user turn holding the question.
Qwen2.5's default system prompt is added when the memory model's template has one, because
fine-tuning with Hugging Face's chat template puts it there. Use `--memory-system` if you
trained with a different one.

The paper's prompt texts are not public. RIE's prompts implement the same protocol with line
tags (`ASK:`, `CANDIDATES:`, `ENTITY:`, `NONE`, `ANSWER`), which small local models follow
reliably. They also cope with models that ignore the format:

- Without `ASK:` lines, the Executive's questions are the lines that end in `?`.
- Two replies in a row that neither decide nor ask end stage 2.
- When the answers no longer fit the Executive's context, unanswered questions are left out
  first, then the oldest answers.

## Command line

```sh
rie memo -m EXECUTIVE.gguf --memory MEMORY.gguf -q "Which setting caps the cube cache?"
```

Without `-q`, questions are read from stdin, one per line, and both models stay loaded
between questions. While it runs, each memory answer is printed to stderr (`--quiet` turns
that off), and the answer goes to stdout (`--json` prints the whole trace instead).

| Flag | Default | |
|---|---|---|
| `-m`, `-t`, `-c`, `--stream-experts`, … | | The Executive and how to run it (all the usual flags) |
| `--memory FILE` | | The memory model |
| `--memory-lora FILE` | | A LoRA adapter holding the memory fine-tune |
| `--memory-ctx N` | 2048 | Memory model context; every question starts fresh |
| `--memory-system TEXT` | | System prompt the memory model was trained with |
| `--max-subquestions N` | 6 | Most grounding sub-questions |
| `--entity-rounds N`, `--seek-rounds N` | 7, 8 | Executive calls in stages 2 and 3 |
| `--asks-per-round N` | 4 | Most follow-up questions per Executive call |
| `--executive-tokens N`, `--memory-tokens N` | 768, 160 | Reply limits |
| `--think` | off | Let a thinking Executive (Qwen3.5/Qwen4) reason before each reply; raise `--executive-tokens` with it |

## Server

```sh
rie-server -m EXECUTIVE.gguf --memo-model MEMORY.gguf
curl localhost:8080/v1/memo -d '{"question": "Which setting caps the cube cache?"}'
```

The reply is `{"answer", "entity", "entity_confirmed", "executive_calls", "memory_calls",
"steps": [{"stage", "question", "answer", "uncertain"}]}`. The request may also set
`max_subquestions`, `entity_rounds`, `seek_rounds`, `asks_per_round`, `executive_tokens`,
`memory_tokens` and `think`. The other endpoints keep working: the Executive also answers
`/v1/chat/completions`. Related flags: `--memo-lora`, `--memo-ctx`, `--memo-system`.

## On the Dell laptop (32 GB, Windows)

Qwen4-35B-A3B as the Executive, streaming its experts from the SSD, with a 1–2 B memory
model in RAM:

```powershell
rie memo -m Qwen4-35B-A3B-Q4_K_M.gguf --stream-experts -c 8192 `
         --memory memo-qwen2.5-1.5b-Q8_0.gguf
```

- The memory model is loaded first, so the Executive's expert cache is sized from the RAM
  that is left.
- `-c 8192` leaves room for the answers collected in stages 2 and 3. With the default 4096,
  the oldest answers are dropped sooner.
- A full run makes up to 17 Executive calls. Qwen4 is a recurrent (Gated DeltaNet) model, so
  each call reprocesses its whole prompt. For quicker answers, lower `--entity-rounds` and
  `--seek-rounds`.

## Not included

- **Building the memory model:** the paper's training-data recipe (five-step reflection
  question–answer generation by a larger model, then supervised fine-tuning for 3 epochs at
  learning rate 2e-5, with the loss on answer tokens only) belongs in the trainer.
  Convert the fine-tuned model to GGUF, or load it as a LoRA adapter with `--memory-lora`.
- **Merging memory models of several collections:** the paper merges them with TIES
  (density 0.3).
- **LFM2 memory models:** that architecture is not supported yet. Qwen2.5, Qwen3, Gemma 3,
  Llama and SmolLM memory models work.
