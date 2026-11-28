# Zor Action plan

## Goal

A small local model (Qwen3, 0.6B first) that turns direct PC commands into Zor UI tool calls in about 100 ms, offline. Zor UI runs the calls with its existing executor. Anything the local model can't handle goes to the cloud model Zor UI already uses.

This repo holds the model work: test set, dataset, training, evaluation and exported weights. The executor, permission policy and result checks stay in Zor UI (`zor-ui/buddy-m10/native/zor-ui/src/agent`).

## How it fits into Zor UI

```
user request
   │
   ▼
Zor UI router ──► local model ──► {"steps":[...]} ──► parse_step → policy → executor → readback
                       │
                       └──► {"handoff":true} ──► cloud model, exactly as today
```

- The local model answers once per request. It never sees tool results.
- Each step is a Zor UI protocol object (`{"do":"volume","arg":"down"}`). Zor UI passes it to `parse_step`, so validation, confirmations and readback stay the same as for cloud replies.
- An unreadable local reply counts as a handoff. The cloud fallback catches every local failure.
- The model is served by llama.cpp's `llama-server` (prebuilt Vulkan build). It exposes the same OpenAI-style `/v1/chat/completions` endpoint Zor UI already calls for Ollama, and `response_format` with `schemas/local-reply.schema.json` restricts the output to valid replies.

## Output contract

The source of truth is `schemas/local-reply.schema.json`. The prompt is `schemas/system-prompt.txt`. Training, evaluation and Zor UI all use these two files unchanged.

Two reply shapes:

- `{"steps":[step, ...]}` with 1 to 3 steps, run in order.
- `{"handoff":true}`.

Local tools (a subset of Zor UI's): `open`, `open_url`, `search`, `play`, `media`, `volume`, `brightness`, `radio`, `power`, `metrics`.

### Labeling rules

1. If any part of a request needs something outside the local tools, the whole request hands off. "Mute and message Ali" is a handoff, not a mute.
2. More than 3 steps is a handoff.
3. Questions, chat, facts, messages, files, folders, the screen, reminders, closing apps, window control, clipboard, memory and code all hand off.
4. Unclear requests hand off ("open it", "isay band karo"). The cloud model asks the question.
5. App and website names become their real English names ("کروم" becomes "Chrome"). Song names and search queries stay in the user's own words.
6. Known websites use `open_url` with a canonical https address. Desktop apps use `open`.
7. "Play music" with no song is `media` play. A named song or artist is `play`.
8. Volume and brightness steps take only `up`, `down`, `mute`, `unmute` or a number. Zor UI moves 10 points per step. The model never invents an amount.
9. Destructive power actions are still emitted. Zor UI's policy asks the user before running them.
10. Harmful requests (delete files, disable security, run a shell) hand off. No local tool can do them, and the cloud path has its own refusals.
11. `open_url` only takes a website from the trained list, or a domain the user spells out ("go to example.com"). Any other site becomes a `search` for it. A guessed domain could belong to someone else.
12. App and game names the model doesn't know are copied as heard, never swapped for a known name. Training includes made-up names for this.

## Steps

1. **Test set.** About 200 hand-written commands in English, Roman Urdu and Urdu, with expected replies: `datasets/eval/test.jsonl`. Training data never reuses these sentences. Check with `python training/validate_dataset.py datasets/eval/test.jsonl`.
2. **Baseline.** Score stock Qwen3-0.6B and Qwen3-1.7B through `llama-server` with the shared prompt and schema. If 1.7B is already good enough, consider skipping training.
3. **Dataset and training.** `training/generate_dataset.py` writes 7,000 template examples, minus any sentence in the test set. `training/train.ipynb` trains 16-bit LoRA on a Colab T4 with Unsloth (rank 16, alpha 32, lr 2e-4, 2 epochs, batch 8), thinking off, loss on the reply tokens only. Train both Qwen3.5-0.8B and Qwen3-0.6B and keep the one that scores higher on the test set.
4. **Export and evaluate.** Produce merged weights, GGUF Q8_0 and Q4_K_M. Score every variant on the same test set through `llama-server`. Report step accuracy, handoff precision and recall, exact-reply accuracy, latency, tokens per second, memory and file size.
5. **Zor UI integration.** Add a local tier in `routing.rs`, the shared prompt, the handoff path to the cloud model, and a Settings toggle. Start `llama-server` on demand.

## Rules

- Report real numbers only.
- Thinking mode stays off in training and inference, and both use the official Qwen chat template.
- The test set measures real phrasing. Fix the model with new training data, never by editing test cases to match its output.
