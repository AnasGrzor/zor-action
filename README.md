# Zor Action

A small local model that turns direct PC commands into actions for [Zor UI](#how-it-fits-into-zor-ui), in English, Urdu and Roman Urdu. It runs offline in about 100 ms. Anything it can't do, it hands to Zor UI's cloud model.

```
"spotify kholo aur awaz barhao"  ->  {"steps":[{"do":"open","arg":"Spotify"},{"do":"volume","arg":"up"}]}
"آواز پچاس کر دو"                ->  {"steps":[{"do":"volume","arg":"50"}]}
"what's the weather in Lahore?"  ->  {"handoff":true}
```

Status: experiment. The models are trained and measured. They are not wired into Zor UI yet. See [PLAN.md](PLAN.md) for the full plan and labeling rules.

## How it fits into Zor UI

```
user command
   -> rules        exact matches against known apps, sites and phrasings (under 1 ms)
   -> local model  Qwen 0.6B to 0.8B, GGUF, llama-server (about 100 ms)
   -> cloud model  questions, chat, files, the screen, messages, anything with more than 3 steps
```

The local model only emits steps that Zor UI already understands (`agent.rs` `parse_step`), so Zor UI's policy check, executor and readback run unchanged. llama-server's `response_format` holds the reply to [`schemas/local-reply.schema.json`](schemas/local-reply.schema.json), so the model can't produce malformed JSON or a tool that doesn't exist.

The reply is either 1 to 3 steps or a handoff:

| Tool | Argument |
|---|---|
| `open` | app or game name |
| `open_url` | `https://` address of a known website |
| `search` | web search query |
| `play` | `query` plus `service` (spotify, youtube, youtube music or empty) |
| `media` | play, pause, next, previous |
| `volume` | up, down, mute, unmute, 0 to 100 |
| `brightness` | up, down, 1 to 100 |
| `radio` | `which` (wifi, bluetooth) plus `state` (on, off, toggle) |
| `power` | lock, sleep, restart, shutdown, logout (Zor UI still asks before the destructive ones) |
| `metrics` | cpu, memory, disk, or empty for all three |

Zor UI's buddy has 30 tools. The other 20 (web search with reading results, files, the screen, browser control, messages, memory, code) need several turns of reasoning, so they stay with the cloud model.

## Results

210 hand-written test cases in [`datasets/eval/test.jsonl`](datasets/eval/test.jsonl): 109 English, 67 Roman Urdu, 34 Urdu script, 56 of them should hand off. Measured on an RX 6600 (Vulkan) with llama.cpp b12670, schema on, thinking off.

| Model | Exact | English | Roman Urdu | Urdu | Median latency |
|---|---|---|---|---|---|
| Qwen3-0.6B, stock | 39.5% | 57.8% | 26.9% | 5.9% | 80 ms |
| Qwen3.5-0.8B, stock | 27.6% | 42.2% | 14.9% | 5.9% | 103 ms |
| Qwen3.5-2B, stock | 29.5% | 43.1% | 17.9% | 8.8% | 171 ms |
| Rules only | 91.0% | 89.0% | 91.0% | 97.1% | under 1 ms |
| Qwen3-0.6B LoRA v1, Q8_0 | 95.7% | 98.2% | 91.0% | 97.1% | 103 ms |
| Qwen3-0.6B LoRA v1, Q4_K_M | 94.3% | 96.3% | 91.0% | 94.1% | 87 ms |
| Qwen3.5-0.8B LoRA v1, Q8_0 | 96.7% | 98.2% | 97.0% | 91.2% | 162 ms |
| Qwen3.5-0.8B LoRA v1, Q4_K_M | 97.1% | 98.2% | 98.5% | 91.2% | 145 ms |
| Qwen3.5-0.8B LoRA v2, Q8_0 | 96.7% | 98.2% | 94.0% | 97.1% | 158 ms |

With the rules first and the model second, the best combinations reach 97.6% exact. None of the fine-tuned Q8_0 models handed off a command it should have done, and Qwen3.5 v2 caught all 56 handoff cases.

Read these numbers with care:

- The same person wrote the test set, the training templates and the rules, so they share a style. Scores on real users' sentences will be lower. A test set written by someone else is the next thing to build.
- A difference of 1 or 2 cases (0.5 to 1 point) is noise on 210 cases.
- "Wrong action" matters more than "needless handoff". A handoff only costs a slower answer from the cloud.

Per-case results are in [`benchmarks/results/`](benchmarks/results/).

## Known issues

- Qwen3.5 v2 sometimes opens an app as an invented website: "spotify kholo" became `https://www.spotify.com`, and "Chrome kholo" became `https://chrome.google.com`. The planned fix limits `open_url` in the schema to the known site list, so the grammar can't produce an invented address.
- App names that the model hasn't seen are copied correctly in Latin script (Kdenlive, RimWorld, Zotero). In Urdu script they snap to a known name: "ویلہیم کھولو" (Valheim) becomes Valorant.
- Zor UI's speech recognition (Parakeet TDT v3) has no Urdu, so spoken Urdu doesn't reach this model yet. Whisper through sherpa-onnx, which Zor UI already loads, is the likely replacement.

## Repository layout

```
schemas/local-reply.schema.json   reply contract, also the llama-server grammar
schemas/system-prompt.txt         the short prompt the model is trained and run with
datasets/train.jsonl, dev.jsonl   generated training data (v2: 6,650 train, 350 dev)
datasets/eval/test.jsonl          210 hand-written test cases
training/generate_dataset.py      template generator, drops any sentence in the test set
training/validate_dataset.py      schema and field checks for any dataset file
training/make_notebook.py         builds the Unsloth LoRA notebook for Colab and Kaggle
training/train.ipynb              the generated notebook (Qwen3.5-0.8B by default)
training/kaggle.py                push, check and fetch a training run on Kaggle
training/pack_colab.ps1           zips the data for upload to Google Drive
training/evaluate.py              runs a GGUF through llama-server on the test set
training/rules_baseline.py        the keyword and regex parser, scored on the same test set
benchmarks/                       evaluation results and training logs
```

## Reproduce

Requirements: Python 3 and `pip install -r training/requirements.txt`.

1. Generate and check the data:

   ```
   python training/generate_dataset.py --n 7000 --seed 7
   python training/validate_dataset.py datasets/train.jsonl datasets/dev.jsonl datasets/eval/test.jsonl
   ```

2. Train on a free T4. On Colab, run `training/pack_colab.ps1`, upload `.cache/zor-action-data.zip` to `MyDrive/zor-action/`, open the notebook and use Run all. Build a notebook for another model with `python training/make_notebook.py out.ipynb unsloth/Qwen3-0.6B`. On Kaggle, use `python training/kaggle.py data`, then `push unsloth/Qwen3-0.6B`, then `fetch unsloth/Qwen3-0.6B` (needs a Kaggle API token). Training takes 20 to 60 minutes, and the notebook exports F16, Q8_0 and Q4_K_M GGUF files.

3. Evaluate. Put the Windows Vulkan build of llama.cpp b12670 in `.cache/llama.cpp/b12670/`, then:

   ```
   python training/evaluate.py .cache/models/<model>.gguf
   python training/rules_baseline.py
   ```

   Add `--cpu` to run without a GPU. Results go to `benchmarks/results/`.

Two details matter for matching results. The request must pass `chat_template_kwargs: {"enable_thinking": false}`, because llama.cpp's Qwen3.5 template thinks by default. Training renders the prompt with the same chat template, and the notebook asserts that the prompt ends exactly the way llama-server renders it.

## Models

Base models: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), both Apache-2.0, fine-tuned with [Unsloth](https://github.com/unslothai/unsloth) 16-bit LoRA (rank 16, alpha 32, lr 2e-4, 2 epochs). The GGUF files are not in this repository.

## License

[MIT](LICENSE) for the code and data in this repository. The Qwen base models keep their own Apache-2.0 license.
