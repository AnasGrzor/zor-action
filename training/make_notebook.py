"""Writes the training notebook from the cells below. It runs on Colab (data from Google Drive) and on Kaggle (data
from the zor-action-data dataset, pushed by training/kaggle.py).

Usage: python training/make_notebook.py training/train.ipynb [MODEL]
"""
import json
import sys

MODEL = sys.argv[2] if len(sys.argv) > 2 else "unsloth/Qwen3.5-0.8B"
# baked in so a run on stale data fails loudly instead of training the old dataset again
with open("datasets/train.jsonl", encoding="utf-8") as f:
    TRAIN_ROWS = sum(1 for line in f if line.strip())

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Zor Action: LoRA fine-tune

Trains one model on `datasets/train.jsonl` and exports GGUF files for llama.cpp. Run it once per model.

**Kaggle:** `python training/kaggle.py <model>` pushes and runs it on a T4; nothing to do here.

**Colab:**
1. Runtime → Change runtime type → **T4 GPU**.
2. Upload `zor-action-data.zip` (made by `training/pack_colab.ps1`) to Google Drive at `MyDrive/zor-action/`.
3. Set `MODEL` in the next cell, then Runtime → Run all.

On Colab everything goes to `MyDrive/zor-action/runs/<run name>/`, so a disconnect loses nothing that finished.
""")

code("""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Kaggle gives two T4s; one is enough and avoids multi-GPU code paths
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ  # Colab images also have a /kaggle folder, so the path is no test
if ON_KAGGLE:
    os.chdir("/tmp")  # Unsloth writes its compile cache to the working directory; keep it out of the saved outputs
# ---- settings ----
MODEL = "@MODEL@"   # or "unsloth/Qwen3-0.6B"
EPOCHS = 2
LR = 2e-4
LORA_R, LORA_ALPHA = 16, 32
BATCH = 8
MAX_LEN = 512
SEED = 7
TRAIN_ROWS = @TRAIN_ROWS@  # rows in datasets/train.jsonl when this notebook was made
RUN = MODEL.split("/")[-1] + "-zor"
DRIVE = "/content/drive/MyDrive/zor-action"
OUT = f"/kaggle/working/{RUN}" if ON_KAGGLE else f"{DRIVE}/runs/{RUN}"
""".replace("@MODEL@", MODEL).replace("@TRAIN_ROWS@", str(TRAIN_ROWS)))

md("Install: Unsloth's official Qwen3.5-0.8B notebook cell, with `--system` for Kaggle. Qwen3.5 needs transformers v5.")
code("""
import importlib.util
!pip install --upgrade -qqq uv
UV = "uv pip install --system" if ON_KAGGLE else "uv pip install"
if ON_KAGGLE or importlib.util.find_spec("torch") is None or "COLAB_" in "".join(os.environ.keys()):
    try: import numpy, PIL; _numpy = f"numpy=={numpy.__version__}"; _pil = f"pillow=={PIL.__version__}"
    except: _numpy = "numpy"; _pil = "pillow"
    !{UV} -qqq \\
        "torch==2.8.0" "triton>=3.3.0" {_numpy} {_pil} torchvision "torchaudio==2.8.0" bitsandbytes xformers==0.0.32.post2 \\
        "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo" \\
        "unsloth[base] @ git+https://github.com/unslothai/unsloth"
    !{UV} -qqq --no-deps "torchcodec==0.7.0"
elif importlib.util.find_spec("unsloth") is None:
    !{UV} -qqq unsloth
!{UV} --upgrade --no-deps "tokenizers>=0.22.0,<=0.23.0" trl==0.22.2 unsloth unsloth_zoo
!{UV} transformers==5.2.0
!unsloth install-kernels
!{UV} --no-deps --upgrade "torchao>=0.16.0"
""")

md("Data: the Kaggle dataset, or the zip on Google Drive.")
code("""
import json, zipfile
if ON_KAGGLE:
    import glob
    DATA = os.path.dirname(glob.glob("/kaggle/input/**/train.jsonl", recursive=True)[0])
else:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=True)  # an old mount can serve the previous zip from its cache
    with zipfile.ZipFile(f"{DRIVE}/zor-action-data.zip") as z:
        z.extractall("/content/data")
    DATA = "/content/data"
os.makedirs(OUT, exist_ok=True)
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
train_rows, dev_rows = read(f"{DATA}/train.jsonl"), read(f"{DATA}/dev.jsonl")
PROMPT = open(f"{DATA}/system-prompt.txt", encoding="utf-8").read().strip()
print(len(train_rows), "train,", len(dev_rows), "dev, from", DATA)
assert len(train_rows) == TRAIN_ROWS, f"expected {TRAIN_ROWS} train rows, got {len(train_rows)}: old data; re-upload the zip"
""")

md("Model: 16-bit LoRA. QLoRA is not recommended for Qwen3.5 (Unsloth guide). On Qwen3.5, `all-linear` also reaches the Gated DeltaNet projections.")
code("""
import torch
if "Qwen3.5" in MODEL:
    from unsloth import FastModel
    model, tokenizer = FastModel.from_pretrained(MODEL, max_seq_length=MAX_LEN, load_in_4bit=False,
                                                 use_gradient_checkpointing="unsloth")
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none",
                                     target_modules="all-linear", random_state=SEED)
else:
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(MODEL, max_seq_length=MAX_LEN, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias="none",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                             use_gradient_checkpointing="unsloth", random_state=SEED)
tok = getattr(tokenizer, "tokenizer", tokenizer)  # Qwen3.5 loads a processor; its text tokenizer does the encoding
model.print_trainable_parameters()
""")

md("""
Examples: prompt tokens are exactly what llama-server renders at inference (official chat template, thinking off).
Loss is on the reply tokens only.
""")
code("""
END = "<|im_end|>"
END_ID = tok.convert_tokens_to_ids(END)

def prompt_text(text):
    msgs = [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def reply_text(expect):
    return json.dumps(expect, ensure_ascii=False, separators=(",", ":"))

def encode(row):
    p = tok(prompt_text(row["text"]), add_special_tokens=False)["input_ids"]
    c = tok(reply_text(row["expect"]) + END, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + c, "attention_mask": [1] * (len(p) + len(c)), "labels": [-100] * len(p) + c}

from datasets import Dataset
train_ds = Dataset.from_list([encode(r) for r in train_rows])
dev_ds = Dataset.from_list([encode(r) for r in dev_rows])

ex = train_ds[0]
assert ex["input_ids"][-1] == END_ID, "the reply must end with <|im_end|> so the model learns to stop"
assert PROMPT[:40] in prompt_text("x"), "the system prompt is missing from the rendered template"
# checked against llama-server b12670 /apply-template for both models: training must see the same prompt end
assert prompt_text("x").endswith("<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"), repr(prompt_text("x")[-80:])
lens = [len(x) for x in train_ds["input_ids"]]
assert max(lens) <= MAX_LEN, max(lens)
print("rendered prompt tail:", repr(prompt_text(train_rows[0]["text"])[-120:]))
print("reply tokens:", repr(tok.decode([t for t in ex["labels"] if t != -100])))
print("tokens per example: max", max(lens), "mean", sum(lens) // len(lens))
""")

md("Train.")
code("""
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from unsloth import is_bfloat16_supported
args = TrainingArguments(
    output_dir="/tmp/outputs", per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
    gradient_accumulation_steps=1, num_train_epochs=EPOCHS, learning_rate=LR,
    warmup_steps=max(1, int(0.03 * EPOCHS * len(train_ds) / BATCH)),
    lr_scheduler_type="linear", weight_decay=0.01, optim="adamw_8bit", logging_steps=25,
    eval_strategy="steps", eval_steps=150, save_strategy="no",
    bf16=is_bfloat16_supported(), fp16=not is_bfloat16_supported(), seed=SEED, report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
stats = trainer.train()
print(f"{stats.metrics['train_runtime'] / 60:.1f} min, peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")
json.dump({"model": MODEL, "epochs": EPOCHS, "lr": LR, "r": LORA_R, "alpha": LORA_ALPHA, "batch": BATCH,
           "train_rows": len(train_rows), "metrics": stats.metrics, "log": trainer.state.log_history},
          open(f"{OUT}/train_log.json", "w"), indent=1)
""")

md("Quick check on the dev set (greedy). The real score comes from `training/evaluate.py` on the hand-written test set.")
code("""
from unsloth import FastLanguageModel
FastLanguageModel.for_inference(model)
ok, bad = 0, []
for r in dev_rows[:120]:
    ids = tok(prompt_text(r["text"]), add_special_tokens=False, return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=96, do_sample=False, eos_token_id=END_ID)
    got = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    try: same = json.loads(got) == r["expect"]
    except json.JSONDecodeError: same = False
    ok += same
    if not same: bad.append((r["text"], got, reply_text(r["expect"])))
print(f"dev exact: {ok}/120")
for b in bad[:15]: print(" ", b)
""")

md("Save the LoRA adapter, then export GGUF: F16 (reference), Q8_0 and Q4_K_M. Export builds llama.cpp, so it takes a few minutes.")
code("""
model.save_pretrained(f"{OUT}/lora"); tokenizer.save_pretrained(f"{OUT}/lora")
import glob, shutil
os.chdir("/tmp")  # the export clones and builds llama.cpp in the working directory; keep it out of the saved outputs
model.save_pretrained_gguf(f"/tmp/{RUN}-gguf", tokenizer, quantization_method=["f16", "q8_0", "q4_k_m"])
found = glob.glob(f"/tmp/{RUN}-gguf*/*.gguf") + glob.glob(f"/tmp/{RUN}-gguf*.gguf")
assert found, "GGUF export wrote no files; the LoRA adapter is still saved in OUT/lora"
for f in found:
    shutil.copy(f, OUT); print("saved", os.path.basename(f), f"{os.path.getsize(f) / 2**20:.0f} MB")
""")

md("""
Download the `.gguf` files from `MyDrive/zor-action/runs/<run>/` into `zor-action/.cache/models/`, then on your PC:

```
python training/evaluate.py .cache/models/<file>.gguf
```
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
