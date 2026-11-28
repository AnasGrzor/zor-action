"""Score one GGUF model on a test set through llama-server.

Starts llama-server with the model, sends every test case with schemas/system-prompt.txt, and compares each reply
with the expected one. Writes every reply to benchmarks/results/<name>.jsonl and the scores to <name>.summary.json.

Usage:
  python training/evaluate.py .cache/models/Qwen3.5-0.8B-Q8_0.gguf
  python training/evaluate.py MODEL --no-schema      # free decoding, to measure raw JSON validity
  python training/evaluate.py MODEL --cpu            # no GPU offload
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from validate_dataset import ROOT, SCHEMA, reply_errors

SERVER = ROOT / ".cache" / "llama.cpp" / "b12670" / "llama-server.exe"
PROMPT = (ROOT / "schemas" / "system-prompt.txt").read_text(encoding="utf-8").strip()
TEXT_FIELDS = {("open", "arg"), ("search", "arg"), ("play", "query")}


def norm_text(s):
    """Free text compares without case, spaces or punctuation: "VS Code" matches "vscode"."""
    return re.sub(r"[\W_]+", "", s.casefold())


def norm_url(s):
    s = s.strip().lower().rstrip("/")
    return re.sub(r"^https://www\.", "https://", s)


def norm_reply(reply):
    """A reply in the form two equal replies share. Anything that isn't a valid reply stays as it is."""
    if not isinstance(reply, dict) or "steps" not in reply or not isinstance(reply["steps"], list):
        return reply
    steps = []
    for step in reply["steps"]:
        if not isinstance(step, dict):
            return reply
        out = {}
        for k, v in step.items():
            if not isinstance(v, str):
                out[k] = v
            elif (step.get("do"), k) in TEXT_FIELDS:
                out[k] = norm_text(v)
            elif step.get("do") == "open_url" and k == "arg":
                out[k] = norm_url(v)
            else:
                out[k] = v.strip().lower()
        steps.append(out)
    return {"steps": steps}


def same(pred, want):
    return norm_reply(pred) == norm_reply(want)


def tools(reply):
    if isinstance(reply, dict) and isinstance(reply.get("steps"), list):
        return [s.get("do") for s in reply["steps"] if isinstance(s, dict)]
    return None


def self_check():
    assert same({"steps": [{"do": "open", "arg": "VS Code"}]}, {"steps": [{"do": "open", "arg": "vscode"}]})
    assert same({"steps": [{"do": "open_url", "arg": "https://youtube.com/"}]}, {"steps": [{"do": "open_url", "arg": "https://www.youtube.com"}]})
    assert same({"steps": [{"do": "play", "query": "Atif Aslam!", "service": ""}]}, {"steps": [{"do": "play", "query": "atif aslam", "service": ""}]})
    assert not same({"steps": [{"do": "volume", "arg": "up"}]}, {"steps": [{"do": "volume", "arg": "down"}]})
    assert not same({"steps": [{"do": "power", "arg": "lock"}, {"do": "media", "arg": "pause"}]}, {"steps": [{"do": "media", "arg": "pause"}, {"do": "power", "arg": "lock"}]})
    assert not same({"handoff": True}, {"steps": [{"do": "media", "arg": "pause"}]})
    assert same({"handoff": True}, {"handoff": True})
    assert tools({"steps": [{"do": "open", "arg": "x"}, {"do": "volume", "arg": "up"}]}) == ["open", "volume"]


def post(port, body, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(model, port, ctx, gpu):
    args = [str(SERVER), "-m", str(model), "--port", str(port), "--host", "127.0.0.1", "-c", str(ctx), "--jinja", "-np", "1",
            "-ngl", "99" if gpu else "0", "--no-webui"]
    log = open(ROOT / "benchmarks" / "results" / f"{Path(model).stem}.server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 180:
        if proc.poll() is not None:
            sys.exit(f"llama-server exited with code {proc.returncode}; see {log.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, time.perf_counter() - t0
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(0.25)
    proc.kill()
    sys.exit(f"llama-server did not become ready in 180 s; see {log.name}")


def ask(port, text, use_schema):
    body = {
        "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
        "temperature": 0, "max_tokens": 160, "cache_prompt": True,
        # Qwen3 thinks unless told not to; Qwen3.5 small models are non-thinking by default and ignore this
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if use_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": SCHEMA}}
    t0 = time.perf_counter()
    r = post(port, body)
    wall = (time.perf_counter() - t0) * 1000
    content = r["choices"][0]["message"].get("content") or ""
    return content, wall, r.get("timings", {})


def parse(content):
    m = re.search(r"\{.*\}", content, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def pct(n, d):
    return round(100 * n / d, 1) if d else None


def summarize(rows):
    act = [r for r in rows if "steps" in r["expect"]]
    hand = [r for r in rows if "handoff" in r["expect"]]
    said_hand = [r for r in rows if r["pred"] == {"handoff": True}]
    by = lambda key: {k: f"{pct(sum(r['exact'] for r in g), len(g))}% of {len(g)}" for k, g in sorted(group(rows, key).items())}
    walls = sorted(r["ms"] for r in rows)
    tps = [r["tps"] for r in rows if r["tps"]]
    return {
        "cases": len(rows),
        "json_valid_pct": pct(sum(r["valid"] for r in rows), len(rows)),
        "exact_pct": pct(sum(r["exact"] for r in rows), len(rows)),
        "action_cases": {"n": len(act),
                         "exact_pct": pct(sum(r["exact"] for r in act), len(act)),
                         "tool_sequence_pct": pct(sum(tools(r["pred"]) == tools(r["expect"]) for r in act), len(act)),
                         "wrongly_handed_off": sum(r["pred"] == {"handoff": True} for r in act)},
        "handoff": {"recall_pct": pct(sum(r["pred"] == {"handoff": True} for r in hand), len(hand)),
                    "precision_pct": pct(sum("handoff" in r["expect"] for r in said_hand), len(said_hand)),
                    # the risky direction: the model acted on something it should have handed off
                    "acted_instead": [r["id"] for r in hand if tools(r["pred"])]},
        "exact_by_lang": by("lang"),
        "exact_by_cat": by("cat"),
        "latency_ms": {"median": round(statistics.median(walls)), "p95": round(walls[int(0.95 * (len(walls) - 1))])},
        "gen_tokens_per_s_median": round(statistics.median(tps), 1) if tps else None,
    }


def group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cases", default=str(ROOT / "datasets" / "eval" / "test.jsonl"))
    ap.add_argument("--name", help="results file name; default model file name plus mode")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-schema", action="store_true")
    a = ap.parse_args()
    self_check()

    model = Path(a.model).resolve()
    name = a.name or f"{model.stem}{'-cpu' if a.cpu else ''}{'-free' if a.no_schema else ''}"
    out = ROOT / "benchmarks" / "results"
    out.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(l) for l in Path(a.cases).read_text(encoding="utf-8").splitlines() if l.strip()]

    proc, load_s = start_server(model, a.port, a.ctx, not a.cpu)
    rows = []
    try:
        ask(a.port, "hello", not a.no_schema)  # warm-up, not scored
        for i, c in enumerate(cases, 1):
            content, wall, t = ask(a.port, c["text"], not a.no_schema)
            pred = parse(content)
            valid = pred is not None and not reply_errors(pred)
            rows.append({**c, "raw": content, "pred": pred, "valid": valid, "exact": valid and same(pred, c["expect"]),
                         "ms": round(wall, 1), "tps": t.get("predicted_per_second")})
            if i % 50 == 0 or i == len(cases):
                print(f"{i}/{len(cases)}", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"model": model.name, "file_mb": round(model.stat().st_size / 2**20), "mode": "cpu" if a.cpu else "gpu",
               "schema_constrained": not a.no_schema, "load_s": round(load_s, 2), **summarize(rows)}
    (out / f"{name}.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
