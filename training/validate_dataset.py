"""Check a JSONL dataset: every line has id, lang, cat, text and expect, ids and texts are unique, and every expect
reply passes schemas/local-reply.schema.json.

Usage: python training/validate_dataset.py datasets/eval/test.jsonl [more.jsonl ...]
Exit code 0 when every file is clean, 1 otherwise.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "schemas" / "local-reply.schema.json").read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA)
LANGS = {"en", "roman", "ur"}
FIELDS = {"id", "lang", "cat", "text", "expect"}


def reply_errors(reply):
    """Schema errors for one reply, as short strings. Empty when the reply is valid."""
    return [e.message for e in VALIDATOR.iter_errors(reply)]


def check_file(path):
    errors, ids, texts, rows = [], set(), set(), []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{n}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"{where}: not JSON: {e}")
            continue
        if set(row) != FIELDS:
            errors.append(f"{where}: fields {sorted(row)}, want {sorted(FIELDS)}")
            continue
        if row["lang"] not in LANGS:
            errors.append(f"{where}: lang {row['lang']!r} not in {sorted(LANGS)}")
        if row["id"] in ids:
            errors.append(f"{where}: duplicate id {row['id']}")
        key = row["text"].strip().lower()
        if key in texts:
            errors.append(f"{where}: duplicate text {row['text']!r}")
        ids.add(row["id"])
        texts.add(key)
        errors += [f"{where} ({row['id']}): {m}" for m in reply_errors(row["expect"])]
        rows.append(row)
    return rows, errors


def self_check():
    """The schema accepts the shapes it should and refuses the rest."""
    assert not reply_errors({"handoff": True})
    assert not reply_errors({"steps": [{"do": "volume", "arg": "down"}, {"do": "volume", "arg": "40"}]})
    assert reply_errors({"handoff": False})
    assert reply_errors({"steps": []})
    assert reply_errors({"steps": [{"do": "volume", "arg": "101"}]})
    assert reply_errors({"steps": [{"do": "shell", "arg": "rm -rf"}]})
    assert reply_errors({"steps": [{"do": "open_url", "arg": "file:///C:/x.exe"}]})
    assert reply_errors({"steps": [{"do": "media", "arg": "pause"}] * 4})
    assert reply_errors({"steps": [{"do": "open", "arg": "Chrome", "extra": 1}]})


def main(paths):
    self_check()
    bad = False
    for path in paths:
        rows, errors = check_file(path)
        for e in errors:
            print(e)
        bad |= bool(errors)
        handoff = sum(1 for r in rows if "handoff" in r["expect"])
        langs = dict(Counter(r["lang"] for r in rows))
        print(f"{path}: {len(rows)} rows, {handoff} handoff, langs {langs}, {len(errors)} errors")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
