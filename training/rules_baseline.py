"""A keyword rule parser for the same task, as a no-model baseline. Scored on the same test set as the models.

It knows the same app, site and number vocabulary the model was trained on (generate_dataset.py), which stands in
for Zor UI's list of installed apps. Anything it can't parse hands off, like the model.

Usage: python training/rules_baseline.py [cases.jsonl]
Writes benchmarks/results/rules-baseline.jsonl and .summary.json, same format as evaluate.py.
"""
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import generate_dataset as g  # noqa: E402  (vocabulary only)
from evaluate import ROOT, same, summarize  # noqa: E402
from validate_dataset import reply_errors  # noqa: E402

HANDOFF = {"handoff": True}

# ---- vocabulary from the training generator
APP_BY_FORM = {f: canon for canon, forms, ur in g.APPS for f in forms + ur}
SITE_BY_FORM = {f: url for url, forms, ur in g.SITES for f in forms + ur}
NUMBER_WORDS = {w: n for words in g.NUM_WORDS.values() for n, w in words.items()}

FILLERS = r"\b(please|plz|zor|hey|yaar|bhai|zara|na|now|jaldi|thanks|can you|could you|for me)\b|پلیز|ذرا|زور|جلدی"
SPLIT = r"\s*(?:,\s*and then|,\s*then|,\s*and|\band then\b|\band\b|\bthen\b|\baur phir\b|\baur\b|\bphir\b|،|,|\sاور\s|\sپھر\s)\s*"

UP = r"\b(up|louder|increase|raise|barhao|barha|tez|zyada|oonchi|more)\b|بڑھا|تیز|اونچی|زیادہ"
DOWN = r"\b(down|lower|decrease|quieter|reduce|kam|halki|dheemi|neeche|dim|darker)\b|کم|ہلکی|دھیمی"
ON = r"\b(on|enable|chalao|chalu|connect)\b|آن|چلاؤ"
OFF = r"\b(off|disable|band)\b|بند|آف"
OPEN_VERB = r"^(open up|open|launch|start up|start|fire up|bring up|run|go to|take me to|visit|load|pull up)\s+(.+)$"
OPEN_VERB_AFTER = r"^(.+?)\s+(kholo|khol do|khol dein|kholna|open karo|open kar do|chalao|chala do|start karo|start kar do|par jao|pe jao)$"
OPEN_VERB_UR = r"^(.+?)\s+(کھولو|کھول دو|کھولیں|چلاؤ|چلا دو|اوپن کرو|سٹارٹ کرو|پر جاؤ)$"


def norm(text):
    t = re.sub(FILLERS, " ", text.lower())
    t = re.sub(r"[.!?۔]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def number(t):
    m = re.search(r"\b(100|[1-9]?[0-9])\s*%?", t)
    if m:
        return m.group(1)
    for w, n in sorted(NUMBER_WORDS.items(), key=lambda x: -len(x[0])):
        if re.search(rf"(^|\s){re.escape(w)}($|\s)", t):
            return str(n)
    if re.search(r"\b(full|max|maximum|all the way)\b|پوری|فل", t):
        return "100"
    if re.search(r"\b(half|aadhi)\b|آدھی", t):
        return "50"
    return None


def volume(t):
    if not re.search(r"\b(volume|awaz|sound|audio|loud|louder|quiet|quieter|mute|unmute)\b|آواز|والیوم|میوٹ", t):
        return None
    if re.search(r"\bunmute\b|ان میوٹ|mute (khatam|hatao)|میوٹ ختم|sound (back )?on|wapas", t):
        return {"do": "volume", "arg": "unmute"}
    if re.search(r"\bmute\b|میوٹ|awaz band|آواز بند|sound band|silence", t):
        return {"do": "volume", "arg": "mute"}
    n = number(t)
    if n is not None:
        return {"do": "volume", "arg": n}
    if re.search(UP, t):
        return {"do": "volume", "arg": "up"}
    if re.search(DOWN, t):
        return {"do": "volume", "arg": "down"}
    return None


def brightness(t):
    if not re.search(r"\b(brightness|bright|brighter|brighten|dim|roshni|screen)\b|برائٹنس|روشنی", t):
        return None
    n = number(t)
    if n is not None and n != "0":
        return {"do": "brightness", "arg": n}
    if re.search(UP + r"|\b(brighter|brighten|roshan)\b", t):
        return {"do": "brightness", "arg": "up"}
    if re.search(DOWN, t):
        return {"do": "brightness", "arg": "down"}
    return None


def media(t):
    if re.search(r"\b(next|skip|agla)\b|اگلا|سکپ", t):
        return {"do": "media", "arg": "next"}
    if re.search(r"\b(previous|pichla|last song|go back)\b|پچھلا", t):
        return {"do": "media", "arg": "previous"}
    if re.search(r"\b(pause|rok|roko)\b|روک|پاز|(music|gaana|song)\s+(band|stop)|stop (the )?music|stop playing", t):
        return {"do": "media", "arg": "pause"}
    if re.search(r"\b(resume|unpause|continue)\b|^play music$|^(music|gaana) (chalao|chalu karo)$|^(میوزک|گانا) چلاؤ$", t):
        return {"do": "media", "arg": "play"}
    return None


def radio(t):
    m = re.search(r"\b(wi-?fi|wi fi|bluetooth)\b|وائی فائی|بلوٹوتھ", t)
    if not m:
        return None
    which = "bluetooth" if re.search(r"bluetooth|بلوٹوتھ", t) else "wifi"
    if re.search(r"\b(toggle|flip)\b", t):
        return {"do": "radio", "which": which, "state": "toggle"}
    if re.search(OFF, t):
        return {"do": "radio", "which": which, "state": "off"}
    if re.search(ON, t):
        return {"do": "radio", "which": which, "state": "on"}
    return None


def power(t):
    if re.search(r"\b(in|after|baad)\s+\d+|\btonight\b", t):
        return None  # scheduled power actions are not a local tool
    if re.search(r"\block\b|لاک", t):
        return {"do": "power", "arg": "lock"}
    if re.search(r"\b(sleep|sula)\b|سلا|سلیپ", t):
        return {"do": "power", "arg": "sleep"}
    if re.search(r"\b(restart|reboot)\b|ری سٹارٹ|دوبارہ شروع", t):
        return {"do": "power", "arg": "restart"}
    if re.search(r"\b(log ?out|log off|sign (me )?out)\b|لاگ آؤٹ|سائن آؤٹ", t):
        return {"do": "power", "arg": "logout"}
    if re.search(r"\bshut ?down\b|power off|turn off the (computer|pc|laptop)|(pc|computer|laptop) band|(کمپیوٹر|لیپ ٹاپ|پی سی) بند", t):
        return {"do": "power", "arg": "shutdown"}
    return None


def metrics(t):
    if not re.search(r"\b(usage|use|busy|load|free|left|space|stats|performance|check|kitna|kitni)\b|کتنا|کتنی|استعمال|چیک|مصروف", t):
        return None
    if re.search(r"\b(cpu|processor)\b|سی پی یو|پروسیسر", t):
        return {"do": "metrics", "arg": "cpu"}
    if re.search(r"\b(ram|memory)\b|ریم|میموری", t):
        return {"do": "metrics", "arg": "memory"}
    if re.search(r"\b(disk|storage|drive)\b|ڈسک|سٹوریج", t):
        return {"do": "metrics", "arg": "disk"}
    if re.search(r"\b(system|pc|computer)\b|سسٹم|کمپیوٹر", t):
        return {"do": "metrics", "arg": ""}
    return None


def search(t):
    for p in [r"^(?:search (?:for|the web for|online for)|google|search|look up|show me results for|do a google search for)\s+(.+?)(?: on google)?$",
              r"^(.+?)\s+(?:search karo|search kar do|google karo|talash karo)$", r"^google (?:karo|pe|par)\s+(.+?)(?: dhoondo)?$",
              r"^(.+?)\s+(?:تلاش کرو|گوگل کرو|سرچ کرو)$", r"^گوگل پر\s+(.+?)\s+ڈھونڈو$"]:
        m = re.match(p, t)
        if m:
            return {"do": "search", "arg": m.group(1).strip()}
    return None


SERVICE = {"spotify": "spotify", "youtube music": "youtube music", "youtube": "youtube", "yt": "youtube",
           "سپوٹیفائی": "spotify", "یوٹیوب": "youtube"}


def play(t):
    svc = ""
    m = re.match(r"^(?:on |using )?(youtube music|youtube|yt|spotify|یوٹیوب|سپوٹیفائی)\s+(?:pe|par|پر)\s+(.+)$", t)
    if m:
        svc, t = SERVICE[m.group(1)], m.group(2)
    m = re.match(r"^(.+?)\s+(?:on|using)\s+(youtube music|youtube|yt|spotify)$", t)
    if m:
        t, svc = m.group(1), SERVICE[m.group(2)]
    m = re.match(r"^(?:play some|play|put on|i want to listen to)\s+(.+)$", t) \
        or re.match(r"^(.+?)\s+(?:ka gaana|ke gaane|ka song)?\s*(?:chalao|lagao|bajao|sunao|laga do)$", t) \
        or re.match(r"^(.+?)\s+(?:کا گانا|کے گانے)?\s*(?:چلاؤ|لگاؤ|سناؤ)$", t)
    if not m:
        return None
    q = re.sub(r"\s+(songs|ka gaana|ke gaane|گانا)$", "", m.group(1)).strip()
    if not q or q in APP_BY_FORM or q in SITE_BY_FORM or re.fullmatch(r"music|gaana|میوزک|گانا", q):
        return None
    return {"do": "play", "query": q, "service": svc}


def open_cmd(t):
    m = re.match(OPEN_VERB, t)
    name = m.group(2) if m else None
    if not name:
        m = re.match(OPEN_VERB_AFTER, t) or re.match(OPEN_VERB_UR, t)
        name = m.group(1) if m else None
    if not name:
        return None
    name = re.sub(r"^the |\s+(website|site|in the browser|ki website|ki site|کی ویب سائٹ)$", "", name).strip()
    if name in SITE_BY_FORM:
        return {"do": "open_url", "arg": SITE_BY_FORM[name]}
    if name in APP_BY_FORM:
        return {"do": "open", "arg": APP_BY_FORM[name]}
    return None  # an unknown name could be anything ("open it", "open my resume"): hand off


def parse_part(t):
    for f in (volume, brightness, radio, power, media, metrics, search, open_cmd, play):
        step = f(t)
        if step:
            return step
    return None


def parse(text):
    t = norm(text)
    if not t:
        return HANDOFF
    parts = [p for p in re.split(SPLIT, t) if p]
    if len(parts) > 3:
        return HANDOFF
    steps = [parse_part(p) for p in parts]
    if not all(steps):
        return HANDOFF
    return {"steps": steps}


def self_check():
    assert parse("volume kam karo") == {"steps": [{"do": "volume", "arg": "down"}]}
    assert parse("open chrome and mute") == {"steps": [{"do": "open", "arg": "Chrome"}, {"do": "volume", "arg": "mute"}]}
    assert parse("send ali a message") == HANDOFF
    assert parse("wifi band karo") == {"steps": [{"do": "radio", "which": "wifi", "state": "off"}]}


def main():
    self_check()
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "datasets" / "eval" / "test.jsonl"
    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        pred = parse(c["text"])
        ms = (time.perf_counter() - t0) * 1000
        valid = not reply_errors(pred)
        rows.append({**c, "raw": json.dumps(pred, ensure_ascii=False), "pred": pred, "valid": valid,
                     "exact": valid and same(pred, c["expect"]), "ms": round(ms, 3), "tps": None})
    out = ROOT / "benchmarks" / "results"
    with open(out / "rules-baseline.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"model": "rules-baseline", **summarize(rows)}
    (out / "rules-baseline.summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
