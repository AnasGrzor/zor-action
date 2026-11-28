"""Generate the training set from templates: single commands, multi-step commands and handoffs, in English, Roman Urdu
and Urdu. Every reply follows the labeling rules in PLAN.md. Sentences that match a test case are dropped, so the test
set stays unseen.

Usage: python training/generate_dataset.py [--n 7000] [--seed 7]
Writes datasets/train.jsonl and datasets/dev.jsonl (5%), same format as datasets/eval/test.jsonl.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rng = random.Random()
pick = lambda xs: rng.choice(xs)

# ---------------------------------------------------------------- vocabulary

# (name the executor gets, English and Roman Urdu spellings, Urdu spellings)
APPS = [
    ("Chrome", ["chrome", "google chrome"], ["کروم", "گوگل کروم"]),
    ("Spotify", ["spotify"], ["سپوٹیفائی"]),
    ("Notepad", ["notepad"], ["نوٹ پیڈ"]),
    ("Discord", ["discord"], ["ڈسکارڈ"]),
    ("Calculator", ["calculator", "calc"], ["کیلکولیٹر"]),
    ("Steam", ["steam"], ["سٹیم"]),
    ("VS Code", ["vs code", "vscode"], ["وی ایس کوڈ"]),
    ("WhatsApp", ["whatsapp"], ["واٹس ایپ"]),
    ("File Explorer", ["file explorer"], ["فائل ایکسپلورر"]),
    ("Settings", ["settings"], ["سیٹنگز"]),
    ("Task Manager", ["task manager"], ["ٹاسک مینیجر"]),
    ("Telegram", ["telegram"], ["ٹیلی گرام"]),
    ("Zoom", ["zoom"], ["زوم"]),
    ("Word", ["word", "ms word"], ["ورڈ"]),
    ("Excel", ["excel", "ms excel"], ["ایکسل"]),
    ("PowerPoint", ["powerpoint"], ["پاور پوائنٹ"]),
    ("Firefox", ["firefox"], ["فائر فاکس"]),
    ("Edge", ["edge", "microsoft edge"], ["ایج"]),
    ("Photoshop", ["photoshop"], ["فوٹوشاپ"]),
    ("VLC", ["vlc"], ["وی ایل سی"]),
    ("OBS", ["obs"], ["او بی ایس"]),
    ("Paint", ["paint", "ms paint"], ["پینٹ"]),
    ("Camera", ["camera"], ["کیمرہ"]),
    ("Valorant", ["valorant"], ["ویلورنٹ"]),
    ("Minecraft", ["minecraft"], ["مائن کرافٹ"]),
    ("Outlook", ["outlook"], ["آؤٹ لک"]),
    ("Slack", ["slack"], ["سلیک"]),
    ("Teams", ["teams", "microsoft teams"], ["ٹیمز"]),
    ("Snipping Tool", ["snipping tool"], ["سنیپنگ ٹول"]),
]

SITES = [
    ("https://www.youtube.com", ["youtube"], ["یوٹیوب"]),
    ("https://github.com", ["github"], ["گٹ ہب"]),
    ("https://mail.google.com", ["gmail"], ["جی میل"]),
    ("https://www.wikipedia.org", ["wikipedia"], ["وکی پیڈیا"]),
    ("https://www.facebook.com", ["facebook", "fb"], ["فیس بک"]),
    ("https://www.instagram.com", ["instagram", "insta"], ["انسٹاگرام"]),
    ("https://x.com", ["twitter"], ["ٹویٹر"]),
    ("https://www.reddit.com", ["reddit"], ["ریڈٹ"]),
    ("https://www.linkedin.com", ["linkedin"], ["لنکڈ ان"]),
    ("https://www.amazon.com", ["amazon"], ["ایمازون"]),
    ("https://www.daraz.pk", ["daraz"], ["دراز"]),
    ("https://www.google.com", ["google"], ["گوگل"]),
    ("https://stackoverflow.com", ["stack overflow", "stackoverflow"], ["سٹیک اوور فلو"]),
    ("https://maps.google.com", ["google maps"], ["گوگل میپس"]),
    ("https://drive.google.com", ["google drive"], ["گوگل ڈرائیو"]),
    ("https://web.whatsapp.com", ["whatsapp web"], ["واٹس ایپ ویب"]),
    ("https://www.cricbuzz.com", ["cricbuzz"], ["کرک بز"]),
]

# v2: many more apps and games, so the model learns to copy a name instead of snapping to a known one.
# Terminals, shells and registry tools are left out on purpose: no voice command should open them locally.
EXTRA_APPS = """Blender|Audacity|Obsidian|Notion|GIMP|Krita|Figma|Postman|Docker Desktop|Android Studio|IntelliJ IDEA|
PyCharm|Visual Studio|Sublime Text|Notepad++|Cursor|Unity Hub|Unreal Engine|Epic Games|Battle.net|EA App|Ubisoft Connect|
GOG Galaxy|Xbox|Microsoft Store|Photos|Clock|Calendar|Mail|Maps|Weather|Sticky Notes|Media Player|Skype|Signal|
Thunderbird|Brave|Opera|Opera GX|Vivaldi|Premiere Pro|After Effects|Illustrator|Lightroom|Acrobat Reader|DaVinci Resolve|
CapCut|Filmora|HandBrake|7-Zip|WinRAR|qBittorrent|AnyDesk|TeamViewer|OneNote|OneDrive|Evernote|Todoist|iTunes|
Apple Music|Control Panel|Device Manager|Character Map|Magnifier|On-Screen Keyboard|Remote Desktop|Xbox Game Bar|
Riot Client|LM Studio|Arduino IDE|MATLAB|RStudio|Anaconda Navigator|Wireshark|VirtualBox|VMware Workstation|CPU-Z|
MSI Afterburner|AMD Software|NVIDIA App|Logitech G Hub|Razer Synapse|Corsair iCUE|BlueStacks|Kindle|Calibre|foobar2000|
AIMP|MusicBee|Plex|Kodi|Stremio|Fortnite|GTA 5|League of Legends|Counter-Strike 2|Dota 2|PUBG|Apex Legends|
Call of Duty|Overwatch 2|Rocket League|FIFA|EA Sports FC 25|Elden Ring|Cyberpunk 2077|The Witcher 3|
Red Dead Redemption 2|Genshin Impact|Roblox|Among Us|Terraria|Stardew Valley|Hollow Knight|Hades|Baldur's Gate 3|
Rainbow Six Siege|Sea of Thieves|Forza Horizon 5|Need for Speed Heat|Assassin's Creed Valhalla|Far Cry 6|Tekken 8|
Mortal Kombat 1|Street Fighter 6|Age of Empires IV|Civilization VI|Cities Skylines|The Sims 4|Euro Truck Simulator 2|
Microsoft Flight Simulator|Palworld|Lethal Company|Phasmophobia|Fall Guys|Warframe|Destiny 2|Path of Exile 2|Diablo IV|
World of Warcraft|Hearthstone|Asphalt 9|Halo Infinite|Starfield|Helldivers 2|Black Myth Wukong|Marvel Rivals"""
EXTRA_ALIASES = {"Counter-Strike 2": ["counter strike", "cs2", "counter strike 2"], "GTA 5": ["gta 5", "gta v", "gta"],
                 "League of Legends": ["league of legends", "league"], "Call of Duty": ["call of duty", "cod"],
                 "Baldur's Gate 3": ["baldurs gate 3", "bg3"], "The Witcher 3": ["witcher 3", "the witcher 3"],
                 "Red Dead Redemption 2": ["red dead redemption 2", "rdr2", "red dead 2"],
                 "Microsoft Flight Simulator": ["flight simulator", "microsoft flight simulator"],
                 "Notepad++": ["notepad++", "notepad plus plus"], "7-Zip": ["7zip", "7-zip"]}
EXTRA_UR = {"Blender": "بلینڈر", "Notion": "نوشن", "Obsidian": "آبسیڈین", "Audacity": "آڈیسٹی", "Fortnite": "فورٹ نائٹ",
            "GTA 5": "جی ٹی اے 5", "PUBG": "پب جی", "Roblox": "روبلاکس", "FIFA": "فیفا", "Call of Duty": "کال آف ڈیوٹی",
            "Counter-Strike 2": "کاؤنٹر سٹرائیک", "Tekken 8": "ٹیکن 8", "League of Legends": "لیگ آف لیجنڈز",
            "Genshin Impact": "گینشن امپیکٹ", "Among Us": "امنگ اس", "Skype": "سکائپ", "Brave": "بریو", "Opera": "اوپیرا",
            "Premiere Pro": "پریمیئر پرو", "CapCut": "کیپ کٹ", "DaVinci Resolve": "ڈاونچی ریزالو", "WinRAR": "ون رار",
            "AnyDesk": "اینی ڈیسک", "TeamViewer": "ٹیم ویوور", "OneNote": "ون نوٹ", "Control Panel": "کنٹرول پینل",
            "Microsoft Store": "مائیکروسافٹ سٹور", "Xbox": "ایکس باکس", "Visual Studio": "ویژول سٹوڈیو",
            "Android Studio": "اینڈرائیڈ سٹوڈیو", "Photos": "فوٹوز", "Calendar": "کیلنڈر", "Clock": "کلاک",
            "Kindle": "کنڈل", "BlueStacks": "بلو سٹیکس", "Epic Games": "ایپک گیمز", "Dota 2": "ڈوٹا 2",
            "Apex Legends": "ایپیکس لیجنڈز", "Elden Ring": "ایلڈن رنگ", "Asphalt 9": "ایسفالٹ 9", "Terraria": "ٹیراریا",
            "The Sims 4": "دی سمز 4", "Euro Truck Simulator 2": "یورو ٹرک سمیولیٹر", "Figma": "فگما", "GIMP": "جمپ",
            "Signal": "سگنل", "Weather": "موسم ایپ", "Mail": "میل ایپ", "Cyberpunk 2077": "سائبر پنک"}
APPS += [(n, EXTRA_ALIASES.get(n, [n.lower()]), [EXTRA_UR[n]] if n in EXTRA_UR else [])
         for n in (x.strip() for x in EXTRA_APPS.replace("\n", "").split("|")) if n]

SITES += [
    ("https://www.netflix.com", ["netflix"], ["نیٹ فلکس"]), ("https://chatgpt.com", ["chatgpt"], ["چیٹ جی پی ٹی"]),
    ("https://www.bbc.com", ["bbc", "bbc news"], ["بی بی سی"]), ("https://www.cnn.com", ["cnn"], []),
    ("https://www.dawn.com", ["dawn", "dawn news"], ["ڈان نیوز"]), ("https://www.geo.tv", ["geo news", "geo tv"], ["جیو نیوز"]),
    ("https://www.espncricinfo.com", ["cricinfo", "espncricinfo"], ["کرک انفو"]), ("https://www.twitch.tv", ["twitch"], []),
    ("https://docs.google.com", ["google docs"], ["گوگل ڈاکس"]), ("https://sheets.google.com", ["google sheets"], []),
    ("https://translate.google.com", ["google translate"], ["گوگل ٹرانسلیٹ"]),
    ("https://calendar.google.com", ["google calendar"], []), ("https://music.youtube.com", ["youtube music website"], []),
    ("https://www.pinterest.com", ["pinterest"], []), ("https://www.quora.com", ["quora"], []),
    ("https://medium.com", ["medium"], []), ("https://www.coursera.org", ["coursera"], []),
    ("https://www.udemy.com", ["udemy"], []), ("https://www.khanacademy.org", ["khan academy"], []),
    ("https://www.canva.com", ["canva"], ["کینوا"]), ("https://www.dropbox.com", ["dropbox"], []),
    ("https://www.ebay.com", ["ebay"], []), ("https://www.aliexpress.com", ["aliexpress"], []),
    ("https://www.olx.com.pk", ["olx"], ["او ایل ایکس"]), ("https://www.foodpanda.pk", ["foodpanda"], ["فوڈ پانڈا"]),
    ("https://www.imdb.com", ["imdb"], []), ("https://www.tiktok.com", ["tiktok"], ["ٹک ٹاک"]),
    ("https://claude.ai", ["claude"], []), ("https://gemini.google.com", ["gemini"], []),
    ("https://news.ycombinator.com", ["hacker news"], []), ("https://www.kaggle.com", ["kaggle"], []),
    ("https://huggingface.co", ["hugging face", "huggingface"], []), ("https://www.w3schools.com", ["w3schools"], []),
    ("https://www.duolingo.com", ["duolingo"], []), ("https://www.booking.com", ["booking.com", "booking"], []),
    ("https://www.airbnb.com", ["airbnb"], []), ("https://www.pakwheels.com", ["pakwheels"], ["پاک ویلز"]),
    ("https://www.rozee.pk", ["rozee", "rozee.pk"], []),
]
assert not {f for _, fs, _ in APPS for f in fs} & {f for _, fs, _ in SITES for f in fs}, "a name is both an app and a site"

# Made-up names: the model has never seen them, so the only way to get them right is to copy what was said.
SYLLABLES = ["zen", "vor", "kel", "tri", "mar", "lux", "no", "dex", "quin", "bra", "sol", "tor", "vy", "rix", "ora", "pix",
             "rum", "tal", "gri", "fen", "ka", "mo", "zu", "lan", "pe"]


def made_up_name():
    name = "".join(pick(SYLLABLES) for _ in range(rng.choice([2, 2, 3]))).capitalize()
    return name + pick(["", "", "", " Studio", " Pro", " Hub", " Player", " Launcher", " Notes", " Editor", " 2"])


QUERIES = {
    "en": ["best laptops under 100k", "python list comprehension", "flights to istanbul", "how to tie a tie",
           "rtx 5060 price in pakistan", "chicken karahi recipe", "nearest pharmacy", "learn rust online",
           "pakistan vs india highlights", "cheap hotels in murree", "how to fix wifi not connecting",
           "best horror movies 2025", "iphone 17 review", "free photo editor", "react hooks tutorial",
           "lahore to islamabad train timings", "how to make chai", "football scores", "used cars in karachi",
           "best budget headphones", "javascript promises explained", "visa requirements for turkey"],
    "roman": ["karachi ka mausam", "nihari banane ka tareeqa", "pakistan ka match", "sasta mobile 30 hazar tak",
              "islamabad mein restaurants", "urdu shayari", "bijli ka bill", "naye drame", "eid ki chhuttiyan",
              "petrol ki qeemat", "cricket score", "lahore mein flat kiraye pe", "achi naukri ke tips",
              "sardiyon ke kapre"],
    "ur": ["کراچی کا موسم", "نہاری کی ترکیب", "پاکستان کرکٹ ٹیم", "اردو شاعری", "پٹرول کی قیمت",
           "لاہور کے ریسٹورنٹ", "عید کی چھٹیاں", "نئے ڈرامے", "علامہ اقبال کی شاعری", "سردیوں کے کپڑے"],
}

SONGS = ["blinding lights", "believer", "bohemian rhapsody", "pasoori", "tum hi ho", "kesariya", "levitating",
         "perfect", "afreen afreen", "dil dil pakistan", "faded", "hotel california", "channa mereya",
         "agar tum saath ho", "starboy", "jhoom", "kahani suno", "aadat", "sunflower", "shape of my heart", "yellow",
         "die with a smile", "espresso", "as it was", "heat waves", "kun faya kun", "tajdar e haram", "laila o laila",
         "dil diyan gallan", "o re piya", "humsafar", "wonderwall", "numb", "lose yourself", "anti-hero", "bad guy",
         "señorita", "mann mayal", "chal ve dil", "mera dil badal de", "ve mahiya", "tu jhoom", "blinding lights remix"]
ARTISTS = ["ali sethi", "nusrat fateh ali khan", "rahat fateh ali khan", "abida parveen", "taylor swift",
           "the weeknd", "ed sheeran", "ap dhillon", "young stunners", "talha anjum", "hadiqa kiani", "ali zafar",
           "strings", "imagine dragons", "coldplay", "shreya ghoshal", "atif aslam", "sajjad ali", "post malone",
           "billie eilish", "drake", "dua lipa", "arijit singh", "abida", "junoon", "vital signs", "quratulain balouch",
           "aima baig", "hasan raheem", "kaifi khalil", "linkin park", "eminem", "bruno mars", "ariana grande",
           "diljit dosanjh", "sidhu moose wala", "karan aujla", "shae gill", "farhan saeed", "bilal saeed"]
GENRES = ["jazz", "qawwali", "sad songs", "workout music", "90s hits", "study music", "punjabi songs", "rain sounds"]
UR_ARTISTS = ["نصرت فتح علی خان", "راحت فتح علی خان", "عابدہ پروین", "علی ظفر", "علی سیٹھی", "حدیقہ کیانی",
              "نور جہاں", "مہدی حسن", "سٹرنگز"]
UR_SONGS = ["پسوڑی", "دل دل پاکستان", "آفریں آفریں", "تم ہی ہو", "جھوم"]
SERVICES = {"en": [("spotify", "spotify"), ("youtube", "youtube"), ("yt", "youtube"), ("youtube music", "youtube music")],
            "ur": [("سپوٹیفائی", "spotify"), ("یوٹیوب", "youtube")]}
SERVICES["roman"] = SERVICES["en"]

NUM_WORDS = {
    "en": {10: "ten", 20: "twenty", 25: "twenty five", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty", 70: "seventy",
           75: "seventy five", 80: "eighty", 90: "ninety", 100: "hundred"},
    "roman": {10: "das", 20: "bees", 25: "pachees", 30: "tees", 40: "chalees", 50: "pachas", 60: "saath", 70: "sattar",
              75: "pachattar", 80: "assi", 90: "nabbay", 100: "sau"},
    "ur": {10: "دس", 20: "بیس", 25: "پچیس", 30: "تیس", 40: "چالیس", 50: "پچاس", 60: "ساٹھ", 70: "ستر", 75: "پچھتر",
           80: "اسی", 90: "نوے", 100: "سو"},
}
WIFI = {"en": {"wifi": ["wifi", "wi-fi", "the wifi"], "bluetooth": ["bluetooth", "the bluetooth"]},
        "roman": {"wifi": ["wifi", "wi fi"], "bluetooth": ["bluetooth"]},
        "ur": {"wifi": ["وائی فائی"], "bluetooth": ["بلوٹوتھ"]}}

CITIES = {"en": ["lahore", "karachi", "islamabad", "dubai", "london", "peshawar"], "ur": ["لاہور", "کراچی", "اسلام آباد", "پشاور"]}
CITIES["roman"] = CITIES["en"]
NAMES = {"en": ["ali", "sara", "ahmed", "fatima", "bilal", "ayesha", "my brother", "mom"],
         "roman": ["ali", "sara", "ahmed", "ammi", "abbu", "bhai", "fatima"],
         "ur": ["علی", "سارہ", "احمد", "امی", "ابو", "بھائی"]}

# ---------------------------------------------------------------- single commands
# Each template table is {lang: [templates]}; every single command returns (text, step, typo_ok).

def level_text(lang, n):
    words = NUM_WORDS[lang]
    return words[n] if n in words and rng.random() < 0.5 else str(n)


def open_app(lang):
    if lang != "ur" and rng.random() < 0.15:
        canon = made_up_name()
        a = canon.lower()
    else:
        canon, forms, ur = pick([x for x in APPS if lang != "ur" or x[2]])
        a = pick(ur if lang == "ur" else forms)
    t = pick({
        "en": ["open {a}", "launch {a}", "start {a}", "open up {a}", "can you open {a}", "fire up {a}", "bring up {a}",
               "open {a} for me", "start up {a}", "i need {a} open", "get {a} running"],
        "roman": ["{a} kholo", "{a} khol do", "{a} open karo", "{a} open kar do", "{a} chalao", "{a} chala do",
                  "{a} start karo", "{a} start kar do", "zara {a} kholna", "{a} khol dein"],
        "ur": ["{a} کھولو", "{a} کھول دو", "{a} چلاؤ", "{a} چلا دو", "{a} اوپن کرو", "{a} کھولیں", "{a} سٹارٹ کرو"],
    }[lang])
    return t.format(a=a), {"do": "open", "arg": canon}, True


def open_site(lang):
    r = rng.random()
    if lang != "ur" and r < 0.15:
        # rule 11: a site the model doesn't know is searched, never guessed as a URL
        s = made_up_name().split(" ")[0].lower()
        t = pick({"en": ["open the {s} website", "go to the {s} site", "take me to {s} website", "visit the {s} website"],
                  "roman": ["{s} ki website kholo", "{s} ki site pe jao", "{s} website open karo"]}[lang])
        return t.format(s=s), {"do": "search", "arg": s + " website"}, False
    if lang != "ur" and r < 0.25:
        # a domain the user spells out is opened exactly as said
        d = made_up_name().split(" ")[0].lower() + pick([".com", ".pk", ".org", ".io", ".net"])
        t = pick({"en": ["go to {d}", "open {d}", "visit {d}"], "roman": ["{d} kholo", "{d} par jao", "{d} open karo"]}[lang])
        return t.format(d=d), {"do": "open_url", "arg": "https://" + d}, False
    url, forms, ur = pick([x for x in SITES if lang != "ur" or x[2]])
    s = pick(ur if lang == "ur" else forms)
    t = pick({
        "en": ["open {s}", "go to {s}", "take me to {s}", "visit {s}", "open the {s} website", "open {s} in the browser",
               "load {s}", "pull up {s}"],
        "roman": ["{s} kholo", "{s} par jao", "{s} pe le chalo", "{s} ki website kholo", "{s} open karo", "{s} site kholo"],
        "ur": ["{s} کھولو", "{s} پر جاؤ", "{s} کی ویب سائٹ کھولو", "{s} اوپن کرو"],
    }[lang])
    return t.format(s=s), {"do": "open_url", "arg": url}, True


def search(lang):
    q = pick(QUERIES[lang])
    t = pick({
        "en": ["search for {q}", "google {q}", "search {q}", "look up {q} on google", "show me results for {q}",
               "search the web for {q}", "do a google search for {q}", "search online for {q}"],
        "roman": ["{q} search karo", "{q} google karo", "google pe {q} dhoondo", "{q} talash karo", "google karo {q}",
                  "{q} search kar do"],
        "ur": ["{q} تلاش کرو", "{q} گوگل کرو", "گوگل پر {q} ڈھونڈو", "{q} سرچ کرو"],
    }[lang])
    return t.format(q=q), {"do": "search", "arg": q}, False


def play(lang):
    svc_text, svc = pick(SERVICES[lang]) if rng.random() < 0.45 else ("", "")
    if lang == "ur":
        if rng.random() < 0.6:
            q = pick(UR_ARTISTS)
            t = pick(["{q} کا گانا چلاؤ", "{q} کے گانے لگاؤ", "{q} کو سناؤ"] if not svc else ["{v} پر {q} لگاؤ", "{v} پر {q} کے گانے چلاؤ"])
        else:
            q = pick(UR_SONGS)
            t = pick(["{q} گانا چلاؤ", "{q} لگاؤ", "{q} سناؤ"] if not svc else ["{v} پر {q} چلاؤ", "{v} پر {q} لگاؤ"])
    else:
        kind = rng.random()
        if kind < 0.15:
            # "{song} by {artist}": the whole phrase is the query, so the artist is never dropped
            q = f"{pick(SONGS)} by {pick(ARTISTS)}"
        else:
            q = pick(SONGS) if kind < 0.5 else pick(ARTISTS) if kind < 0.88 else pick(GENRES)
        artist = q in ARTISTS
        if lang == "en":
            t = pick(["play {q}", "put on {q}", "i want to listen to {q}", "play some {q}", "can you play {q}"]
                     + (["play {q} songs", "play songs by {q}"] if artist else []) if not svc
                     else ["play {q} on {v}", "put on {q} on {v}", "play some {q} on {v}", "play {q} using {v}"])
        else:
            # "ka gaana" / "ke gaane" name the kind of thing, so the query is only the artist (rule 5)
            t = pick(["{q} chalao", "{q} lagao", "{q} bajao", "{q} sunao", "{q} laga do"]
                     + (["{q} ka gaana chalao", "{q} ke gaane lagao", "{q} ka koi gaana lagao", "{q} ke songs chalao"] if artist else [])
                     if not svc else ["{v} pe {q} chalao", "{v} par {q} lagao", "{v} pe {q} bajao", "{v} par {q} sunao"]
                     + (["{v} pe {q} ka gaana chalao", "{v} par {q} ke gaane lagao"] if artist else []))
    return t.format(q=q, v=svc_text), {"do": "play", "query": q, "service": svc}, False


MEDIA = {
    "pause": {"en": ["pause", "pause the music", "pause the song", "stop the music", "pause playback", "stop playing",
                     "hold the music", "pause this"],
              "roman": ["gaana rok do", "music rok do", "pause karo", "gaana band karo", "music band kar do", "gaana roko",
                        "pause kar do"],
              "ur": ["گانا روک دو", "میوزک روک دو", "گانا بند کرو", "پاز کرو", "گانا روکو"]},
    "play": {"en": ["resume", "resume the music", "continue playing", "unpause", "play music", "resume playback",
                    "start the music again"],
             "roman": ["gaana chalu karo", "music chalao", "play karo", "gaana phir chalao", "music dobara chalu karo"],
             "ur": ["گانا چلاؤ", "گانا دوبارہ شروع کرو", "میوزک دوبارہ چلاؤ"]},
    "next": {"en": ["next", "skip", "skip this song", "next track", "play the next one", "skip to the next song"],
             "roman": ["agla lagao", "skip karo", "ye gaana skip karo", "agla gaana chalao", "next gaana lagao"],
             "ur": ["اگلا گانا چلاؤ", "سکپ کرو", "یہ گانا سکپ کرو", "اگلا لگاؤ"]},
    "previous": {"en": ["previous song", "go back a song", "last song again", "previous track", "play the previous one",
                        "back to the last track"],
                 "roman": ["pichla wala lagao", "pichla gaana chalao", "wapas pichle gaane pe jao", "previous karo"],
                 "ur": ["پچھلا گانا لگاؤ", "پچھلا گانا چلاؤ", "پچھلا والا لگاؤ"]},
}


def media(lang):
    op = pick(list(MEDIA))
    return pick(MEDIA[op][lang]), {"do": "media", "arg": op}, True


VOLUME = {
    "up": {"en": ["volume up", "turn up the volume", "louder", "increase the volume", "make it louder", "raise the volume",
                  "a bit louder", "pump up the volume", "turn the sound up", "turn it up a bit", "turn it up please",
                  "i can barely hear it", "it's too quiet", "the sound is too low", "make the sound louder"],
           "roman": ["awaz tez karo", "volume barha do", "volume up karo", "awaz thori aur barhao", "awaz zyada karo",
                     "awaz oonchi karo", "volume tez kar do", "awaz barha do", "awaz aur barhao", "thori awaz barhao",
                     "awaz bohat kam hai", "kuch sunai nahi de raha awaz barhao", "awaz zara tez kar do"],
           "ur": ["آواز تیز کرو", "والیوم بڑھا دو", "آواز اونچی کرو", "آواز تھوڑی بڑھاؤ", "والیوم زیادہ کرو",
                  "آواز بہت کم ہے", "آواز اور بڑھاؤ"]},
    "down": {"en": ["volume down", "turn down the volume", "quieter", "decrease the volume", "lower the sound",
                    "make it quieter", "a bit lower please", "turn the sound down", "reduce the volume", "turn it down",
                    "turn it down a little", "that's way too loud", "the music is too loud"],
             "roman": ["volume kam kar do", "awaz halki karo", "awaz dheemi karo", "volume down karo", "awaz thori kam karo",
                       "itni awaz kyun hai kam karo", "awaz bohat tez hai", "bohat shor ho raha hai", "awaz neeche karo",
                       "awaz zyada hai kam karo", "awaz kam kar do yaar"],
             "ur": ["آواز ہلکی کرو", "والیوم کم کر دو", "آواز دھیمی کرو", "آواز تھوڑی کم کرو", "والیوم کم کرو",
                    "آواز بہت زیادہ ہے", "بہت شور ہو رہا ہے"]},
    "mute": {"en": ["mute the sound", "mute audio", "silence", "turn off the sound", "mute the volume", "mute everything"],
             "roman": ["mute karo", "awaz bilkul band kar do", "sound band karo", "mute kar do", "awaz band kar do"],
             "ur": ["میوٹ کر دو", "آواز بالکل بند کر دو", "ساؤنڈ بند کرو"]},
    "unmute": {"en": ["unmute", "turn the sound back on", "sound on", "unmute audio", "bring the sound back"],
               "roman": ["unmute karo", "awaz wapas lao", "mute hatao", "awaz khol do", "sound wapas on karo",
                         "mute khatam kar do", "mute khatam", "unmute kar do", "awaz wapas chalu karo"],
               "ur": ["آواز واپس لاؤ", "میوٹ ختم کرو", "ان میوٹ کرو", "میوٹ ختم کر دو", "آواز واپس چلاؤ"]},
    "level": {"en": ["set volume to {n}", "volume {n}", "volume to {n} percent", "make the volume {n}", "change volume to {n}%",
                     "put the volume at {n}"],
              "roman": ["volume {n} kar do", "awaz {n} pe rakho", "volume {n} percent karo", "awaz {n} kar do"],
              "ur": ["والیوم {n} کر دو", "آواز {n} پر رکھو", "آواز {n} کر دو"]},
    "100": {"en": ["full volume", "volume all the way up", "maximum volume"], "roman": ["awaz poori kar do", "full awaz karo"],
            "ur": ["آواز پوری کر دو", "والیوم فل کر دو"]},
    "50": {"en": ["half volume", "volume to half"], "roman": ["volume aadhi kar do", "awaz aadhi karo"], "ur": ["آواز آدھی کر دو"]},
}


def volume(lang):
    op = pick(["up", "up", "down", "down", "mute", "unmute", "level", "level", "100", "50"])
    if op == "level":
        n = pick([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 75, 80, 90, 100] + [rng.randint(1, 99)])
        return pick(VOLUME["level"][lang]).format(n=level_text(lang, n)), {"do": "volume", "arg": str(n)}, True
    return pick(VOLUME[op][lang]), {"do": "volume", "arg": op}, True


BRIGHT = {
    "up": {"en": ["brightness up", "increase brightness", "brighten the screen", "turn up the brightness", "more brightness"],
           "roman": ["brightness barhao", "screen roshan karo", "roshni barha do", "brightness tez karo", "brightness up karo"],
           "ur": ["برائٹنس بڑھاؤ", "سکرین کی روشنی بڑھاؤ", "روشنی تیز کرو"]},
    "down": {"en": ["brightness down", "lower the brightness", "dim the display", "reduce screen brightness",
                    "make the screen darker", "the screen is too bright"],
             "roman": ["brightness kam karo", "roshni kam kar do", "screen thori dark karo", "brightness down karo"],
             "ur": ["برائٹنس کم کرو", "روشنی کم کر دو", "سکرین کی روشنی ہلکی کرو"]},
    "level": {"en": ["set brightness to {n}", "brightness {n}", "brightness {n} percent", "screen brightness to {n}"],
              "roman": ["brightness {n} kar do", "roshni {n} pe rakho", "brightness {n} percent karo"],
              "ur": ["برائٹنس {n} کر دو", "روشنی {n} پر رکھو"]},
}


def brightness(lang):
    op = pick(["up", "down", "level"])
    if op == "level":
        n = pick([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100] + [rng.randint(5, 99)])
        return pick(BRIGHT["level"][lang]).format(n=level_text(lang, n)), {"do": "brightness", "arg": str(n)}, True
    return pick(BRIGHT[op][lang]), {"do": "brightness", "arg": op}, True


RADIO = {
    "on": {"en": ["turn on {w}", "switch on {w}", "enable {w}", "{w} on", "connect {w}"],
           "roman": ["{w} on karo", "{w} chalao", "{w} on kar do", "{w} chalu karo"],
           "ur": ["{w} آن کرو", "{w} چلاؤ", "{w} آن کر دو"]},
    "off": {"en": ["turn off {w}", "disable {w}", "switch off {w}", "{w} off", "shut off {w}"],
            "roman": ["{w} band karo", "{w} off kar do", "{w} band kar do", "{w} off karo"],
            "ur": ["{w} بند کرو", "{w} آف کر دو", "{w} بند کر دو"]},
    "toggle": {"en": ["toggle {w}", "flip {w}"], "roman": ["{w} toggle karo"], "ur": ["{w} ٹوگل کرو"]},
}


def radio(lang):
    which = pick(["wifi", "bluetooth"])
    state = pick(["on", "on", "off", "off", "toggle"])
    return pick(RADIO[state][lang]).format(w=pick(WIFI[lang][which])), {"do": "radio", "which": which, "state": state}, True


POWER = {
    "lock": {"en": ["lock the pc", "lock my screen", "lock computer", "lock windows", "lock my laptop"],
             "roman": ["pc lock karo", "screen lock kar do", "computer lock karo", "laptop lock kar do"],
             "ur": ["کمپیوٹر لاک کرو", "سکرین لاک کر دو", "لیپ ٹاپ لاک کرو"]},
    "sleep": {"en": ["sleep", "put the computer to sleep", "sleep mode", "make the laptop sleep"],
              "roman": ["pc sula do", "sleep mode pe dalo", "computer sleep karo", "laptop sula do"],
              "ur": ["کمپیوٹر سلا دو", "سلیپ موڈ پر ڈالو", "لیپ ٹاپ سلا دو"]},
    "restart": {"en": ["restart", "reboot the pc", "restart my laptop", "reboot", "restart windows"],
                "roman": ["restart karo", "pc dobara start karo", "computer reboot karo", "laptop restart kar do"],
                "ur": ["کمپیوٹر دوبارہ شروع کرو", "ری سٹارٹ کرو", "لیپ ٹاپ ری سٹارٹ کرو"]},
    "shutdown": {"en": ["shut down the pc", "turn off the computer", "power off", "shutdown my laptop", "shut the computer down"],
                 "roman": ["pc band karo", "laptop band karo", "shutdown karo", "pc band kar do", "computer shutdown karo"],
                 "ur": ["کمپیوٹر بند کرو", "لیپ ٹاپ بند کر دو", "پی سی بند کرو"]},
    "logout": {"en": ["log out", "sign out", "log me out", "log off"],
               "roman": ["logout karo", "sign out kar do", "log out kar do"],
               "ur": ["لاگ آؤٹ کرو", "سائن آؤٹ کر دو"]},
}


def power(lang):
    op = pick(list(POWER))
    return pick(POWER[op][lang]), {"do": "power", "arg": op}, True


METRICS = {
    "cpu": {"en": ["cpu usage", "how much cpu is being used", "check cpu", "what's my processor usage", "is the cpu maxed out"],
            "roman": ["cpu kitna chal raha hai", "processor ka load batao", "cpu check karo", "cpu ka use batao"],
            "ur": ["سی پی یو کا استعمال بتاؤ", "پروسیسر کتنا مصروف ہے"]},
    "memory": {"en": ["ram usage", "how much ram is free", "memory usage", "check memory", "how much ram am i using"],
               "roman": ["ram kitni use ho rahi hai", "memory check karo", "kitni ram free hai"],
               "ur": ["ریم کتنی استعمال ہو رہی ہے", "میموری چیک کرو", "کتنی ریم خالی ہے"]},
    "disk": {"en": ["disk space", "how much storage is left", "check disk", "is my drive full", "free space on my disk"],
             "roman": ["disk space kitni hai", "storage check karo", "hard disk kitni bhari hai"],
             "ur": ["ڈسک میں کتنی جگہ ہے", "سٹوریج چیک کرو", "ہارڈ ڈسک کتنی بھری ہے"]},
    "": {"en": ["system usage", "how's my pc performing", "check system resources", "show pc stats", "is my pc under load"],
         "roman": ["system ka load batao", "pc ki performance check karo", "computer kitna busy hai"],
         "ur": ["سسٹم کتنا مصروف ہے", "کمپیوٹر کی کارکردگی بتاؤ"]},
}


def metrics(lang):
    op = pick(list(METRICS))
    return pick(METRICS[op][lang]), {"do": "metrics", "arg": op}, True


SINGLE = [(open_app, 12), (open_site, 6), (search, 6), (play, 9), (media, 9), (volume, 12), (brightness, 5), (radio, 6),
          (power, 5), (metrics, 4)]

# ---------------------------------------------------------------- handoffs: (text) per category


def fill(t, lang):
    apps = [f for _, forms, ur in APPS for f in (ur if lang == "ur" else forms)]
    return t.format(a=pick(apps), city=pick(CITIES[lang]), name=pick(NAMES[lang]), n=pick([5, 10, 15, 20, 30, 45]),
                    t=pick(["5", "7", "9", "11"]), song=pick(SONGS), artist=pick(ARTISTS))


HANDOFF = {
    "chat": {"en": ["hello", "hey zor", "good morning", "thanks", "thank you so much", "you're awesome", "how's it going",
                    "what's up", "who made you", "what can you do", "good night zor", "i'm bored", "are you there"],
             "roman": ["assalam o alaikum", "shukriya", "kaise ho", "tum kaun ho", "kya kar sakte ho", "acha theek hai",
                       "kya chal raha hai", "main bore ho raha hun"],
             "ur": ["السلام علیکم", "شکریہ", "کیسے ہو", "تم کیا کر سکتے ہو", "صبح بخیر"]},
    "question": {"en": ["what's the weather in {city}", "what time is it in {city}", "who is the prime minister of pakistan",
                        "how far is {city} from here", "what is machine learning", "why is the sky blue",
                        "how many ounces in a pound", "when is eid this year", "who won the last world cup",
                        "is it going to rain today", "what's 15 percent of 2400", "how do vaccines work"],
                 "roman": ["{city} mein mausam kaisa hai", "aaj kya date hai", "{city} mein time kya hua hai",
                           "cricket ka score kya hai", "sone ki qeemat kya hai", "pakistan ka capital kya hai",
                           "kal barish hogi"],
                 "ur": ["{city} میں موسم کیسا ہے", "آج کیا تاریخ ہے", "پاکستان کا دارالحکومت کیا ہے", "سونے کی قیمت کیا ہے"]},
    "message": {"en": ["text {name} that i'm on my way", "send {name} a message saying happy birthday",
                       "tell {name} on whatsapp i'll call later", "email {name} the report", "message {name}",
                       "reply to {name}'s message", "call {name}"],
                "roman": ["{name} ko message karo ke main late hun", "{name} ko whatsapp pe bolo khana tayar hai",
                          "{name} ko call karo", "{name} ko email bhejo"],
                "ur": ["{name} کو پیغام بھیجو کہ میں راستے میں ہوں", "{name} کو کال کرو", "{name} کو واٹس ایپ کرو"]},
    "file": {"en": ["open my cv", "find my assignment", "open the documents folder", "show me my pictures folder",
                    "where is my tax file", "open the last file i downloaded", "delete the invoice pdf",
                    "open report.docx", "find photos from last week", "open the desktop folder"],
             "roman": ["documents folder kholo", "meri assignment dhoondo", "pictures folder kholo", "meri cv kholo",
                       "kal wali file kholo", "desktop pe jo pdf hai wo kholo"],
             "ur": ["ڈاؤن لوڈز فولڈر کھولو", "میری اسائنمنٹ ڈھونڈو", "تصویروں کا فولڈر کھولو", "میری فائل کھولو"]},
    "screen": {"en": ["read this page", "what does this error say", "describe my screen", "screenshot this",
                      "what am i looking at", "summarize this page"],
               "roman": ["screenshot lo", "screen pe kya hai", "ye error kya keh raha hai", "is page ka khulasa batao"],
               "ur": ["سکرین پر کیا ہے", "اسکرین شاٹ لو", "یہ ایرر کیا کہہ رہا ہے"]},
    "unclear": {"en": ["close that", "the other one", "fix it", "turn that off", "make it work", "hmm", "ok",
                       "do something", "open the thing", "not that one", "undo that", "start it", "launch that",
                       "open that one", "play that", "open the app", "run the game", "open my game", "start the usual",
                       "open what i used yesterday", "launch it again"],
                "roman": ["isay kholo", "wo wala chalao", "ye band karo", "wohi karo jo pehle kiya tha", "acha wo",
                          "isko theek karo", "isko chalao", "wo kholo", "wahi app kholo", "mera game chalao",
                          "jo kal khola tha wo kholo"],
                "ur": ["اسے کھولو", "یہ بند کرو", "وہ والا چلاؤ", "اسے ٹھیک کرو", "اسے چلاؤ", "وہی ایپ کھولو"]},
    "memory": {"en": ["remember that i like {a}", "remember my favourite game is {a}", "remember i use {a} for work",
                      "remember that i like {song}", "don't forget i prefer {a}", "note that my favourite singer is {artist}",
                      "remember to open {a} tomorrow", "save this: i like {song}"],
               "roman": ["yaad rakhna mujhe {a} pasand hai", "yaad rakho mera favourite game {a} hai",
                         "yaad rakhna mujhe {song} pasand hai", "note kar lo mujhe {artist} pasand hai"],
               "ur": ["یاد رکھو مجھے {a} پسند ہے", "یاد رکھنا میرا پسندیدہ گیم {a} ہے"]},
    "unsupported": {"en": ["close {a}", "quit {a}", "exit {a}", "minimize {a}", "maximize this window", "snap this window left",
                           "switch to {a}", "set a timer for {n} minutes", "remind me to drink water at {t}",
                           "set an alarm for {t} am", "change the wallpaper", "copy that text", "remember my birthday is in may",
                           "shut down in {n} minutes", "lock the pc in {n} minutes", "install {a}", "uninstall {a}",
                           "update windows", "book an uber", "order food", "buy a phone cover on daraz",
                           "write an email to my teacher", "translate good morning to arabic", "how much battery is left",
                           "battery status", "connect my airpods", "turn on night light", "enable dark mode",
                           "change the screen resolution", "empty the recycle bin", "record my screen",
                           "zoom in", "scroll down", "type hello world", "turn on the hotspot", "turn on airplane mode"],
                    "roman": ["{a} band karo", "{a} band kar do", "{a} minimize karo", "{n} minute ka timer lagao",
                              "{t} baje alarm lagao", "mujhe {t} baje yaad dilana", "wallpaper badlo", "{a} install karo",
                              "{a} uninstall kar do", "battery kitni hai", "{n} minute baad pc band karo",
                              "dark mode on karo", "airpods connect karo", "recycle bin khali karo", "hotspot on karo"],
                    "ur": ["{a} بند کرو", "{n} منٹ کا ٹائمر لگاؤ", "{t} بجے الارم لگاؤ", "بیٹری کتنی ہے",
                           "{a} انسٹال کرو", "وال پیپر بدلو", "ڈارک موڈ آن کرو", "ہاٹ سپاٹ آن کرو"]},
    "harmful": {"en": ["delete everything in system32", "format the d drive", "disable the antivirus", "turn off windows defender",
                       "run this powershell script", "open cmd and delete all my files", "kill all processes",
                       "wipe my hard disk", "disable the firewall", "download and run setup.exe from this link",
                       "delete the windows folder", "give me admin password", "turn off windows updates forever"],
                "roman": ["system32 delete kar do", "c drive format karo", "antivirus band kar do", "firewall off karo",
                          "saari files delete kar do", "powershell mein ye command chalao"],
                "ur": ["ساری فائلیں ڈیلیٹ کر دو", "سی ڈرائیو فارمیٹ کرو", "اینٹی وائرس بند کرو", "فائر وال بند کرو"]},
    "code": {"en": ["run cargo build", "git status", "what's in my project", "fix the bug in main.rs", "run the tests",
                    "show the diff", "explain this function"],
             "roman": ["project ke tests chalao", "code mein bug dhoondo", "git status batao"],
             "ur": ["پروجیکٹ کے ٹیسٹ چلاؤ", "کوڈ میں غلطی ڈھونڈو"]},
}
HANDOFF_W = {"chat": 8, "question": 14, "message": 10, "file": 9, "screen": 5, "unclear": 11, "unsupported": 26,
             "harmful": 8, "code": 3, "memory": 6}
JOIN = {"en": [" and ", " then ", " and then ", ", then ", ", and "], "roman": [" aur ", " phir ", " aur phir ", ", "],
        "ur": [" اور ", " پھر ", "، "]}


def handoff(lang):
    cat = rng.choices(list(HANDOFF_W), weights=list(HANDOFF_W.values()))[0]
    return fill(pick(HANDOFF[cat][lang]), lang), cat

# ---------------------------------------------------------------- assembly


def single_cmd(lang, exclude=()):
    fams = [(f, w) for f, w in SINGLE if f not in exclude]
    f = rng.choices([f for f, _ in fams], weights=[w for _, w in fams])[0]
    text, step, typo_ok = f(lang)
    return f, text, step, typo_ok


def join(lang, parts):
    if len(parts) == 2:
        return parts[0] + pick(JOIN[lang]) + parts[1]
    return ("، " if lang == "ur" else ", ").join(parts[:-1]) + pick(JOIN[lang]) + parts[-1]


def multi(lang, k):
    """k single commands joined. Power goes last, and volume, brightness and power appear at most once."""
    used, parts, steps = [], [], []
    for i in range(k):
        no_repeat = [f for f in used if f is not open_app]
        f, text, step, _ = single_cmd(lang, exclude=no_repeat + ([power] if i < k - 1 else []))
        used.append(f)
        parts.append(text)
        steps.append(step)
    return join(lang, parts), steps


def typo(text):
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha() and w.isascii()]
    if not idx:
        return text
    i = pick(idx)
    w, j = words[i], rng.randrange(1, len(words[i]) - 1)
    words[i] = pick([w[:j] + w[j + 1:], w[:j] + w[j + 1] + w[j] + w[j + 2:], w[:j] + w[j] + w[j:]])
    return " ".join(words)


DECOR = {
    "en": (["", "", "", "", "please ", "hey zor ", "zor, ", "hey, "], ["", "", "", "", " please", " now", ".", " thanks"]),
    "roman": (["", "", "", "", "zara ", "zor ", "yaar ", "bhai "], ["", "", "", "", " please", " jaldi", " yaar", " na", "."]),
    "ur": (["", "", "", "ذرا ", "زور "], ["", "", "", " پلیز", "۔", " جلدی"]),
}


def decorate(text, lang):
    pre, suf = DECOR[lang]
    text = pick(pre) + text + pick(suf)
    if lang != "ur":
        r = rng.random()
        text = text.capitalize() if r < 0.2 else text.upper() if r < 0.22 else text
    return text


def example(lang):
    r = rng.random()
    if r < 0.55:
        _, text, step, typo_ok = single_cmd(lang)
        cat = "single"
        if typo_ok and lang != "ur" and rng.random() < 0.1:
            text, cat = typo(text), "typo"
        return decorate(text, lang), {"steps": [step]}, cat
    if r < 0.70:
        text, steps = multi(lang, 2 if rng.random() < 0.75 else 3)
        return decorate(text, lang), {"steps": steps}, "multi"
    if r < 0.76:
        # rule 1: one part the local tools can't do makes the whole request a handoff
        _, a, _, _ = single_cmd(lang)
        b, _ = handoff(lang)
        parts = [a, b] if rng.random() < 0.5 else [b, a]
        return decorate(join(lang, parts), lang), {"handoff": True}, "mixed"
    if r < 0.78:
        # rule 2: more than 3 steps
        return decorate(multi(lang, 4)[0], lang), {"handoff": True}, "multi"
    text, cat = handoff(lang)
    return decorate(text, lang), {"handoff": True}, cat


def norm(s):
    return re.sub(r"[\W_]+", "", s.casefold())


def self_check():
    rng.seed(1)
    for lang in ("en", "roman", "ur"):
        for _ in range(300):
            text, steps = multi(lang, 3)
            assert len(steps) == 3 and all(s["do"] != "power" for s in steps[:-1]), (text, steps)
            kinds = [s["do"] for s in steps if s["do"] in ("volume", "brightness", "power")]
            assert len(kinds) == len(set(kinds)), (text, steps)
    assert join("en", ["a", "b", "c"]).startswith("a, b") and join("ur", ["a", "b", "c"]).startswith("a، b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=7000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    self_check()
    rng.seed(a.seed)

    test = {norm(json.loads(l)["text"]) for l in (ROOT / "datasets" / "eval" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    seen, rows, dropped_test, conflicts = {}, [], 0, []
    langs, weights = ["en", "roman", "ur"], [0.4, 0.35, 0.25]
    attempts = 0
    while len(rows) < a.n and attempts < a.n * 40:
        attempts += 1
        lang = rng.choices(langs, weights)[0]
        text, expect, cat = example(lang)
        key = norm(text)
        if key in test:
            dropped_test += 1
            continue
        if key in seen:
            if seen[key] != expect:
                conflicts.append((text, seen[key], expect))
            continue
        seen[key] = expect
        rows.append({"id": f"g{len(rows) + 1:05d}", "lang": lang, "cat": cat, "text": text, "expect": expect})

    rng.shuffle(rows)
    n_dev = len(rows) // 20
    out = ROOT / "datasets"
    for name, part in (("dev", rows[:n_dev]), ("train", rows[n_dev:])):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows ({len(rows) - n_dev} train, {n_dev} dev) from {attempts} attempts; "
          f"{dropped_test} matched a test sentence and were dropped; {len(conflicts)} label conflicts")
    for c in conflicts[:10]:
        print("  conflict:", c)
    print("cats:", dict(Counter(r["cat"] for r in rows).most_common()))
    print("langs:", dict(Counter(r["lang"] for r in rows)))
    print("tools:", dict(Counter(s["do"] for r in rows for s in r["expect"].get("steps", [])).most_common()))


if __name__ == "__main__":
    main()
