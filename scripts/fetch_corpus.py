#!/usr/bin/env python3
"""
Build a fine-tuning corpus for the tiny BitNet model from the web.

Searches and downloads plain text from openly licensed sources:

  * Simple English Wikipedia (CC BY-SA): science, maths, nature, computing,
    survival and wilderness topics, searched in the plain-text dump
    (huggingface.co/datasets/wikimedia/wikipedia, 20231101.simple)
  * Wikibooks (CC BY-SA): "Outdoor Survival", "Backpack Camping and Woodland
    Survival", Python programming chapters
  * Rosetta Code (GFDL): short task descriptions with a Python solution
  * Project Gutenberg (public domain): fables, fairy tales and survival /
    adventure novels, cut into short passages

Every document is normalised to ASCII (the kernel console is ASCII) and
written to <out>/corpus.txt separated by <|endoftext|>, like TinyStories.
Raw API responses are cached in <out>/cache so re-runs are offline.

  python3 scripts/fetch_corpus.py [--out models/dl/ft] [--per-topic 700]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

UA = "UniBit-corpus-builder/1.0 (offline LM training; polite, cached)"
EOT = "<|endoftext|>"

SIMPLEWIKI_DUMP = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
                   "20231101.simple/train-00000-of-00001.parquet")
WIKIBOOKS = "https://en.wikibooks.org/w/api.php"
ROSETTA = "https://rosettacode.org/w/api.php"
ENWIKI = "https://en.wikipedia.org/w/api.php"
WIKIVOYAGE = "https://en.wikivoyage.org/w/api.php"

# hand-picked survival-skill pages (fetched in batches of 50 per request)
SURVIVAL_PAGES = {
    ENWIKI: [
        "Survival skills", "Wilderness survival", "Bushcraft", "Survival kit",
        "Rule of threes (survival)", "Fire making", "Bow drill", "Fire plough",
        "Fire piston", "Hand drill", "Fire striker", "Ferrocerium", "Tinder", "Campfire",
        "Water purification", "Portable water purification", "Solar still",
        "Solar water disinfection", "Boiling", "Debris hut", "Lean-to", "Bivouac shelter",
        "Snow cave", "Quinzhee", "Igloo", "Foraging", "Edible mushroom", "Edible plants",
        "Survival food", "Pemmican", "Hardtack", "Jerky (food)", "Food drying",
        "Trapping", "Snare", "Deadfall trap", "Fishing", "Spear fishing", "Hunting",
        "Hypothermia", "Frostbite", "Heat stroke", "Heat exhaustion", "Dehydration",
        "Snakebite", "First aid", "Wilderness first aid", "Splint (medicine)",
        "Tourniquet", "Bleeding", "Burn", "Sprain", "Orienteering", "Compass",
        "Map", "Dead reckoning", "Celestial navigation", "Polaris", "Knot",
        "Bowline", "Square knot", "Clove hitch", "Signal mirror", "Distress signal",
        "Search and rescue", "Hiking", "Backpacking (hiking)", "Leave No Trace",
        "Wild camping", "Shelter (building)", "Tarp tent", "Lost person behavior",
        "Altitude sickness", "Avalanche", "Flash flood", "Lightning safety",
        "Bear safety", "Poison ivy", "Giardiasis", "Mosquito", "Tick",
    ],
    WIKIVOYAGE: [
        "Wilderness backpacking", "Wild camping", "Hiking", "Camping", "Cold weather",
        "Hot weather", "Desert", "Tropical diseases", "Animal and plant risks",
        "Dangerous animals", "Stay healthy", "First aid", "Orientation",
        "Water", "Food safety", "Mushroom picking", "Berry picking",
        "Hiking in the Nordic countries", "Altitude sickness", "Mosquitoes",
        "Snakes", "Bears", "Knives", "Hypothermia", "Winter driving",
    ],
}
GUTENBERG = "https://gutenberg.pglaf.org"

QUERIES = {
    "survival": [
        "wilderness survival", "survival skills", "how to make fire", "fire making",
        "water purification", "drinking water", "boiling water", "shelter",
        "hypothermia", "heat stroke", "dehydration", "first aid", "wound bandage",
        "edible plants", "poisonous plants", "mushroom poisoning", "foraging",
        "hunting", "fishing", "trapping animals", "knot", "rope", "camping",
        "tent", "hiking", "compass navigation", "map reading", "north star",
        "sun direction", "flint", "knife", "snake bite", "bear", "wolf",
        "insect bite", "rain", "snow", "storm", "lightning", "flood",
        "desert", "forest", "jungle", "mountain", "river", "cave",
        "food preservation", "smoking food", "drying food", "salt",
    ],
    "science": [
        "photosynthesis", "cell biology", "DNA", "evolution", "animal",
        "plant", "bacteria", "virus", "human body", "heart", "brain",
        "blood", "bone", "muscle", "atom", "molecule", "chemical element",
        "chemical reaction", "acid", "water", "oxygen", "carbon",
        "energy", "force", "gravity", "electricity", "magnetism", "light",
        "sound", "heat", "temperature", "pressure", "speed", "motion",
        "Newton's laws of motion", "sun", "moon", "earth", "planet",
        "solar system", "star", "galaxy", "weather", "climate",
        "volcano", "earthquake", "rock", "soil", "ocean", "ecosystem",
        "food chain", "experiment", "scientific method", "microscope",
    ],
    "math": [
        "number", "addition", "subtraction", "multiplication", "division",
        "fraction", "decimal", "percentage", "prime number", "even number",
        "algebra", "equation", "variable mathematics", "function mathematics",
        "geometry", "triangle", "circle", "square", "rectangle", "angle",
        "area", "volume", "perimeter", "Pythagorean theorem", "pi",
        "probability", "statistics", "average", "graph", "exponent",
        "square root", "logarithm", "calculus", "derivative", "integral",
        "set mathematics", "logic", "proof mathematics", "infinity", "zero",
        "binary number", "counting",
    ],
    "computing": [
        "computer", "computer programming", "algorithm", "programming language",
        "Python programming language", "variable computer science", "loop",
        "function computer science", "data structure", "array", "list",
        "sorting algorithm", "recursion", "bit", "byte", "binary search",
        "operating system", "compiler", "source code", "debugging",
        "internet", "computer network", "website", "software", "hardware",
        "central processing unit", "computer memory", "boolean logic",
    ],
}

WIKIBOOKS_PREFIXES = [
    "Outdoor Survival/",
    "Backpack Camping and Woodland Survival/",
    "Scouting/BSA/Wilderness Survival Merit Badge",
    "Python Programming/",
    "Non-Programmer's Tutorial for Python 3/",
    "Wilderness First Aid/",
    "First Aid/",
]

GUTENBERG_BOOKS = {
    21: "Aesop's Fables",
    2591: "Grimms' Fairy Tales",
    1597: "Andersen's Fairy Tales",
    11: "Alice's Adventures in Wonderland",
    55: "The Wonderful Wizard of Oz",
    16: "Peter Pan",
    236: "The Jungle Book",
    521: "Robinson Crusoe",
    3836: "The Swiss Family Robinson",
    215: "The Call of the Wild",
    910: "White Fang",
    120: "Treasure Island",
}

# an article only counts for a topic if its opening uses one of these words
ANCHORS = {
    "survival": ["survival", "survive", "wilderness", "camping", "first aid", "edible",
                 "hypothermia", "shelter", "foraging", "hunting", "outdoor", "campfire",
                 "frostbite", "dehydration", "purification", "trapping"],
    "science": ["science", "scientist", "biology", "chemistry", "physics", "organism",
                "atom", "cell", "energy", "chemical", "species", "astronomy", "geology"],
    "math": ["mathematics", "mathematical", "mathematician", "number", "equation",
             "theorem", "geometry", "algebra", "calculus", "arithmetic"],
    "computing": ["computer", "computing", "software", "programming", "algorithm",
                  "program", "data", "code"],
}
# too generic to count as evidence on their own (title match still works)
WEAK = {"rain", "snow", "storm", "flood", "desert", "forest", "jungle", "mountain",
        "river", "cave", "salt", "bear", "wolf", "lightning", "water", "sun", "moon",
        "earth", "star", "light", "sound", "heat", "speed", "motion", "number", "zero",
        "graph", "list", "array", "loop", "bit", "byte", "website", "internet",
        "counting", "logic", "area", "volume", "square", "circle", "angle", "pi"}

DROP_SECTIONS = re.compile(
    r"^(=*)\s*(References|Related pages|Other websites|Notes|Sources|"
    r"Further reading|External links|See also|Bibliography|Gallery)\s*=*\s*$",
    re.I | re.M)


# ---------------------------------------------------------------- net + cache
class Fetcher:
    def __init__(self, cache_dir, delay=0.6):
        self.cache = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.delay = delay
        self.n_net = 0

    def get(self, url, binary=False):
        key = hashlib.sha1(url.encode()).hexdigest()
        path = os.path.join(self.cache, key)
        if os.path.exists(path):
            data = open(path, "rb").read()
        else:
            data = None
            for attempt in range(6):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = r.read()
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 5:
                        print(f"  ! {url[:100]}: {e}", file=sys.stderr)
                        return None
                    wait = 5 * 2 ** attempt
                    ra = getattr(e, "headers", None) and e.headers.get("Retry-After")
                    if ra and ra.isdigit():
                        wait = max(wait, int(ra))
                    time.sleep(wait)
            open(path, "wb").write(data)
            self.n_net += 1
            time.sleep(self.delay)  # be polite
        return data if binary else data.decode("utf-8", "replace")

    def api(self, base, **params):
        params.update(format="json", formatversion="2")
        txt = self.get(base + "?" + urllib.parse.urlencode(params))
        try:
            return json.loads(txt) if txt else {}
        except json.JSONDecodeError:
            return {}


# ------------------------------------------------------------------- cleaning
def to_ascii(s):
    s = (s.replace("‘", "'").replace("’", "'").replace("“", '"')
          .replace("”", '"').replace("–", "-").replace("—", " - ")
          .replace("…", "...").replace("×", "x").replace("−", "-")
          .replace("°", " degrees").replace("π", "pi"))
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", "ignore").decode()
    s = s.replace("\r", "")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def clean_wiki(text):
    m = DROP_SECTIONS.search(text)
    if m:
        text = text[:m.start()]
    # "== Heading ==" -> "Heading"
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.M)
    # drop leftover empty headings (a heading followed directly by another)
    text = re.sub(r"\{\\displaystyle[^}]*\}", "", text)
    return to_ascii(text)


def wikitext_to_plain(w):
    w = re.sub(r"<!--.*?-->", "", w, flags=re.S)
    w = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", w, flags=re.S)
    w = re.sub(r"\{\|.*?\|\}", "", w, flags=re.S)
    for _ in range(5):
        w = re.sub(r"\{\{[^{}]*\}\}", "", w)
    w = re.sub(r"\[\[(?:File|Image):[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", "", w)
    w = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", w, flags=re.M)
    m = DROP_SECTIONS.search(w)
    if m:
        w = w[:m.start()]
    w = re.sub(r"^\s*([|!{}]|(Image|File):).*$", "", w, flags=re.M)  # table rows, galleries
    w = re.sub(r"\[\[Category:[^\]]*\]\]", "", w)
    w = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", w)
    w = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", w)
    w = re.sub(r"<math>(.*?)</math>", r"\1", w, flags=re.S)
    w = re.sub(r"<[^>]+>", "", w)
    w = w.replace("&nbsp;", " ").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    w = re.sub(r"'{2,}", "", w)
    w = re.sub(r"^[;:*#]+\s*", "", w, flags=re.M)
    w = re.sub(r" {2,}", " ", w)
    return to_ascii(w)


def split_passages(text, target=1800, unwrap=False):
    """Cut long text into passages of whole paragraphs, ~target chars each.
    unwrap joins hard-wrapped lines (Gutenberg); wiki/code text keeps them."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], ""
    for p in paras:
        if unwrap:
            p = re.sub(r"\s*\n\s*", " ", p)
        if cur and len(cur) + len(p) > target:
            out.append(cur)
            cur = ""
        cur = (cur + "\n" + p) if cur else p
    if cur:
        out.append(cur)
    return out


# -------------------------------------------------------------------- sources
def _kw(q):
    return re.sub(r" (mathematics|computer science|programming language)$", "", q.lower())


def simplewiki(f, out_dir, per_topic, log):
    """Topic search over the Simple English Wikipedia dump (HF wikimedia/wikipedia).

    The MediaWiki API rate-limits bulk reads; Wikimedia asks bulk users to use
    dumps, so this downloads the plain-text dump once and searches it locally.
    An article is picked for a topic when its title is one of the topic's search
    terms, or when its opening mentions several of them.
    """
    import pyarrow.parquet as pq
    path = os.path.join(out_dir, "simplewiki.parquet")
    if not os.path.exists(path):
        data = f.get(SIMPLEWIKI_DUMP, binary=True)
        if not data:
            log("simplewiki: dump download failed")
            return []
        open(path, "wb").write(data)
    t = pq.read_table(path, columns=["title", "text"])
    titles, texts = t.column("title").to_pylist(), t.column("text").to_pylist()
    log(f"simplewiki: searching {len(titles)} articles")
    docs, taken = [], set()
    for topic, qs in QUERIES.items():
        kws = sorted({_kw(q) for q in qs})
        exact = set(kws)
        strong = [k for k in kws if k not in WEAK]
        pat = re.compile(r"\b(" + "|".join(map(re.escape, sorted(strong, key=len, reverse=True)))
                         + r")s?\b")
        need = 2 if topic == "survival" else 3
        anchor = re.compile(r"\b(" + "|".join(map(re.escape, ANCHORS[topic])) + r")")
        scored = []
        for i, (ti, tx) in enumerate(zip(titles, texts)):
            if i in taken or len(tx) < 600 or ti.startswith("List of"):
                continue
            lt = ti.lower()
            intro = tx[:1500].lower()
            hits = len(set(pat.findall(intro)))
            if lt in exact:
                scored.append((100 + hits, i))
            elif hits >= need and anchor.search(intro):
                scored.append((hits, i))
        scored.sort(reverse=True)
        n0 = len(docs)
        for _, i in scored[:per_topic]:
            taken.add(i)
            body = clean_wiki(texts[i])
            if len(body) < 400:
                continue
            for part in split_passages(body, 2500):
                docs.append(f"{titles[i]}\n\n{part}")
        log(f"simplewiki/{topic}: {min(len(scored), per_topic)} articles "
            f"({len(scored)} matched), {len(docs) - n0} passages")
    return docs


def batched_wikitext(f, base, gen_params, log, cap=2000):
    """Yield (title, wikitext) using a generator + revisions, 50 pages per request."""
    cont, n = {}, 0
    while n < cap:
        r = f.api(base, action="query", prop="revisions", rvprop="content",
                  rvslots="main", **gen_params, **cont)
        for p in r.get("query", {}).get("pages", []):
            revs = p.get("revisions")
            if revs:
                n += 1
                yield p["title"], revs[0]["slots"]["main"]["content"]
        if "continue" not in r:
            break
        cont = {k: v for k, v in r["continue"].items()}


def survival_pages(f, log):
    docs = []
    for base, titles in SURVIVAL_PAGES.items():
        n0, npg = len(docs), 0
        for i in range(0, len(titles), 50):
            for t, w in batched_wikitext(f, base, dict(titles="|".join(titles[i:i + 50]),
                                                       redirects=1), log):
                npg += 1
                body = wikitext_to_plain(w)
                if len(body) < 300:
                    continue
                for part in split_passages(body, 2500):
                    docs.append(f"{t}\n\n{part}")
        log(f"survival/{base.split('/')[2]}: {npg} pages, {len(docs) - n0} passages")
    return docs


def wikibooks(f, log):
    docs = []
    for pre in WIKIBOOKS_PREFIXES:
        n0, npg = len(docs), 0
        for t, w in batched_wikitext(f, WIKIBOOKS, dict(
                generator="allpages", gapprefix=pre, gaplimit=50, gapnamespace=0,
                gapfilterredir="nonredirects"), log, cap=400):
            npg += 1
            body = wikitext_to_plain(w)
            if len(body) < 300:
                continue
            name = t.split("/")[-1]
            for part in split_passages(body, 2500):
                docs.append(f"{name}\n\n{part}")
        log(f"wikibooks/{pre}: {npg} pages, {len(docs) - n0} passages")
    return docs


def rosetta(f, log, max_tasks=1500):
    docs, n = [], 0
    for t, w in batched_wikitext(f, ROSETTA, dict(
            generator="categorymembers", gcmtitle="Category:Programming Tasks",
            gcmlimit=50, gcmtype="page"), log, cap=max_tasks):
        n += 1
        h = re.search(r"==\s*\{\{header\|Python\}\}\s*==", w)
        if not h:
            continue
        first = re.search(r"==\s*\{\{header\|", w)
        desc = wikitext_to_plain(w[:first.start()] if first else "")
        nxt = re.search(r"\n==\s*\{\{header\|", w[h.end():])
        sect = w[h.end(): h.end() + nxt.start()] if nxt else w[h.end():]
        blocks = re.findall(r"<(?:syntaxhighlight|lang)[^>]*python[^>]*>(.*?)</(?:syntaxhighlight|lang)>",
                            sect, flags=re.S | re.I)
        blocks = [b.strip("\n") for b in blocks]
        blocks = [b for b in blocks if 20 < len(b) < 2500 and not re.search(r"^\s*print [^(=]", b, re.M)]
        if not blocks or len(desc) < 40 or len(desc) > 3000:
            continue
        code = to_ascii(blocks[0].replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
        docs.append(f"Task: {t}\n\n{desc}\n\nPython solution:\n\n{code}")
    log(f"rosetta: {n} tasks scanned, {len(docs)} with a Python 3 solution")
    return docs


def gutenberg(f, log):
    docs = []
    for bid, name in GUTENBERG_BOOKS.items():
        d = "/".join(str(bid)[:-1]) or "0"
        raw = None
        for fn in (f"{bid}-0.txt", f"{bid}.txt"):
            raw = f.get(f"{GUTENBERG}/{d}/{bid}/{fn}")
            if raw and "*** START" in raw:
                break
            raw = None
        if not raw:
            log(f"gutenberg/{bid} {name}: not found")
            continue
        title = re.search(r"^Title:\s*(.*)$", raw, re.M)
        body = raw[raw.find("\n", raw.find("*** START")) + 1:]
        end = body.find("*** END")
        body = to_ascii(body[:end] if end > 0 else body)
        # drop the table of contents / front matter: start at the 3rd paragraph block
        parts = split_passages(body, 1800, unwrap=True)
        parts = [p for p in parts if len(p) > 400 and not p.isupper()]
        docs += parts
        log(f"gutenberg/{bid} {title.group(1).strip() if title else name}: {len(parts)} passages")
    return docs


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "models", "dl", "ft"))
    ap.add_argument("--per-topic", type=int, default=700,
                    help="Simple Wikipedia articles per topic group")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    f = Fetcher(os.path.join(args.out, "cache"))

    def log(msg):
        print(f"[fetch] {msg}", flush=True)

    sources = {
        "simplewiki": lambda: simplewiki(f, args.out, args.per_topic, log),
        "survival": lambda: survival_pages(f, log),
        "wikibooks": lambda: wikibooks(f, log),
        "rosetta": lambda: rosetta(f, log),
        "gutenberg": lambda: gutenberg(f, log),
    }
    stats = {}
    with open(os.path.join(args.out, "corpus.txt"), "w") as out:
        for name, fn in sources.items():
            docs = fn()
            # de-duplicate exact passages
            docs = list(dict.fromkeys(d.strip() for d in docs if d.strip()))
            with open(os.path.join(args.out, f"{name}.txt"), "w") as one:
                for d in docs:
                    one.write(d + "\n" + EOT + "\n")
                    out.write(d + "\n" + EOT + "\n")
            stats[name] = (len(docs), sum(len(d) for d in docs))
    for k, (n, b) in stats.items():
        log(f"{k:11s} {n:6d} docs {b / 1e6:7.2f} MB")
    log(f"total {sum(b for _, b in stats.values()) / 1e6:.2f} MB; "
        f"{f.n_net} network requests; corpus -> {os.path.join(args.out, 'corpus.txt')}")


if __name__ == "__main__":
    main()
