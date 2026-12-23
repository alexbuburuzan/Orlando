"""Gloss word -> ASL 1000 group: the rules of t2g_match.py and the candidates of t2g_pick.py on YouTube-ASL tables (App. A.5).

Rules (same order and thresholds as t2g_match.py):
  1. co-occurrence (asl_tables.py, YouTube-ASL train captions): a group spotted while the word is in the caption,
     count >= 5 and (lift >= 10 and P >= 0.1, or lift >= 20 and P >= 0.05); not for number words;
  2. a member label whose base word has the word's stem (any lemma form), ranked by spotting count;
  3. the group caption.
Gemma candidates (t2g_pick.Pick.candidates): rule pick, caption groups, member top 3, co-occurrence top 3 (count >= 5,
lift >= 5), dictionary-keyword synonyms top 2 (ASL counterpart of the CSLR2 synonym list: groups with a member entry that
lists the word among its keywords), at most 8. ASL has no substitute signs, so a content word with no group and no clip is dropped.
"""
import csv
import json
import re
from collections import Counter, defaultdict

from nltk.corpus import wordnet as wn
from nltk.stem import SnowballStemmer, WordNetLemmatizer

from t2g_paths import ASL_DICTIONARY, ASL_GROUPS, ASL_TABLES

LABEL = re.compile(r"^[a-z]_\d{3}_\d{3}_\d{3}_")
STEM = SnowballStemmer("english").stem
LEM = WordNetLemmatizer()

SHORT = {"i", "a", "go", "no", "me", "we", "my", "ok", "so", "up", "in", "on", "it", "is", "do", "be", "to", "of", "at", "if",
         "or", "us", "he", "by", "as", "an", "am", "oh", "tv", "hi"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBERS = set(ONES) | set(TENS[2:]) | {"hundred", "thousand", "million"}
PRONOUNS = set("i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her "
               "hers herself it its itself they them their theirs themselves someone somebody everyone everybody".split())
FUNCTION = set("a an the of to in on at by for from with about as into onto upon than and or but nor so yet if then that "
               "this these those there here is are was were be been being am do does did has have had will would shall should "
               "can could may might must not no too very just also indeed meanwhile oh yeah yes ah um uh er erm hmm ooh ok okay "
               "hey eh huh aha".split())


def number(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    return {100: "hundred", 1000: "thousand", 1000000: "million"}.get(n, str(n))


def clean(tok: str) -> str:
    """'SNOW,' -> snow; '4' -> four; '[MUSIC]' -> ''; keeps '-' (compounds) and '/' (alternatives)."""
    if re.fullmatch(r"\[.*\]|<.*>", tok):
        return ""
    parts = []
    for p in tok.lower().replace("’", "'").split("/"):
        p = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", p)
        if p.isdigit():
            p = number(int(p))
        if p and (len(p) > 1 or p in SHORT):
            parts.append(p)
    return "/".join(parts)


def norm(w: str) -> str:
    return " ".join(STEM(x) for x in re.sub(r"[-_]", " ", w.lower()).split())


def base(label: str) -> str:
    """Dictionary label -> its entry word: 'o_002_005_000_of-course-2' -> 'of course'."""
    return re.sub(r"^g:|-\d+$|\d+$", "", LABEL.sub("", label)).replace("-", " ").replace("_", " ").lower().strip()


def keys(word: str) -> list[str]:
    """word (alternatives split on '/', hyphens as spaces) and its WordNet lemmas."""
    ks = []
    for f in [p.replace("-", " ") for p in word.split("/") if p]:
        for k in (f, *(LEM.lemmatize(f, p) for p in "vna")):
            if k not in ks:
                ks.append(k)
    return ks


def lemmas(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z][a-z']*", str(text).lower()):
        out.update({w, LEM.lemmatize(w, "v"), LEM.lemmatize(w, "n")})
    return out


class Matcher:
    def __init__(self) -> None:
        G = json.load(open(ASL_GROUPS))
        self.groups = {int(g): u for g, u in G.items()}
        self.caption = {int(g): u["caption"] for g, u in G.items()}
        self.renamed = {int(g) for g, u in G.items() if u.get("name_source") != "first"}
        lab = json.load(open(ASL_TABLES / "label_counts.json"))
        self.mem, self.cap = defaultdict(Counter), defaultdict(set)
        for g, u in G.items():
            self.cap[norm(u["caption"])].add(int(g))
            for m in u["members"]:
                self.mem[norm(base(m))][int(g)] += lab.get(m, 0) + 1
        self.sub = json.load(open(ASL_TABLES / "cooc_groups.json"))["words"]
        self.member_of = {m: int(g) for g, u in G.items() for m in u["members"]}
        self.kw = defaultdict(set)  # keyword (stem) -> dictionary entries listing it
        for r in csv.DictReader(open(ASL_DICTIONARY)):
            for k in r["keywords"].split(","):
                if k.strip():
                    self.kw[norm(k.strip())].add(r["id_gloss"])

    def __call__(self, word: str) -> tuple[int | None, str]:
        """(group or None, rule), t2g_match.Matcher.__call__ with the ASL tables."""
        word = clean(word)
        if not word:
            return None, "reference"
        ks = keys(word)
        best = {}
        for k in ([] if set(word.replace("/", " ").split()) <= NUMBERS else ks):
            for x in self.sub.get(k, []):
                if x["count"] >= 5 and ((x["lift"] >= 10 and x["p"] >= 0.1) or (x["lift"] >= 20 and x["p"] >= 0.05)):
                    best[x["group"]] = max(best.get(x["group"], 0), x["p"])
        if best:
            return max(best, key=best.get), "cooc"
        score = Counter()
        for k in ks:
            score.update(self.mem.get(norm(k), {}))
        if score:
            return score.most_common(1)[0][0], "member"
        for k in ks:
            if self.cap.get(norm(k)):
                return min(self.cap[norm(k)]), "caption"
        return None, "reference"

    def candidates(self, word: str) -> tuple[list[tuple[int, str]], int | None, str]:
        """[(group, source)] for the in-context choice, the rule pick and its rule (t2g_pick.Pick.candidates)."""
        word = clean(word)
        if not word:
            return [], None, "reference"
        rule_g, rule = self(word)
        out: list[tuple[int, str]] = []
        add = lambda gs, src: out.extend((g, src) for g in gs if g not in [x for x, _ in out])
        ks = keys(word)
        if rule_g is not None:
            add([rule_g], "rule:" + rule)
        add(sorted({g for k in ks for g in self.cap.get(norm(k), ())}), "caption")
        mem = Counter()
        for k in ks:
            mem.update(self.mem.get(norm(k), {}))
        add([g for g, _ in mem.most_common(3)], "member")
        if not set(word.replace("/", " ").split()) <= NUMBERS:
            co = {}
            for k in ks:
                for x in self.sub.get(k, []):
                    if x["count"] >= 5 and x["lift"] >= 5:
                        co[x["group"]] = max(co.get(x["group"], 0), x["p"])
            add(sorted(co, key=co.get, reverse=True)[:3], "cooc")
        sy = Counter()
        for k in ks:
            for e in sorted(self.kw.get(norm(k), ())):
                if e in self.member_of:
                    sy[self.member_of[e]] += 1
        add([g for g, _ in sy.most_common(2)], "synonym")
        return out[:8], rule_g, rule

    def kind(self, word: str, sentence: str = "") -> str:
        """For a word with no group: pronoun, function, name or content (t2g_match.Matcher.kind without 'video')."""
        parts = [p for p in clean(word).replace("-", " ").replace("/", " ").split()]
        if not parts:
            return "function"
        if all(p in PRONOUNS for p in parts):
            return "pronoun"
        if all(p in FUNCTION for p in parts):
            return "function"
        for p in parts:
            if p in FUNCTION or p in NUMBERS:
                continue
            caps = re.search(rf"(?<=[a-z,;:'\"-] ){re.escape(p.capitalize())}\b", sentence)
            if (caps and not re.search(rf"\b{re.escape(p)}\b", sentence)) or not wn.synsets(p.replace(" ", "_")):
                return "name"
        return "content"
