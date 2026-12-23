"""Gloss word -> BSL 1000 group, simple rules; the word itself is kept as the mouthing (ketchup on SAUCE, soil on WET).

1. BOBSL co-occurrence (t2g_subcooc.py): a group spotted while the word is in the subtitle, at lift >= 10 with
   P >= 0.1 or lift >= 20 with P >= 0.05; 2. a member label with the word's lemma, ranked by its SignMatch spot count;
   3. the group caption. Otherwise None: a reference-video sign. WordNet ``alternatives`` are not used (half wrong).
Tokens are cleaned first (``clean``): quotes and edge punctuation, fingerspelled fragments, digits, CSLR2 codes.
A word with no group is sorted by ``kind``: pronoun / function / name are dropped (no pointing or fingerspelling yet),
``video`` (BOBSL spots outside the 1000 or a BSLDict clip) becomes a reference sign, ``content`` uses the offline
substitute table of t2g_semantic.py (about 60% of a sample judged right; review it before relying on it).
"""
import json
import re
from collections import Counter, defaultdict

from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer

from t2g_eval import LABEL, Lexicon, forms
from t2g_paths import DICTIONARY_VIDEOS, GROUPS, LABEL_COUNTS, SEMANTIC, SUBCOOC

CODES = {"alp": "really"}  # CSLR2 annotation code for the TRUE / REALLY sign (definitely, actually, fact)
SHORT = {"i", "a", "go", "no", "me", "we", "my", "ok", "so", "up", "in", "on", "it", "is", "do", "be", "to", "of", "at", "if",
         "or", "us", "he", "by", "as", "an", "am", "oh", "tv", "uk", "hi"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBERS = set(ONES) | set(TENS[2:]) | {"hundred", "thousand", "million"}  # co-occur with ages / years: lexicon only


def number(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    return {100: "hundred", 1000: "thousand", 1000000: "million"}.get(n, str(n))


def clean(tok: str) -> str:
    """'Lion,' -> lion; don\u2019t -> don't; daughter/dd -> daughter; 20 -> twenty; alp -> really; a lone fragment -> ''."""
    parts = []
    for p in tok.lower().replace("\u2019", "'").replace("\u2018", "'").split("/"):
        p = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", p)
        if p.isdigit():
            p = number(int(p))
        p = CODES.get(p, p)
        if p and (len(p) > 2 or p in SHORT):
            parts.append(p)
    return "/".join(parts)


PRONOUNS = set("i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her "
               "hers herself it its itself they them their theirs themselves someone somebody everyone everybody".split())
FUNCTION = set("a an the of to in on at by for from with about as into onto upon than and or but nor so yet if then that "
               "this these those there here is are was were be been being am do does did has have had will would shall should "
               "can could may might must not no too very just also indeed meanwhile oh yeah yes ah um uh er erm hmm ooh ok okay "
               "hey eh huh aha".split())


class Matcher:
    def __init__(self) -> None:
        self.lex, self.lem = Lexicon(), WordNetLemmatizer()
        groups = json.loads(GROUPS.read_text())
        self.caption = {int(g): u["caption"] for g, u in groups.items()}
        counts = json.load(open(LABEL_COUNTS))
        self.mem, self.cap = defaultdict(Counter), defaultdict(set)
        for g, u in groups.items():
            self.cap[self.lex.norm(u["caption"])].add(int(g))
            for m in u["members"]:
                w = re.sub(r"^g:|-\d+$|\d+$", "", LABEL.sub("", m)).replace("-", " ")
                self.mem[self.lex.norm(w)][int(g)] += counts.get(m, 0) + 1
        self.sub = json.load(open(SUBCOOC))["words"]
        word = lambda m: re.sub(r"^g:|-\d+$|\d+$", "", LABEL.sub("", m)).replace("-", " ").lower()
        self.video = {word(l) for l in counts} | {word(f.stem) for f in DICTIONARY_VIDEOS.glob("*.mp4")}
        self.semantic = {w: v["group"] for w, v in json.load(open(SEMANTIC)).items()} if SEMANTIC.exists() else {}

    def kind(self, word: str, sentence: str = "") -> str:
        """For a word with no group: pronoun, function, name, video or content."""
        parts = clean(word).split("/")
        if all(p in PRONOUNS for p in parts):
            return "pronoun"
        if all(p in FUNCTION for p in parts):
            return "function"
        for p in parts:
            if p in FUNCTION:
                continue
            caps = re.search(rf"(?<=[a-z,;:'\"-] ){re.escape(p.capitalize())}\b", sentence)  # not sentence-initial
            if (caps and not re.search(rf"\b{re.escape(p)}\b", sentence)) or not wn.synsets(p.replace(" ", "_")):
                return "name"
        if set(self.keys("/".join(parts))) & self.video:
            return "video"
        return "content"

    def keys(self, word: str) -> list[str]:
        ks = []
        for f in sorted(forms(word, self.lex.phrases)):  # sorted: every run gives the same choice
            for k in (f, *(self.lem.lemmatize(f, p) for p in "vna")):
                if k not in ks:
                    ks.append(k)
        return ks

    def __call__(self, word: str) -> tuple[int | None, str]:
        """(group or None, rule)."""
        word = clean(word)
        if not word:
            return None, "reference"
        ks = self.keys(word)
        best = {}
        for k in ([] if set(word.replace("/", " ").split()) <= NUMBERS else ks):
            for x in self.sub.get(k, []):
                if x["count"] >= 5 and ((x["lift"] >= 10 and x["p"] >= 0.1) or (x["lift"] >= 20 and x["p"] >= 0.05)):
                    best[x["group"]] = max(best.get(x["group"], 0), x["p"])
        if best:
            return max(best, key=best.get), "cooc"
        score = Counter()
        for k in ks:
            score.update(self.mem.get(self.lex.norm(k), {}))
        if score:
            return score.most_common(1)[0][0], "member"
        for k in ks:
            if self.cap.get(self.lex.norm(k)):
                return min(self.cap[self.lex.norm(k)]), "caption"
        return None, "reference"
