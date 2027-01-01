"""Practice examples for the word judge: a line with signs, reading and English in which we know exactly which words are wrong.
One word is swapped for another word that is really written with the same or similar signs, so the sentence still reads smoothly."""
import collections, csv, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path[:0] = [HERE + "/app"]
from evidence import Evidence

M, SPELL = json.load(open(HERE + "/app/meanings.json")), json.load(open(HERE + "/app/spellings.json"))
EVIDENCE = Evidence(SPELL)
table = lambda n: list(csv.DictReader(open(f"{os.path.dirname(HERE)}/final2/{n}.csv", encoding="utf-8-sig", newline="")))
plain = lambda t: re.sub("[ =-]", "", t)
SMALL = set("the a an of to in on at by for and or is be it he she his her him who which that as with from not no one thing you your my me i we our they them their this these those upon up out into are was were will shall may more very so then there".split())


def senses(word):
    """[(English meaning as one or two words, part of speech)], the usual meaning first"""
    out = []
    for number, _ in M["word"].get(word, [])[:2]:
        form, english, german, kind = M["book"][number]
        for piece in re.sub(r"\s*[\(\[][^\)\]]*[\)\]]?", "", english).split(";"):
            piece = re.sub(r"^(to be|to|the|an|a) ", "", piece.strip())
            if piece and re.fullmatch(r"[A-Za-z'\-]{3,}( [A-Za-z'\-]{3,})?", piece) and piece.lower() not in SMALL:
                out.append((piece, kind.split("/")[-1] if kind.startswith("entity") else kind.split("/")[0]))
    return out


def find(meaning, english):
    """where this meaning stands in the sentence (also with an ending), or None"""
    stem = meaning[:-1] if meaning.endswith("e") else meaning
    return re.search(rf"(?<![\w'-]){re.escape(stem)}(e|es|s|ed|ing|d)?(?![\w-])", english, re.I)


BY_SIGN = collections.defaultdict(set)
for w, c in SPELL.items():
    if senses(w):
        for g, n in c.items():
            for s in set(g.split("-")):
                BY_SIGN[s].add((w, g))


def lookalikes(word, signs):
    """other words of the database written with the same signs, or nearly the same"""
    me, out = set(signs), collections.Counter()
    for s in me:
        for w, g in BY_SIGN[s] if len(BY_SIGN[s]) < 1500 else ():
            if w != word:
                u = set(g.split("-"))
                like = len(me & u) / len(me | u)
                if like >= 0.5:
                    out[w] = max(out[w], like)
    for w, n in EVIDENCE.read_as.get("-".join(signs), {}).items():
        if w != word and senses(w):
            out[w] = 1.0
    return out


def ending(new, old_match, meaning):
    tail = (old_match.group(1) or "").lower()
    if tail in ("s", "es") and not new.endswith("s"):
        new += "s"
    elif tail in ("ed", "d") and not meaning.endswith("e"):
        new = new + ("d" if new.endswith("e") else "ed")
    elif tail == "ing":
        new = (new[:-1] if new.endswith("e") else new) + "ing"
    return new[0].upper() + new[1:] if old_match.group(0)[0].isupper() else new


def swaps(signs, words, english):
    """every place where one word can be swapped: (index, the wrong word, start and end in the English, the wrong English)"""
    out = []
    for i, (w, (a, b)) in enumerate(zip(words, EVIDENCE.match(words, signs))):
        for meaning, kind in senses(w):
            at = find(meaning, english)
            if not at:
                continue
            for other, like in lookalikes(w, signs[a:b]).items():
                for m2, k2 in senses(other)[:1]:
                    if k2 == kind and m2.lower() != meaning.lower() and not find(m2, english) and not {x[0].lower() for x in senses(w)} & {x[0].lower() for x in senses(other)}:
                        out.append((i, other, at.span(), ending(m2, at, meaning), like))
            break
    return out


def triples(which="train"):
    english = {}
    for r in table("model2_" + which):
        k = plain(r["translit"])
        if k not in english or r["translated_by"] == "human":
            english[k] = r
    held = {plain(r["translit"]) for n in ("model1_dev", "model2_dev") for r in table(n)} if which == "train" else set()
    for r in table("model1_" + which):
        k = plain(r["translit"])
        if k in english and k not in held and "UNK" not in r["signs"]:
            yield dict(id=r["id"], signs=re.split(r"-| \| ", r["signs"]), words=r["translit"].split(), english=english[k]["english"], by=english[k]["translated_by"])
