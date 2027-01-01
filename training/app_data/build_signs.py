"""What the page says about a sign when the mouse is over it: what it shows, what it does, words it is used in, when it was
used, and one real sentence. Descriptions and jobs: Unikemet, Unicode Character Database (free, Unicode License).
Everything else is counted in our training lines (TLA and AES)."""
import collections, csv, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
load = lambda name: json.load(open(f"{HERE}/{name}.json", encoding="utf-8"))
TIMES = ["Old Egyptian period", "Middle Egyptian period", "New Kingdom", "Late period"]
# short English meanings for very common words whose dictionary entry is only grammar ("[preposition]") or only in German
GLOSS = dict(l.split(" = ") for l in """m = in, from, with
n = to, for
r = to, towards
ḥr = on, because of
ḥnꜥ = together with
mj = like, as
ḏr = since
ḫnt = in front of
ḥꜣ = behind, around
m-ḫt = after, behind
ḥr-sꜣ = after, behind
jm = there, in it
jr = as for, if
jw = starts a statement
pw = this is, it is
ꜥḥꜥn = then (starts a sentence)
mtw = and then
nn = not, there is no
bn = not
hꜣ = O! if only!
hꜣy = hey!
pꜣ = the, this
pꜣy = his, my, your (belonging to)
nt = of
=ṯ = you (to a woman)
st = place, seat
tꜣ = land, earth
rdj = to give
dj = to give
djt = to give
jrj = to do, to make
jrjn = did, made
jjrj = to do, to make
wbn = to rise, to shine
ḥꜥw = body
ḏs = self
ḫsf = to repel, to oppose
ꜥwt = limb, part
tp = head, top
dp = head, top
dwꜣ = to praise, to worship
dwꜣt = underworld
ḫpr = to become, to happen
sp = time, occasion
spw = times, occasions
qmꜣ = to throw, to create
mḥ = to be full, to fill
šdj = to take out, to save, to recite
sḫm = to be powerful
ẖrd = child
ẖrdw = children
ḥmt-nsw-wrt = great royal wife""".split("\n"))


def job(function, sound):
    """the three jobs a hieroglyph can have, in plain words"""
    kind, inside = function.split(" ")[0].split("/")[0].lower(), re.sub(r"^\S+\s*", "", function).strip(" ()")
    if kind.startswith("phon"):
        return ["Sound sign", f"It spells the sound {sound} inside words." if sound else "It spells a sound inside words."]
    if kind.startswith("logo"):
        return ["Word sign", "It can stand for a whole word" + (f": {inside}" if inside else "") + (f" ({sound})." if sound else ".")]
    if kind.startswith("class"):
        return ["Silent sign", "It is not read aloud. It tells the reader what kind of word this is" + (f": {inside}." if inside else ".")]
    return ["", f"Its sound is {sound}."] if sound else ["", ""]


def main():
    csv.field_size_limit(10 ** 9)
    facts = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(ROOT + "/.cache/dictionary/Unikemet.txt", encoding="utf-8"):
        if line.startswith("U+"):
            code, key, value = line.rstrip("\n").split("\t", 2)
            facts[chr(int(code[2:], 16))][key].append(value.strip())
    keyboard, meanings, known = load("keyboard"), load("meanings"), load("texts")["known"]

    def meaning(word):
        """the meaning scholars chose most often, in a few words"""
        if word in GLOSS:
            return GLOSS[word]
        first = meanings["word"].get(word, [])[:1]
        if not first:
            return ""
        form, text, german, kind = meanings["book"][first[0][0]]
        if "kings_name" in kind:
            return "a king's name"
        if re.search(r"preposition|particle|auxiliary|interjection|cardinal|pron|article|adj", text) and text.startswith("["):
            return ""
        text = re.sub(r"\s*\([^)]*\)", "", text.split(";")[0])
        return (re.sub(r"\s*\[[^\]]*\]?", "", text) if not text.startswith("[") else text).strip(" []")

    count, alone, last, use, when, size = (collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter(),
                                           collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter), collections.Counter())
    with open(ROOT + "/final2/model1_train.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] == "Ramses":
                continue
            for g, w in zip(r["signs"].split(" | "), r["translit"].split()):
                signs = g.split("-")
                if "UNK" in signs:
                    continue
                size[r["stage"]] += len(signs)
                for i, s in enumerate(signs):
                    count[s] += 1
                    when[s][r["stage"]] += 1
                    last[s] += i == len(signs) - 1 and len(signs) > 1
                if len(signs) == 1:
                    alone[signs[0]][w] += 1
                for s in set(signs):
                    use[s][w, g] += 1
    # one short real sentence for every sign, translated by a scholar
    sentence = {}
    for line, (text, english, who, _) in known.items():
        words = text.split()
        if who != "human" or not 2 <= len(words) <= 8 or not 8 <= len(english) <= 90 or re.search(r"\.\.\.|\[|\(\?\)|…", english):
            continue
        signs = line.split()
        for s in set(signs):
            points = (abs(len(words) - 4) + len(signs) / 6, line)
            if s not in sentence or points < sentence[s][0]:
                sentence[s] = (points, signs, english)
    about = {}
    for s in {s for g in keyboard["groups"] for s in g["signs"]} | set(keyboard["picture"]):
        f = facts.get(keyboard["picture"].get(s, ""), {})
        sound = " or ".join(dict.fromkeys(f.get("kEH_FVal", [])[:2])).replace("ꞽ", "j")
        kind, text = job(f["kEH_Func"][0], sound) if f.get("kEH_Func") else job("", sound)
        n, notes, words, seen = count[s], [], [], set()
        w, k = alone[s].most_common(1)[0] if alone[s] else ("", 0)
        if n >= 10 and k / n >= 0.1 and meaning(w):
            notes.append(f"Written alone, it is usually the word {w} ({meaning(w)}).")
        if n >= 10 and last[s] / n >= 0.6:
            notes.append(f"It mostly stands at the end of a word ({round(100 * last[s] / n)}% of the time).")
        for (word, g), _ in use[s].most_common(60):                     # words with a meaning come first
            if word not in seen and not word.isdigit() and "-" in g and meaning(word):
                seen.add(word)
                words.append([word, meaning(word), g.split("-")])
        rate = [1000 * when[s][t] / size[t] for t in TIMES]
        about[s] = dict(looks=f["kEH_Desc"][0].strip().rstrip(".") if f.get("kEH_Desc") else "", kind=kind, text=text, notes=notes, n=n,
                        words=words[:3], when=[round(x / max(rate), 2) for x in rate] if n >= 20 else None,
                        example=[sentence[s][1], sentence[s][2]] if s in sentence else None)
    keyboard["about"], keyboard["gloss"] = about, GLOSS
    json.dump(keyboard, open(HERE + "/keyboard.json", "w", encoding="utf-8"), ensure_ascii=False)
    return about


if __name__ == "__main__":
    main()
