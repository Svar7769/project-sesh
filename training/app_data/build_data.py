"""Collects everything the dashboard needs into this folder. Only training lines are used, never test lines."""
import collections, csv, difflib, json, os, re, shutil, sys, unicodedata

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.dirname(HERE)]
import ramses_transliterator as R

GROUPS = [("A", "Men"), ("B", "Women"), ("C", "Gods"), ("D", "Body parts"), ("E", "Mammals"), ("F", "Parts of mammals"),
          ("G", "Birds"), ("H", "Parts of birds"), ("I", "Reptiles"), ("K", "Fish"), ("L", "Insects"), ("M", "Plants"),
          ("N", "Sky, earth, water"), ("O", "Buildings"), ("P", "Ships"), ("Q", "Furniture"), ("R", "Temple objects"),
          ("S", "Crowns, clothes"), ("T", "War, hunting"), ("U", "Farming, crafts"), ("V", "Rope, baskets"),
          ("W", "Vessels"), ("X", "Bread"), ("Y", "Writing, games"), ("Z", "Strokes"), ("Aa", "Unknown objects")]
SOUNDS = [("ꜣ", "G1"), ("j", "M17"), ("y", "Z4"), ("ꜥ", "D36"), ("w", "G43"), ("b", "D58"), ("p", "Q3"), ("f", "I9"),
          ("m", "G17"), ("n", "N35"), ("r", "D21"), ("h", "O4"), ("ḥ", "V28"), ("ḫ", "Aa1"), ("ẖ", "F32"), ("s", "S29"),
          ("s", "O34"), ("š", "N37"), ("q", "N29"), ("k", "V31"), ("g", "W11"), ("t", "X1"), ("ṯ", "V13"), ("d", "D46"), ("ḏ", "I10")]


def table(name):
    csv.field_size_limit(10 ** 9)
    with open(f"{ROOT}/final2/{name}.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pictures():
    out = {}
    for point in range(0x13000, 0x143FB):
        name = unicodedata.name(chr(point), "")
        code = name.split()[-1] if name.startswith("EGYPTIAN HIEROGLYPH ") else ""
        letters = code.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        if not letters or "-" in code:
            continue
        head, tail = letters.rstrip("0123456789"), code[len(letters):]
        number = letters[len(head):]
        if number:
            out[("Aa" if head == "AA" else head) + str(int(number)) + tail] = chr(point)
    return out


def whole(part, sentence):
    a, b = (re.sub(r"[-= ]", "", t) for t in (part, sentence))
    return min(len(a), len(b)) / max(len(a), len(b), 1) >= 0.9 and difflib.SequenceMatcher(None, a, b, False).ratio() >= 0.85


def main():
    train, texts = table("model1_train"), table("model2_train")
    key = lambda r: r["id"].split(":")[1]
    full = {key(r): r for r in texts if r["source"].startswith("TLA")}
    count, spelled = collections.Counter(), collections.defaultdict(collections.Counter)
    known = {}
    for r in train:
        words = [w.split("-") for w in r["signs"].split(" | ")]
        count.update(s for w in words for s in w)
        if r["source"] == "Ramses":
            continue
        for w, t in zip(words, r["translit"].split()):
            if "UNK" not in w:
                spelled[t]["-".join(w)] += 1
        # English only if these signs cover the whole translated sentence, not a piece of it
        signs, f = " ".join(s for w in words for s in w), full.get(key(r).split("#")[0])
        e = (f["english"], f["translated_by"]) if f and whole(r["translit"], f["translit"]) else ("", "")
        if len(words) >= 2 and "UNK" not in signs and (signs not in known or (e[0] and not known[signs][1])):
            known[signs] = [r["translit"], e[0], e[1], r["period"] or r["stage"]]
    vocabulary = R.Vocabulary.from_lines([([s for w in r["signs"].split(" | ") for s in w.split("-") if s != "UNK"], r["translit"], None) for r in train])
    picture, usable = pictures(), set(vocabulary.signs)
    groups = []
    for code, name in GROUPS:
        signs = [s for s in usable if s[:len(code)] == code and s[len(code):len(code) + 1].isdigit()]
        groups.append(dict(code=code, name=name, signs=sorted(signs, key=lambda s: -count[s])))
    json.dump(dict(groups=groups, picture={s: picture[s] for s in usable if s in picture},
                   common=[s for s, _ in count.most_common(60) if s in usable and s in picture][:40],
                   sounds=[s for s in SOUNDS if s[1] in usable], tests=json.load(open(HERE + "/test_cases.json", encoding="utf-8"))),
              open(HERE + "/keyboard.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(dict(known=known, near=[[r["translit"], r["english"]] for r in texts],
                   words={t: [s for s, _ in c.most_common(6)] for t, c in spelled.items()},
                   often={t: sum(c.values()) for t, c in spelled.items()}),
              open(HERE + "/texts.json", "w", encoding="utf-8"), ensure_ascii=False)
    torch.save(dict(model=torch.load(ROOT + "/.cache/m1/f_large1.pt", map_location="cpu"), signs=vocabulary.signs, letters=vocabulary.letters,
                    config=dict(size=512, layers=6, heads=8, dropout=0.3)), HERE + "/reading.pt")
    shutil.copytree(ROOT + "/.cache/night2", HERE + "/english", dirs_exist_ok=True)
    shutil.copyfile(os.path.dirname(HERE) + "/ramses_transliterator.py", HERE + "/ramses_transliterator.py")
    shutil.copyfile(os.path.dirname(HERE) + "/picker_lists.py", HERE + "/picker_lists.py")
    print(f"{len(known)} known sentences, {sum(bool(k[1]) for k in known.values())} with English; {len(spelled)} words; "
          f"{len(usable)} signs, {sum(s in picture for s in usable)} with a picture, {sum(len(g['signs']) for g in groups)} on the keyboard")


if __name__ == "__main__":
    main()
