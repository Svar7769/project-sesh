"""Links every word to its dictionary meanings. The links were made by scholars (AES); the meanings come from the
Ancient Egyptian Dictionary (S. D. Schweitzer, CC BY-SA 4.0). Only training lines are used."""
import collections, csv, difflib, json, os, re, xml.etree.ElementTree as T, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LANG = "{http://www.w3.org/XML/1998/namespace}lang"
ID = "{http://www.w3.org/XML/1998/namespace}id"


def dictionary():
    out = {}
    for e in T.parse(ROOT + "/.cache/dictionary/dictionary.xml").iter():
        if e.tag.split("}")[-1] != "entry":
            continue
        d = dict(form="", kind="", en="", de="")
        for x in e.iter():
            tag = x.tag.split("}")[-1]
            if tag == "orth":
                d["form"] = x.text or ""
            elif tag == "term" and not d["kind"]:
                d["kind"] = x.text or ""
            elif tag == "cit" and x.get("type") == "translation":
                d[x.get(LANG)] = "".join(x.itertext()).strip()
        out[e.get(ID)[3:]] = d
    return out


def table(name):
    csv.field_size_limit(10 ** 9)
    with open(f"{ROOT}/final2/{name}.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


letters = lambda t: re.sub(r"[^a-zꜣꜥḥḫẖšṯḏjyꞽi0-9]", "", t.lower())


def sentences():
    z = zipfile.ZipFile(ROOT + "/.cache/dictionary/aes.zip")
    out = {}
    for n in z.namelist():
        if n.endswith(".json") and "/aes/" in n:
            out.update(json.loads(z.read(n)))
    return out


def links(rows, aes):
    """for each row: the dictionary number of every word, or None"""
    for r in rows:
        s = aes.get(r["id"].split(":")[-1].split("#")[0])
        words, raw = r["translit"].split(), r["translit_raw"].split()
        if not s or len(words) != len(raw):
            continue
        tokens = [t for t in s["token"] if t.get("lemmaID")]
        a, b = [letters(x) for x in raw], [letters(t["written_form"]) for t in tokens]
        found = [None] * len(words)
        for m in difflib.SequenceMatcher(None, a, b, False).get_matching_blocks():
            for i in range(m.size):
                found[m.a + i] = tokens[m.b + i]["lemmaID"]
        yield r, words, found, s


def main():
    book, aes = dictionary(), sentences()
    of_word, of_signs = collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    n = linked = 0
    for r, words, found, _ in links([r for r in table("model1_train") if r["source"] == "AES"], aes):
        for w, g, l in zip(words, r["signs"].split(" | "), found):
            n += 1
            if l in book:
                linked += 1
                of_word[w][l] += 1
                of_signs[w + " " + g][l] += 1
    print("training words", n, "linked %.1f%%" % (100 * linked / n))
    used = {l for c in of_word.values() for l in c}
    json.dump(dict(book={l: [book[l]["form"], book[l]["en"], book[l]["de"], book[l]["kind"]] for l in used},
                   word={w: c.most_common(4) for w, c in of_word.items()},
                   signs={k: c.most_common(3) for k, c in of_signs.items() if c.most_common(1)[0][0] != of_word[k.split()[0]].most_common(1)[0][0]}),
              open(HERE + "/meanings.json", "w", encoding="utf-8"), ensure_ascii=False)
    return book, aes, of_word, of_signs


if __name__ == "__main__":
    main()
