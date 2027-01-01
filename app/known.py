"""Known names: is a word, or a run of signs, the name of a king, a queen or a god that we know?
The list is known_names.json (made by build_names.py). It does not change the reading, it only explains it."""
import json, re, unicodedata


def key(text):
    """one form for the different ways to write a transliteration: Dsr-kA-Raw and dsr-kA-ra are the same name"""
    t = unicodedata.normalize("NFC", text.lower()).replace("i\u032f", "j").replace("\ua7bd", "j").replace("u\u032f", "w").replace("\u02be", "")
    t = re.sub(r"[^\w]|_", "", t).replace("y", "j").replace("z", "s")
    for a, b in (("r\ua725w", "r\ua725"), ("jnpw", "jnp"), ("\u1e0f\u1e25wtj", "\u1e0f\u1e25wt"), ("mn\u1e6fw", "mn\u1e6f")):
        t = t.replace(a, b)
    return t


class Known:
    def __init__(self, file):
        d = json.load(open(file, encoding="utf-8"))
        self.names, self.signs = d["names"], {tuple(k.split()): v for k, v in d["signs"].items()}

    def find(self, words, signs=None, spans=None):
        """words: the reading, word by word. signs and spans: the typed signs, and which of them each word covers.
        Gives [{from, to, kind, name, who, sure, by}], by = "reading" or "signs"."""
        out, i = [], 0
        while i < len(words):
            for j in range(min(len(words), i + 6), i, -1):                   # a long name can be split into several words
                hit = self.names.get(key("".join(words[i:j])))
                if hit and (j == i + 1 or hit["kind"] != "god"):
                    out.append(dict(hit, **{"from": i, "to": j, "by": "reading"}))
                    i = j - 1
                    break
            i += 1
        if signs and spans:                                                  # the same signs were read as a king's name before
            for n in range(12, 2, -1):
                for a in range(len(signs) - n + 1):
                    who = self.signs.get(tuple(signs[a:a + n]))
                    if not who:
                        continue
                    at = [w for w, (x, y) in enumerate(spans) if x < a + n and y > a]
                    # a god's name inside a royal name (Amun in Amenirdis) gives way to the royal name
                    out = [h for h in out if not (at and h["kind"] == "god" and h["from"] >= at[0] and h["to"] <= at[-1] + 1)]
                    if at and not any(h["from"] <= at[-1] and h["to"] > at[0] for h in out):
                        out.append(dict(self.names[who], **{"from": at[0], "to": at[-1] + 1, "by": "signs"}))
        return sorted(out, key=lambda h: h["from"])
