"""Project Sesh. Signs in, then for every word: its reading, its meanings, where the reading comes from and how far
to trust it. Similar known sentences help to check. Your corrections are kept and used at once.

    python app.py            then open http://localhost:8000
Only this computer can open the page. From another computer: ssh -L 8000:localhost:8000 <lab machine>
    python app.py --cpu      while something else is using the graphics card
Needs: torch, transformers, numpy and an NVIDIA graphics card.
"""
import collections, difflib, json, math, os, re, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("SESH_MODELS", HERE)                 # the trained models, kept outside git
DATA = os.environ.get("SESH_DATA", HERE)                     # your corrections and your work, kept outside git
HOST = os.environ.get("HOST", "127.0.0.1")                   # inside Docker 0.0.0.0. Docker itself then opens it to this computer only
sys.path.insert(0, HERE)
import torch

import picker_lists as K
import ramses_transliterator as R
from detector import Detector, level_of
from evidence import Evidence
from known import Known
from restore import Dater, Restorer
import works

VERSION = 16                                               # the page asks for this, to notice an old server
PORT = int(os.environ.get("PORT", 8000))
SURE = 0.90                                               # a word below this share of the 8 answers is marked
LOCK = threading.Lock()
FILES = threading.Lock()                                    # saving your work never waits for the models
if "--cpu" in sys.argv:                                   # slower, but leaves the graphics card alone
    import contextlib
    torch.set_num_threads(4)
    for module in (R, K):
        module.DEVICE, module.fast = "cpu", contextlib.nullcontext


class CountingVocabulary(R.Vocabulary):
    """the new reading model gets repeated number signs counted: V20 V20 V20 -> V20 x3"""
    def encode_signs(self, signs):
        return super().encode_signs(R.count_numbers(list(signs))[0])


class Reader:
    def __init__(self):
        from transformers import ByT5Tokenizer, T5ForConditionalGeneration
        self.model, vocabulary, config = R.load_model(MODELS + "/reading.pt")
        self.vocabulary = CountingVocabulary(vocabulary.signs, vocabulary.letters) if config.get("counted") else vocabulary
        self.tokens, self.english = ByT5Tokenizer(), T5ForConditionalGeneration.from_pretrained(MODELS + "/english").to(R.DEVICE).eval()
        t = json.load(open(HERE + "/texts.json", encoding="utf-8"))
        self.known, self.near, self.words, self.often = t["known"], t["near"], t["words"], t["often"]
        self.start = collections.defaultdict(set)          # which known sentences contain three signs in a row
        for signs in self.known:
            s = signs.split()
            for g in zip(s, s[1:], s[2:]):
                self.start[g].add(signs)
        self.lines_with = collections.defaultdict(list)
        for i, (text, _) in enumerate(self.near):
            for w in set(text.split()):
                self.lines_with[w].append(i)
        self.weight = {w: math.log(1 + len(self.near) / len(l)) for w, l in self.lines_with.items()}
        m = json.load(open(HERE + "/meanings.json", encoding="utf-8"))
        self.made = json.load(open(HERE + "/meanings_en.json", encoding="utf-8"))      # English for entries that had only German. Not from a scholar
        self.book, self.senses, self.senses_by_signs = m["book"], m["word"], m["signs"]
        self.evidence = Evidence(json.load(open(HERE + "/spellings.json", encoding="utf-8")))
        self.one = json.load(open(HERE + "/joins.json", encoding="utf-8"))      # "nbt hwt" -> [nbt-hwt, how often joined, how often apart]
        self.names = Known(HERE + "/known_names.json")
        self.detector = Detector(HERE + "/detector.json", self.evidence)
        self.restorer = Restorer([l.split() for l in open(HERE + "/lines.txt", encoding="utf-8")], trust=4)
        self.dater = Dater(json.load(open(HERE + "/periods.json", encoding="utf-8")))
        self.load_corrections()
        self.size = [math.sqrt(sum(self.weight[w] ** 2 for w in set(text.split()))) or 1 for text, _ in self.near]

    # ---------------- reading
    def read(self, signs):
        n = 1 if len(signs) <= 60 else max(2, round(len(signs) / 40))      # long lines are read in parts
        parts = [signs[len(signs) * q // n:len(signs) * (q + 1) // n] for q in range(n)]
        words = []
        for part, answers in zip(parts, K.best_answers(self.model, self.vocabulary, parts, 8)):
            found = self.with_doubt([(t.split(), p * (len(t) + 1)) for t, p in answers])
            for word, chance in zip(found, self.detector.chances(self.model, self.vocabulary, part, answers)):
                word["wrong"] = round(chance, 3)
            words += found
        return words

    @staticmethod
    def with_doubt(answers):
        """a word is sure if nearly all 8 answers agree on it; otherwise the other readings are listed"""
        top = max(p for _, p in answers)
        share = [math.exp(p - top) for _, p in answers]
        total, best = sum(share), answers[0][0]
        agree, others = [0.0] * len(best), [collections.Counter() for _ in best]
        for (other, _), s in zip(answers, share):
            for kind, a, b, c, d in difflib.SequenceMatcher(None, best, other, autojunk=False).get_opcodes():
                for i in range(a, b):
                    if kind == "equal":
                        agree[i] += s / total
                    else:
                        whole = other[c:d] if b - a == 1 else other[c + i - a:c + i - a + 1]
                        others[i][" ".join(whole) or "(nothing)"] += s / total
        return [dict(text=w, share=round(min(1.0, g), 3), sure=g >= SURE, others=[[t, round(p, 3)] for t, p in o.most_common(4)])
                for w, g, o in zip(best, agree, others)]

    # ---------------- English
    def closest(self, text):
        """the most similar known line is shown to the English model as an example"""
        points = collections.defaultdict(float)
        for w in set(text.split()):
            for i in self.lines_with.get(w, ()):
                points[i] += self.weight[w] ** 2
        plain = text.replace(" ", "")
        for i in sorted(points, key=lambda i: -points[i] / self.size[i])[:200]:
            if self.near[i][0].replace(" ", "") != plain:
                return self.near[i]

    @torch.no_grad()
    def translate(self, text):
        if not text.strip():
            return ""
        near, line = self.closest(text), text
        if near:
            line += f" # {near[0]} = {near[1]}"
        if len(line.encode()) >= 512:
            line = text
        b = self.tokens([line], return_tensors="pt").to(R.DEVICE)
        with R.fast():
            out = self.english.generate(**b, num_beams=8, max_new_tokens=384)
        return self.tokens.batch_decode(out, skip_special_tokens=True)[0]

    # ---------------- known sentences
    def look_up(self, signs):
        line = " ".join(signs)
        if line in self.known:
            return self.shown(line, 1.0)
        found = collections.Counter(s for g in zip(signs, signs[1:], signs[2:]) for s in self.start.get(g, ()))
        best = (0, None)
        for other, _ in found.most_common(60):
            o = other.split()
            m = sum(b.size for b in difflib.SequenceMatcher(None, signs, o, autojunk=False).get_matching_blocks())
            best = max(best, (2 * m / (len(signs) + len(o)), other))
        return self.shown(best[1], best[0]) if best[0] >= 0.8 else None

    def shown(self, line, same):
        text, english, who, period = self.known[line]
        return dict(signs=line.split(), translit=text, english=english, period=period, same=round(same, 3),
                    who="scholar" if who == "human" else "machine, from the scholar's German" if who else "")

    # ---------------- what helps to check a reading
    def meanings(self, word, signs):
        """dictionary meanings; the ones scholars chose for exactly these signs come first"""
        first = self.senses_by_signs.get(word + " " + "-".join(signs), [])
        out = []
        for number, n in first + [x for x in self.senses.get(word, []) if x[0] not in [f[0] for f in first]]:
            form, english, german, kind = self.book[number]
            made = self.made.get(number, "") if not english else ""
            out.append(dict(form=form, text=english or made or german, language="" if english or made else "German", made=bool(made), kind=kind.split("/")[0].split("_")[0]))
        return out[:4]

    def cards(self, words, signs):
        """for every word: its signs, its meanings, what the database says, and how far to trust it"""
        out = []
        for w, (a, b) in zip(words, self.evidence.match([w["text"] for w in words], signs)):
            piece = signs[a:b]
            e = self.evidence.about(w["text"], piece)
            yours = self.my_words.get("-".join(piece), {})
            other, seen = [], {w["text"]}
            for text, why in ([(t, "your correction") for t in yours] + [(t, "model") for t, _ in w["others"]]
                              + [(t, f"database, {n} " + ("time" if n == 1 else "times")) for t, n in e["instead"]]):
                if text not in seen and text != "(nothing)":
                    seen.add(text)
                    other.append(dict(text=text, why=why, meanings=self.meanings(text, piece)[:1]))
            out.append(dict(text=w["text"], from_sign=a, to_sign=b, share=round(w["share"], 3), seen=e["seen"], of=e["of"], known=e["known"],
                            level=level_of(w.get("wrong", 0)), wrong=w.get("wrong"), yours=w["text"] in yours, other=other[:6], meanings=self.meanings(w["text"], piece)))
        return out

    def parallels(self, signs):
        """the known sentences that share the most signs"""
        found = collections.Counter(s for g in zip(signs, signs[1:], signs[2:]) for s in self.start.get(g, ()))
        mine, scored = " ".join(signs), []
        for other, _ in found.most_common(80):
            o = other.split()
            m = sum(b.size for b in difflib.SequenceMatcher(None, signs, o, autojunk=False).get_matching_blocks() if b.size > 1)
            scored.append((other == mine, 2 * m / (len(signs) + len(o)), other))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [self.shown(o, 1.0 if exact else same) for exact, same, o in scored[:12] if same >= 0.4 or exact][:3]

    def examples(self, signs, word):
        """known sentences where scholars found these signs, read as this word; short ones translated by a scholar come first"""
        piece, out = " " + " ".join(signs) + " ", []
        for same_signs in (True, False):
            for line, (text, english, who, _) in self.known.items():
                if not english or (same_signs and piece not in f" {line} ") or (word and word not in text.split()) or (not same_signs and not word):
                    continue
                out.append((not same_signs, who != "human", abs(len(text.split()) - 6), line))
            if out:
                break
        found, seen = [], set()
        for other, _, _, line in sorted(out)[:40]:
            k = self.shown(line, 0)
            if k["english"].lower() in seen:
                continue
            seen.add(k["english"].lower())
            at = -1 if other else len(f" {line} ".split(piece)[0].split())
            found.append(dict(k, at=at, length=len(signs), other_signs=other))
        return dict(found=found[:3], total=len(out))

    # ---------------- your corrections
    def load_corrections(self):
        file = DATA + "/corrections.json"
        self.corrections = json.load(open(file, encoding="utf-8")) if os.path.exists(file) else {}
        self.my_words = {}
        for line, c in self.corrections.items():
            words, signs = c["translit"].split(), line.split()
            for w, (a, b) in zip(words, self.evidence.match(words, signs)):
                if b > a and w not in c.get("model", "").split():       # only words that you changed
                    self.my_words.setdefault("-".join(signs[a:b]), {})[w] = 1

    def keep_corrections(self):
        with open(DATA + "/corrections.new", "w", encoding="utf-8") as f:
            json.dump(self.corrections, f, ensure_ascii=False, indent=1)
        os.replace(DATA + "/corrections.new", DATA + "/corrections.json")
        self.load_corrections()

    def eyes(self):
        """the two photo models, loaded the first time you use the photo page"""
        if not hasattr(self, "_eyes"):
            have = all(os.path.exists(f"{MODELS}/{f}") for f in ("finder.pt", "signs_model.pt"))
            self._eyes = __import__("vision").Vision() if have else None
        return self._eyes

    def joins(self, words):
        """neighbouring words that may be one name or title: our texts mostly join them, or another answer of the model does.
        Only offered, never done by itself: on 1,162 validation lines about 3 in 10 offers were right"""
        out, text = [], [w["text"] for w in words]
        for i in range(len(words)):
            for b in range(i + 2, min(len(words), i + 6) + 1):
                key = " ".join(text[i:b]).replace("-", " ")
                found = {}
                if key in self.one:
                    found[self.one[key][0]] = self.one[key][1]
                for w in words[i:b]:
                    for t, _ in w["others"]:
                        if "-" in t and t.replace("-", " ") == key:
                            found.setdefault(t, 0)
                out += [{"from": i, "to": b, "text": t, "seen": n} for t, n in found.items()]
        return sorted(out, key=lambda j: -j["seen"])[:12]

    def recut(self, signs, translit):
        """the word cards for a reading that you typed"""
        words = [dict(text=t, share=1.0, sure=True, others=[]) for t in translit.split()]
        cards = self.cards(words, signs)
        return dict(cards=cards, joins=self.joins(words), names=self.names.find([c["text"] for c in cards], signs, [(c["from_sign"], c["to_sign"]) for c in cards]))

    def answer(self, typed, test=False):
        """everything the page shows for one line. '?' stands for a sign that is damaged or missing"""
        signs, gaps = list(typed), []
        for i, s in enumerate(typed):
            if s == "?":
                choices = self.restorer.fill(signs, i)
                gaps.append(dict(at=i, choices=[dict(sign=c, chance=round(p, 3), texts=n) for c, p, n in choices]))
                signs[i] = choices[0][0]
        line = " ".join(signs)
        words = self.read(signs) if signs else []
        model = " ".join(w["text"] for w in words)
        mine = None if test or gaps else self.corrections.get(line)
        scholar = None if test or gaps or mine else self.known.get(line)
        if scholar and not scholar[1]:
            scholar = None
        final = mine["translit"] if mine else scholar[0] if scholar else None
        if final:
            words = [dict(text=t, share=1.0, sure=True, others=[]) for t in final.split()]
        cards, joins = self.cards(words, signs), [] if mine or scholar else self.joins(words)
        for j in joins:                                          # such an answer replaces several words, so it is not a choice for one
            for c in cards[j["from"]:j["to"]]:
                c["other"] = [o for o in c["other"] if o["text"] != j["text"]]
        for c in cards:
            if mine:
                c["level"], c["yours"] = "good", True
            elif scholar:
                c["level"], c["scholar"] = "good", True
            c["guess"] = any(c["from_sign"] <= g["at"] < c["to_sign"] for g in gaps)
            if c["guess"] and c["level"] == "good":
                c["level"] = "check"
        names = self.names.find([c["text"] for c in cards], signs, [(c["from_sign"], c["to_sign"]) for c in cards])
        for h in names:                                          # dev test: such words were right in 11 of 21 cases, not in 1 of 5
            if h["by"] == "reading" and h["kind"] != "god" and h["sure"]:
                for c in cards[h["from"]:h["to"]]:
                    if c["level"] == "doubt":
                        c["level"], c["softer"] = "check", True
        draft = self.translate(model) if model else ""
        chance, why = self.dater.date(typed)
        return dict(cards=cards, joins=joins, names=names, translit=" ".join(w["text"] for w in words), model=model, draft=draft,
                    english=mine["english"] if mine else scholar[1] if scholar else draft,
                    source="you" if mine else ("scholar" if scholar[2] == "human" else "scholar, German put into English by machine") if scholar else "model",
                    corrected=bool(mine), parallels=[k for k in self.parallels(signs) if not (scholar and k["same"] == 1)], gaps=gaps, signs=signs,
                    period=dict(chance=[round(c, 2) for c in chance], why=why) if len(typed) - len(gaps) >= 4 else None,
                    unknown=[s for s in signs if s not in self.vocabulary.sign_id])

    def find(self, q):
        """words that start with these letters, with their usual spellings"""
        plain = lambda t: t.translate(str.maketrans("ꜣꜥḥḫẖšṯḏ", "aahhhstd"))
        hits = [w for w in self.words if w.startswith(q) or plain(w).startswith(q)]
        hits.sort(key=lambda w: (w != q, plain(w) != q, -self.often[w]))
        return [dict(word=w, spellings=[s.split("-") for s in self.words[w][:4]]) for w in hits[:12]]


def handler(reader):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(open(HERE + "/page.html", "rb").read(), "text/html")
            elif self.path == "/keyboard":
                self.send(open(HERE + "/keyboard.json", "rb").read())
            elif self.path == "/names":                                     # everyday words for signs: flag, water, box
                self.send(open(HERE + "/names.json", "rb").read())
            elif self.path == "/version":
                self.send(dict(version=VERSION))
            elif self.path == "/autotest":
                self.send(open(HERE + "/autotest.json", "rb").read())
            elif self.path == "/corrections":
                self.send([dict(signs=k.split(), **c) for k, c in reader.corrections.items()][::-1])
            elif self.path == "/works":                                     # the start page: everything you worked on
                self.send(works.listed())
            elif re.fullmatch(r"/work/\d+(_small)?\.jpg", self.path):
                file = works.PLACE + self.path[5:]
                self.send(open(file, "rb").read(), "image/jpeg") if os.path.exists(file) else self.send_error(404)
            elif self.path in ("/signs.ttf", "/signs2.ttf"):
                self.send(open(HERE + self.path, "rb").read(), "font/ttf")
            else:
                self.send_error(404)

        def do_POST(self):
            # only this page may ask: other websites cannot send this content type without permission
            if self.headers.get("Content-Type") != "application/json" or int(self.headers.get("Content-Length", 0)) > (30000000 if self.path in ("/photo", "/work/save") else 200000):
                return self.send_error(400)
            q, began = json.loads(self.rfile.read(int(self.headers["Content-Length"]))), time.time()
            if self.path.startswith("/work/"):
                try:
                    with FILES:
                        self.send(works.save(q["work"]) if self.path == "/work/save" else works.load(q["id"]) if self.path == "/work/open" else works.remove(q["id"]) or {})
                except (OSError, ValueError, KeyError) as e:
                    self.send(dict(error="This work could not be opened or saved: " + str(e)))
                return
            with LOCK:
                if self.path == "/read":
                    signs = [str(s) for s in q["signs"]][:240]
                    self.send(dict(reader.answer(signs, bool(q.get("test"))), typed=signs, seconds=round(time.time() - began, 1)))
                elif self.path == "/word":                                  # you chose another reading for one word
                    signs = [str(s) for s in q["signs"]][:40]
                    self.send(dict(meanings=reader.meanings(str(q["text"]), signs), **reader.evidence.about(str(q["text"]), signs)))
                elif self.path == "/examples":
                    self.send(reader.examples([str(x) for x in q["signs"]][:40], str(q.get("word", ""))))
                elif self.path == "/english":
                    text = str(q["translit"])[:400]
                    self.send(dict(english=reader.translate(text), **(reader.recut([str(s) for s in q["signs"]][:240], text) if q.get("signs") else {})))
                elif self.path.startswith("/photo"):                        # the photo page
                    eyes = reader.eyes()
                    if eyes is None:
                        return self.send(dict(error="The photo models are not installed: finder.pt and signs_model.pt are missing."))
                    if self.path == "/photo":
                        got = eyes.take(q["data"])
                        works.keep_photo(got["id"], eyes.photos[got["id"]])
                        self.send(got)
                    elif not eyes.have(str(q.get("id")), works.photo):
                        self.send(dict(error="The photo is gone. Please choose it again."))
                    elif self.path == "/photo/find":
                        signs = eyes.run(eyes.find, q["id"], q["region"])
                        self.send(dict(signs=signs, left=eyes.run(eyes.look_left, eyes.photos[q["id"]], [(s["top"][0][0], s["box"]) for s in signs])))
                    elif self.path == "/photo/facing":
                        self.send(dict(left=eyes.run(eyes.look_left, eyes.photos[q["id"]], [(s[0], s[1]) for s in q["signs"]])))
                    elif self.path == "/photo/name":
                        self.send(dict(top=eyes.run(eyes.name, eyes.photos[q["id"]], [q["box"]])[0]))
                    else:
                        self.send_error(404)
                elif self.path == "/find":
                    self.send(reader.find(str(q["q"])[:30].lower()))
                elif self.path == "/save":
                    reader.corrections[" ".join(q["signs"])] = dict(translit=" ".join(str(q["translit"]).split()), english=str(q["english"]).strip(),
                                                                    model=str(q["model"]), saved=time.strftime("%Y-%m-%d %H:%M"))
                    reader.keep_corrections()
                    self.send(dict(count=len(reader.corrections)))
                elif self.path == "/forget":
                    reader.corrections.pop(" ".join(q["signs"]), None)
                    reader.keep_corrections()
                    self.send(dict(count=len(reader.corrections)))
                else:
                    self.send_error(404)

        def log_message(self, form, *a):
            print(time.strftime("%H:%M:%S"), form % a, flush=True)
    return Handler


if __name__ == "__main__":
    missing = [f for f in ("reading.pt", "english/model.safetensors", "english/config.json") if not os.path.exists(f"{MODELS}/{f}")]
    if missing:
        sys.exit("These model files are missing: " + ", ".join(missing) + ". Copy them with ./get_models.sh, see README.md.")
    os.makedirs(DATA, exist_ok=True)
    print("loading the models ...", flush=True)
    server = ThreadingHTTPServer((HOST, PORT), handler(Reader()))
    print(f"ready: open http://localhost:{PORT}   (Ctrl+C stops it)", flush=True)
    server.serve_forever()
