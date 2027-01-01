"""Puts the German translations of the TLA into English again, with a better translator that knows it is Egyptology.
python retranslate.py trial    the same 100 random lines that were checked by hand
python retranslate.py all      every German line; can be stopped and started again"""
import csv, json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
OUT, MODEL, REPO = HERE + "/better_english", WORK + "/.cache/translator", "unsloth/gemma-3-12b-it-bnb-4bit"
os.makedirs(OUT, exist_ok=True)
BEGAN = time.time()


def log(text):
    text = f"{time.strftime('%H:%M')}  [better translator] {text}  ({(time.time() - BEGAN) / 60:.0f} min)"
    print(text, flush=True)
    for path in (OUT + "/log.txt", WORK + "/LIVE.log"):
        open(path, "a", encoding="utf-8").write(text + "\n")


RULES = ("You are a professional translator for a museum. Translate this sentence from an ancient Egyptian text from German into natural, correct English. "
         "Keep the exact meaning. If it is only part of a sentence, translate only that part. Write only the translation.")
NAMES = {"Chontamenti": "Khentamenti", "Harachte": "Horakhty", "Chepri": "Khepri", "Anubis": "", "Sachmet": "Sekhmet", "Chnum": "Khnum", "Chons": "Khonsu", "Thot": "Thoth", "Tefnut": "", "Schu": "Shu", "Sothis": "", "Apophis": "Apep",
         "Upuaut": "Wepwawet", "Aton": "Aten", "Kusch": "Kush", "Punt": "", "Retjenu": "", "Theben": "Thebes", "Memphis": "", "Pavian": "baboon"}


def clean(t):
    """takes out the marks and explanations of the editors, keeps the words they added to complete a sentence"""
    t = re.sub(r"\s+", " ", t).replace("\u3008", "").replace("\u3009", "").replace("\u2329", "").replace("\u232a", "").replace("Rangtitel", "")
    t = re.sub(r"\((?:d\. ?h\.|wörtl|w[öo]rtlich|oder|lies|sic|gemeint|=|s\. ?o\.|vgl|bzw|o\. ?ä|\?)[^()]*(?:\([^()]*\)[^()]*)*\)", "", t)
    t = re.sub(r"\$\[[^\]]*\]\$|\[§[^\]]*\]|\{[^{}]*\}", "", t)
    t = re.sub(r"\(\?\)|\[\?\]|[\[\]()〈〉⟨⟩⸢⸣⸮$]", "", t)
    return re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", t)).strip()


WORDS = [("[Nn]eunheit", "Neunheit = Ennead"), ("[Oo]pfer", "Opfer = offering; Totenopfer = invocation offering; Ein Opfer, das der König gibt = An offering that the king gives"), ("siegler", "Siegler = seal-bearer; Gottessiegler = god's seal-bearer"),
         ("gerechtfertigt", "der Gerechtfertigte = the justified one"), ("übersetz|setz|gesetzt", "übersetzen, by boat = to ferry across, to cross"), ("[Vv]orlesepriester", "Vorlesepriester = lector priest"), ("[Vv]erklär", "verklären = to transfigure; Verklärter = akh-spirit"),
         ("Schlacht", "Schlachtvieh = cattle for slaughter"), ("[Ee]hrwürdig|[Vv]ersorgt", "der Ehrwürdige, der Versorgte = the revered one"), ("Gau", "Gau = nome"), ("Natron", "Natron = natron"), ("Allherr", "Allherr = Lord of All"),
         ("Westlichen", "die Westlichen = the Westerners"), ("Beide[nr]? Länder|beiden Länder", "die Beiden Länder = the Two Lands"), ("Ufer", "die beiden Ufer = the Two Banks"), ("Gelandet|landen", "der Gelandete = the one who has landed, the dead"),
         ("[Kk]önigsbeamt", "Königsbeamtin = royal official"), ("Beischrift", "Beischrift = caption"), ("[Gg]ötterhalle|[Gg]otteshalle", "Gotteshalle = divine booth"), ("l\\.h\\.g", "l.h.g. = l.p.h."), ("Regierungsjahr", "Regierungsjahr = regnal year")]


def ask(german):
    words = [w for p, w in WORDS if re.search(p, german)] + [f"{g} = {e}" for g, e in NAMES.items() if e and re.search(rf"\b{g}", german)]
    return RULES + ("\nIn this text: " + "; ".join(words) + "." if words else "") + "\n\n" + clean(german)


CHECK = ("You check the English translation of a German sentence from an ancient Egyptian text. "
         "If the English has the same meaning as the German, answer only: OK\n"
         "If words are translated wrongly, or something is missing, answer with the corrected English sentence. Change only what is wrong and keep all other words exactly as they are. "
         "Style, word order and spelling of names are not mistakes. Give no explanation.")


def ask_check(german, english):
    words = [w for p, w in WORDS if re.search(p, german)] + [f"{g} = {e}" for g, e in NAMES.items() if e and re.search(rf"\\b{g}", german)]
    return CHECK + ("\nIn this text: " + "; ".join(words) + "." if words else "") + "\n\nGerman: " + clean(german) + "\nEnglish: " + english


def german_lines():
    with open(WORK + "/final2/model2_train.csv", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["source"] == "TLA-German"]


def load():
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    if not os.path.exists(MODEL + "/done"):
        from huggingface_hub import snapshot_download
        log("downloading the translator")
        snapshot_download(REPO, local_dir=MODEL, allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"], max_workers=2)
        open(MODEL + "/done", "w").close()
        log("download finished")
    tokens = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(MODEL, device_map={"": 0}, dtype=torch.bfloat16).eval()
    model.model.vision_tower = model.model.multi_modal_projector = None       # it only has to read text
    torch.cuda.empty_cache()
    log(f"translator loaded, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the card")
    return tokens, model


def translate(tokens, model, lines, room=5500, told=None, ask=ask):
    """in groups of lines of similar length; room: how many tokens a group may take on the card"""
    import torch
    texts = [tokens.apply_chat_template([dict(role="user", content=ask(*l) if isinstance(l, tuple) else ask(l))], tokenize=False, add_generation_prompt=True) for l in lines]
    size = [len(t) for t in tokens(texts, add_special_tokens=False)["input_ids"]]
    new = [min(400, 25 + len(l[1] if isinstance(l, tuple) else l) // 3) for l in lines]
    out, order, at = {}, sorted(range(len(lines)), key=lambda i: size[i]), 0
    while at < len(order):
        n = 1
        while at + n < len(order) and n < 32 and (n + 1) * (size[order[at + n]] + max(new[i] for i in order[at:at + n + 1])) <= room:
            n += 1
        part = order[at:at + n]
        at += n
        b = tokens([texts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.no_grad():
            o = model.generate(**b, max_new_tokens=max(new[i] for i in part), do_sample=False, top_p=None, top_k=None)
        for i, t in zip(part, tokens.batch_decode(o[:, b["input_ids"].shape[1]:], skip_special_tokens=True)):
            out[i] = " ".join(t.split())
        if told:
            told(out)
    return [out[i] for i in range(len(lines))]


if __name__ == "__main__":
    lines = german_lines()
    if sys.argv[1] == "trial":
        long = [r for r in lines if int(r["n_words"]) >= 3]
        some = random.Random(2026).sample(long, 100)
        some += random.Random(777).sample([r for r in long if r not in some], 100)
        tokens, model = load()
        began = time.time()
        new = translate(tokens, model, [r["english_raw"] for r in some])
        log(f"trial: 200 lines in {time.time() - began:.0f} seconds")
        json.dump([dict(german=r["english_raw"], old=r["english"], new=n) for r, n in zip(some, new)], open(OUT + "/trial.json", "w", encoding="utf-8"), ensure_ascii=False)
    if sys.argv[1] == "all":                                                   # only wrong words are changed; right lines stay as they are
        TINY, file = "--tiny" in sys.argv, OUT + ("/checked_tiny.jsonl" if "--tiny" in sys.argv else "/checked.jsonl")
        done = {}
        if os.path.exists(file):
            for l in open(file, encoding="utf-8"):
                try:
                    q = json.loads(l)
                    done[q["german"], q["old"]] = q["new"]
                except ValueError:
                    pass
        pairs = list(dict.fromkeys((r["english_raw"], r["english"]) for r in lines))
        random.Random(0).shuffle(pairs)
        pairs = pairs[:60] if TINY else pairs
        todo = [p for p in pairs if p not in done]
        log(f"checks {len(pairs)} different lines against the German, {len(done)} are done already")
        tokens, model = load()
        plain = lambda t: re.sub(r"[\W_]+", " ", t.lower()).strip()
        for at in range(0, len(todo), 1000):
            part, k = todo[at:at + 1000], 0
            answers = translate(tokens, model, part, ask=ask_check)
            with open(file, "a", encoding="utf-8") as out:
                for (german, old), a in zip(part, answers):
                    same = plain(a) in ("ok", "", plain(old))
                    german_left = [w for w in re.findall(r"[^\W\d_]{5,}", a) if w not in old and re.search(rf"\b{re.escape(w)}\b", german)]
                    strange = len(a) > 2 * len(old) + 40 or len(a) < 0.4 * len(old)       # a runaway or cut-off answer
                    new = old if same or german_left or strange else a
                    k += new != old
                    out.write(json.dumps(dict(german=german, old=old, new=new), ensure_ascii=False) + "\n")
            n = at + len(part)
            log(f"{n} of {len(todo)} lines checked, {100 * k / len(part):.0f}% of the last ones changed, about {(time.time() - BEGAN) / n * (len(todo) - n) / 60:.0f} minutes left")
        log("all lines are checked")
