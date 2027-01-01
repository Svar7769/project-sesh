"""The word judge: sees the signs, the reading and the English of a line and says for every word how likely it is to be wrong.
A model of its own beside the translator. It learns from training lines only; in each practice line we know which words are wrong.
Start: python train_judge.py   (waits for the graphics card, then: wrong readings -> practice lines -> training -> test)"""
import collections, contextlib, difflib, json, math, os, random, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TINY = "--tiny" in sys.argv
OUT = HERE + "/judge" + ("_tiny" if TINY else "")
ROUNDS, MAX_BYTES, BATCH_BYTES = (1 if TINY else 8), 900, (3000 if TINY else 5000)
PER_STEP = 2                                                              # batches for one step of learning (saves memory on the card)
os.makedirs(OUT, exist_ok=True)


def log(text):
    text = f"{time.strftime('%H:%M')}  [word judge] {text}"
    print(text, flush=True)
    for path in (OUT + "/training_log.txt", *(() if TINY else (WORK + "/LIVE.log",))):
        open(path, "a", encoding="utf-8").write(text + "\n")


def wait_for_the_card():
    english, calm, said = HERE + "/english_dictionary/training_log.txt", 0, 0
    while calm < 3:
        used, total = map(int, subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                              capture_output=True, text=True, check=True).stdout.split("\n")[0].split(","))
        ended = "FINISHED" in open(english, encoding="utf-8").read() or time.time() - os.path.getmtime(english) > 2400
        calm = calm + 1 if ended and total - used > 9000 else 0
        if time.time() - said > 1200:
            said = time.time()
            log("waiting for the English training to finish")
        time.sleep(60)


# ---------- 1. wrong readings: the other answers of the reading model for each training line ----------
def readings():
    sys.path[:0] = [HERE, WORK, HERE + "/helpers"]
    import night_tools as N, ramses_transliterator as R
    if TINY:
        R.DEVICE = N.DEV = sys.modules["better_model1"].DEV = "cpu"
        R.fast = N.amp = contextlib.nullcontext
    import torch
    model, old, _ = R.load_model(HERE + "/app/reading.pt")
    model.to(R.DEVICE)

    class Counting(R.Vocabulary):
        def encode_signs(self, x):
            return super().encode_signs(R.count_numbers(list(x))[0])

    vocabulary = Counting(old.signs, old.letters)
    lines = [(i, r) for i, r in enumerate(N.rows("model1_train", True)) if r.src != "Ramses" and "UNK" not in r.signs and 1 < len(r.signs) <= 60]
    if TINY:
        lines = lines[::len(lines) // 60]
    out = []
    for at in range(0, len(lines), 5000):
        part = lines[at:at + 5000]
        for (i, r), a in zip(part, N.beam([model], [r.signs for _, r in part], vocabulary, 8, 8)):
            out.append(dict(line=i, text=r.text, signs=r.signs, correct=r.translit, others=[t for t, _ in a if t != r.translit and t.strip()]))
        log(f"wrong readings collected for {len(out)} of {len(lines)} training lines")
    json.dump(out, open(OUT + "/readings.json", "w", encoding="utf-8"), ensure_ascii=False)


# ---------- 2. practice lines ----------
def show(signs, words, english, wrong_words, wrong_english, J):
    """the text the judge sees, and the places (last byte of each word) with their labels: [place, kind 0 reading / 1 English, wrong?]"""
    text, places = "", []
    pieces = J.EVIDENCE.match(words, signs)
    for short in (False, True):
        text, places = "", []
        for w, (a, b), bad in zip(words, pieces, wrong_words):
            text += w
            places.append([len(text.encode()) - 1, 0, int(bad)])
            means = "" if short else " / ".join(dict.fromkeys(m for m, _ in J.senses(w)[:3]))
            text += " " + "-".join(signs[a:b]) + (" " + means if means else "") + "; "
        text += "= "
        for w, bad in zip(english.split(), wrong_english):
            text += w
            places.append([len(text.encode()) - 1, 1, int(bad)])
            text += " "
        if len(text.encode()) <= MAX_BYTES:
            break
    return text.strip(), places


def right_words(gold, words):
    right = [False] * len(words)
    for b in difflib.SequenceMatcher(None, gold, words, False).get_matching_blocks():
        for i in range(b.size):
            right[b.b + i] = True
    return right


def swapped(x, rng, J, both):
    """one to three words are wrong: in the English only, or in the reading and the English"""
    choices = collections.defaultdict(list)
    for s in J.swaps(x["signs"], x["correct"].split(), x["english"]):
        a, b, new = x["english"].lower()[s[2][0]:s[2][1]], s[3].lower(), s[3]
        if len(new.split()) == len(a.split()) and not set(a.split()) & set(b.split()) and not re.match(r"(make|be|cause) ", b):
            choices[s[0]].append(s)
    if not choices:
        return None
    words, english, taken, marks = x["correct"].split(), x["english"], [], []
    bad = [False] * len(words)
    for i in rng.sample(sorted(choices), min(len(choices), rng.choice([1, 1, 1, 2, 3]))):
        _, other, span, new, _ = rng.choice(choices[i])
        if any(span[0] < d and c < span[1] for c, d, _ in taken):
            continue
        if not both and rng.random() < 0.35:                               # a word the translator made up, not from similar signs
            new = rng.choice(J.COMMON)
            if J.find(new, english):
                continue
        taken.append((*span, new))
        if both:
            words[i], bad[i] = other, True
    for a, b, new in sorted(taken, reverse=True):
        marks = [(c + len(new) - (b - a), d + len(new) - (b - a)) for c, d in marks] + [(a, a + len(new))]
        english = english[:a] + new + english[b:]
    wrong = [any(m.start() < d and c < m.end() for c, d in marks) for m in re.finditer(r"\S+", english)]
    return show(x["signs"], words, english, bad, wrong, J) if taken else None


def practice(job):
    """one version of a line"""
    x, seed = job
    import make_judge_examples as J
    if not hasattr(J, "COMMON"):
        J.COMMON = sorted({m for w in J.SPELL if sum(J.SPELL[w].values()) >= 20 for m, k in J.senses(w)[:1] if k.startswith(("subst", "verb", "adj"))})
    rng, gold = random.Random(seed), x["correct"].split()
    kind = rng.random()
    if x["english"]:
        e = x["english"]
        if 0.35 <= kind < 0.85:
            made = swapped(x, rng, J, kind >= 0.62)
            if made:
                return made
        if kind < 0.85:
            return show(x["signs"], gold, e, [False] * len(gold), [False] * len(e.split()), J)
    if x["others"] and kind > 0.2:
        words = rng.choice(x["others"]).split()
        return show(x["signs"], words, "", [not r for r in right_words(gold, words)], [], J)
    return show(x["signs"], gold, "", [False] * len(gold), [], J)


def examples():
    from multiprocessing import Pool
    sys.path.insert(0, HERE)
    import make_judge_examples as J
    english = {J.plain(" ".join(t["words"])): t["english"] for t in J.triples()}
    lines = json.load(open(OUT + "/readings.json", encoding="utf-8"))
    for x in lines:
        x["english"] = english.get(J.plain(x["correct"]), "")
    names = sorted({x["text"] or f"block {x['line'] // 50}" for x in lines})
    random.Random(0).shuffle(names)
    check = set(names[:max(1, len(names) // 40)])
    train = [x for x in lines if (x["text"] or f"block {x['line'] // 50}") not in check]
    held = [x for x in lines if (x["text"] or f"block {x['line'] // 50}") in check]
    log(f"{len(lines)} lines, {sum(bool(x['english']) for x in lines)} with English; {len(held)} lines kept apart as a check")
    with Pool(10) as pool:
        for number in range(ROUNDS + 1):
            some = train if number < ROUNDS else held
            made = pool.map(practice, [(x, f"{number} {x['line']}") for x in some], chunksize=100)
            made = [m for m in made if m[1] and len(m[0].encode()) <= MAX_BYTES]
            json.dump(made, open(f"{OUT}/practice_{number if number < ROUNDS else 'check'}.json", "w", encoding="utf-8"), ensure_ascii=False)
            n = collections.Counter((k, w) for _, p in made for _, k, w in p)
            log(f"practice lines {'for round ' + str(number + 1) if number < ROUNDS else 'for the check'}: {len(made)}; wrong: {n[0, 1]} of {n[0, 0] + n[0, 1]} reading words, {n[1, 1]} of {n[1, 0] + n[1, 1]} English words")


# ---------- 3. training ----------
def build():
    import torch
    from transformers import T5EncoderModel

    class Judge(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = T5EncoderModel.from_pretrained(WORK + "/.cache/night2", torch_dtype=torch.float32)
            self.out = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(self.encoder.config.d_model, 2))

        def forward(self, ids):
            return self.out(self.encoder(input_ids=ids, attention_mask=(ids != 0).long()).last_hidden_state.float())

    return Judge()


def groups(rows, rng=None):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0].encode()) + (rng.random() * 40 if rng else 0))
    out, now, longest = [], [], 0
    for i in order:
        n = len(rows[i][0].encode()) + 1
        if now and max(longest, n) * (len(now) + 1) > BATCH_BYTES:
            out.append(now)
            now, longest = [], 0
        now.append(i)
        longest = max(longest, n)
    out.append(now)
    if rng:
        rng.shuffle(out)
    return out


def run(model, rows, g, device):
    import torch
    coded = [[b + 3 for b in rows[i][0].encode()] + [1] for i in g]
    ids = torch.zeros(len(g), max(map(len, coded)), dtype=torch.long)
    for j, c in enumerate(coded):
        ids[j, :len(c)] = torch.tensor(c)
    at = torch.tensor([(j, p, k) for j, i in enumerate(g) for p, k, _ in rows[i][1]]).T.to(device)
    with torch.autocast("cuda", torch.bfloat16) if device == "cuda" else contextlib.nullcontext():
        z = model(ids.to(device))
    return z[at[0], at[1], at[2]], at[2], torch.tensor([float(w or 0) for i in g for _, _, w in rows[i][1]], device=device)


def judge(model, rows, device):
    """the chance of being wrong for every place of every line"""
    import torch
    model.eval()
    out = [None] * len(rows)
    with torch.no_grad():
        for g in groups(rows):
            p, at = torch.sigmoid(run(model, rows, g, device)[0].float()).tolist(), 0
            for i in g:
                out[i] = p[at:at + len(rows[i][1])]
                at += len(rows[i][1])
    return out


def area(score, wrong):
    """how often a wrong word gets a higher score than a right one"""
    import numpy as np
    from scipy.stats import rankdata
    score, wrong = np.asarray(score, float), np.asarray(wrong, bool)
    a, b = wrong.sum(), (~wrong).sum()
    return 100 * (rankdata(score)[wrong].sum() - a * (a + 1) / 2) / max(1, a * b)


def summary(p, rows):
    text = []
    for kind, name in ((0, "reading"), (1, "English")):
        s = [(q, w) for ps, (_, places) in zip(p, rows) for q, (_, k, w) in zip(ps, places) if k == kind]
        if s and 0 < sum(w for _, w in s) < len(s):
            text.append(f"{name}: wrong word ranked above a right one {area(*zip(*s)):.1f}%, at 50% it catches {100 * sum(q > .5 and w for q, w in s) / sum(w for _, w in s):.0f}% of the wrong words with "
                        f"{100 * sum(q > .5 and not w for q, w in s) / sum(not w for _, w in s):.1f}% false alarms")
    return "; ".join(text)


def train():
    import torch
    device = "cuda" if torch.cuda.is_available() and not TINY else "cpu"
    torch.manual_seed(0)
    rng, model = random.Random(0), build().to(device)
    model.encoder.gradient_checkpointing_enable(dict(use_reentrant=False))   # recompute the middle steps instead of keeping them: far less memory
    check = json.load(open(OUT + "/practice_check.json", encoding="utf-8"))
    plan = [groups(json.load(open(f"{OUT}/practice_{n}.json", encoding="utf-8")), rng) for n in range(ROUNDS)]
    total, k, told = sum(map(len, plan)) // PER_STEP, 0, time.time()
    optimizer = torch.optim.AdamW([dict(params=model.encoder.parameters(), lr=1e-4, top=1e-4), dict(params=model.out.parameters(), lr=1e-3, top=1e-3)], weight_decay=0.01)
    log(f"training starts: {ROUNDS} rounds, {total} steps, {sum(p.numel() for p in model.parameters()) / 1e6:.0f} million numbers")
    for number, order in enumerate(plan, 1):
        rows, summed = json.load(open(f"{OUT}/practice_{number - 1}.json", encoding="utf-8")), 0.0
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if number == 1:                                                    # the longest lines first: a lack of memory shows at once
            order.sort(key=lambda g: -max(len(rows[i][0].encode()) for i in g))
            order[:] = order[:10] + rng.sample(order[10:], len(order[10:]))
        for i, g in enumerate(order[:3] if TINY else order, 1):
            for q in optimizer.param_groups:
                q["lr"] = q["top"] * min((k + 1) / 300, max(0.01, (total - k) / max(1, total - 300)))
            z, _, y = run(model, rows, g, device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z.float(), y)
            (loss / PER_STEP).backward()
            if i % PER_STEP == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                k += 1
            summed += float(loss.detach())
            if number == 1 and i in (4, 40, 200):
                log(f"step check: {i} batches done after {time.time() - told:.0f} seconds, loss {summed / i:.3f}")
            if time.time() - told > 150:
                told = time.time()
                log(f"round {number}/{ROUNDS}, {100 * k / total:.0f}% done, loss {summed / i:.3f}")
        if number == 1 and device == "cuda":
            log(f"most memory used: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        log(f"round {number}/{ROUNDS} finished, loss {summed / i:.3f} | made-up mistakes, unseen texts: {summary(judge(model, check[:40] if TINY else check, device), check[:40] if TINY else check)}")
        torch.save({a: b.half() if b.is_floating_point() else b for a, b in model.state_dict().items()}, OUT + "/judge.pt")


# ---------- 4. test on real answers of our models, on texts nobody has trained on ----------
def test():
    import numpy as np, torch
    sys.path.insert(0, HERE)
    import make_judge_examples as J
    device = "cuda" if torch.cuda.is_available() and not TINY else "cpu"
    model = build()
    model.load_state_dict({a: b.float() if b.is_floating_point() else b for a, b in torch.load(OUT + "/judge.pt", map_location="cpu").items()})
    model.to(device)
    lines, clues, old = json.load(open(WORK + "/.cache/sentence_chance.json")), json.load(open(HERE + "/wrong_word_clues.json")), np.load(WORK + "/.cache/word_chance.npy")
    rows, at, now = [], 0, []
    for x in lines[:30] if TINY else lines:
        n = x["n"]
        rows.append(show(x["signs"], x["read"].split(), "", [not c["right"] for c in clues[at:at + n]], [], J))
        now.extend(old[at:at + n])
        at += n
    fits = [len(t.encode()) <= 1400 for t, _ in rows]
    assert all(fits), "a test line is too long"
    p = judge(model, rows, device)
    new, wrong, now = np.array([q for ps in p for q in ps]), np.array([w for _, places in rows for _, _, w in places], bool), np.array(now)
    odds = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4)))
    for name, v in (("current detector", now), ("judge", new), ("both together", (odds(now) + odds(new)) / 2)):
        m = v > np.quantile(v, 0.68)
        log(f"RESULT real readings, {name}: wrong word ranked above a right one {area(v, wrong):.1f}%; marking 32% of the words it catches {100 * (m & wrong).sum() / wrong.sum():.0f}% of the wrong ones")
    marks, rows = json.load(open(HERE + "/judge_test_marks.json")), []
    for x in marks:
        rows.append(show(x["signs"], x["read"].split(), x["english"], [0] * len(x["read"].split()), x["wrong"], J))
    p, table = judge(model, rows, device), []
    for x, ps, (_, places) in zip(marks, p, rows):
        for w, q, (_, k, bad) in zip(x["read"].split() + x["english"].split(), ps, places):
            core = re.sub(r"^\W+|\W+$", "", w)
            if k == 1 and core and core.lower() not in J.SMALL:
                table.append((x["k"], core, bad, q))
    v, bad = np.array([t[3] for t in table]), np.array([t[2] for t in table], bool)
    log(f"RESULT real English, {len(marks)} sentences, {len(table)} words with a meaning, {bad.sum()} wrong: wrong word ranked above a right one {area(v, bad):.1f}%")
    for cut in (0.2, 0.35, 0.5, 0.7):
        m = v > cut
        log(f"RESULT real English, marked above {100 * cut:.0f}%: catches {100 * (m & bad).sum() / bad.sum():.0f}% of the wrong words, {100 * (m & bad).sum() / max(1, m.sum()):.0f}% of the {m.sum()} marked words are really wrong")
    json.dump(dict(readings=new.tolist(), english=[[int(a), b, int(c), float(d)] for a, b, c, d in table], lines=p), open(OUT + "/test_answers.json", "w"), ensure_ascii=False)


STEPS = dict(readings=readings, examples=examples, train=train, test=test)
if __name__ == "__main__":
    asked = [a for a in sys.argv[1:] if a in STEPS]
    if asked:
        STEPS[asked[0]]()
    else:
        if not TINY:
            wait_for_the_card()
        for step in STEPS:                                                 # each step is a program of its own, so it frees the card at its end
            subprocess.run([sys.executable, "-u", os.path.abspath(__file__), step, *(["--tiny"] if TINY else [])], check=True)
        log("FINISHED")
