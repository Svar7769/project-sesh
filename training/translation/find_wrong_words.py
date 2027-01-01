"""Input: our own reading of a line. Output: for every word, the chance that it is wrong. Nothing else.
Step "clues": the reading model reads the unseen lines once, and every word gets its clues and its label (right or wrong).
Step "learn": a small network learns from the clues. It is always scored on texts it has not seen (5 parts, split by text)."""
import collections, contextlib, difflib, json, math, os, random, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE + "/app", HERE, os.path.dirname(HERE), HERE + "/helpers"]


def log(text):
    text = f"{time.strftime('%H:%M')}  [find wrong words] {text}"
    print(text, flush=True)
    open(os.path.dirname(HERE) + "/LIVE.log", "a", encoding="utf-8").write(text + "\n")


def clues():
    torch.cuda.set_per_process_memory_fraction(0.105)                      # leave the card to the training
    import night_tools as N, picker_lists as K, ramses_transliterator as R
    from evidence import Evidence, level
    model, old, config = R.load_model(HERE + "/app/reading.pt")

    class Counting(R.Vocabulary):
        def encode_signs(self, x):
            return super().encode_signs(R.count_numbers(list(x))[0])

    vocabulary, evidence = Counting(old.signs, old.letters), Evidence(json.load(open(HERE + "/app/spellings.json")))
    pairs, often = collections.Counter(), collections.Counter()
    for r in N.rows("model1_train", True):
        w = ["<"] + r.translit.split() + [">"]
        pairs.update(zip(w, w[1:]))
        often.update(w)
    dev = [r for r in N.rows("model1_dev") if "UNK" not in r.signs and len(r.signs) <= 60]
    lists, rows = K.best_answers(model, vocabulary, [r.signs for r in dev], 8), []
    for r, a in zip(dev, lists):
        best = a[0][0]
        words = best.split()
        points = [p * (len(t) + 1) for t, p in a]
        chance = [math.exp(p - max(points)) for p in points]
        share = [0.0] * len(words)
        for (t, _), c in zip(a, chance):
            for b in difflib.SequenceMatcher(None, words, t.split(), False).get_matching_blocks():
                for i in range(b.size):
                    share[b.a + i] += c / sum(chance)
        right = [False] * len(words)
        for b in difflib.SequenceMatcher(None, r.translit.split(), words, False).get_matching_blocks():
            for i in range(b.size):
                right[b.b + i] = True
        with torch.no_grad(), R.fast():                                    # how sure was the model of every letter?
            s, y = R.pad([vocabulary.encode_signs(r.signs)]), R.pad([vocabulary.encode_text(best)])
            p = model.write(model.read(s), s, y[:, :-1]).float().softmax(-1)[0]
        letter = p.gather(1, y[0, 1:, None]).squeeze(1).tolist()
        at, around = 0, ["<"] + words + [">"]
        for i, (w, (x0, x1)) in enumerate(zip(words, evidence.match(words, r.signs))):
            own, piece = letter[at:at + len(w) + 1], r.signs[x0:x1]
            at += len(w) + 1
            e = evidence.about(w, piece)
            top = max([n for _, n in e["instead"]], default=0)
            rows.append(dict(text=r.text, word=w, right=right[i], level=level(share[i], e), clues=[
                share[i], min(own), float(np.mean(own)), own[-1], chance[1] if len(chance) > 1 else 0, float(np.exp(points[0] / len(best))),
                math.log1p(e["seen"]), e["seen"] / e["of"] if e["of"] else -0.2, float(e["known"]), math.log1p(top), math.log1p(often[w]),
                math.log1p(pairs[around[i], w]), math.log1p(pairs[w, around[i + 2]]), len(w), len(piece), len(words), float("-" in w), float(w[0] == "=")]))
    # the neighbours matter: one wrong word often breaks the next
    out, base = [], len(rows[0]["clues"])
    k = 0
    for a in lists:
        n = len(a[0][0].split())
        for i in range(n):
            for d in (-1, 1):
                rows[k + i].setdefault("near", []).extend(rows[k + i + d]["clues"][:9] if 0 <= i + d < n else [1.0] * 6 + [0.0, 1.0, 1.0])
        k += n
    json.dump(rows, open(HERE + "/wrong_word_clues.json", "w"), ensure_ascii=False)
    log(f"clues ready: {len(rows)} words from {len(dev)} unseen lines, {sum(not r['right'] for r in rows)} of them wrong")


def learn():
    torch.set_num_threads(4)
    rows = json.load(open(HERE + "/wrong_word_clues.json"))
    X = np.array([r["clues"] + r["near"] for r in rows], np.float32)
    y, texts = np.array([not r["right"] for r in rows], np.float32), np.array([r["text"] for r in rows])
    names = sorted(set(texts))
    random.Random(0).shuffle(names)
    fold = np.array([{t: i % 5 for i, t in enumerate(names)}[t] for t in texts])
    out = np.zeros(len(rows))
    for f in range(5):
        a, b = fold != f, fold == f
        mean, std = X[a].mean(0), X[a].std(0) + 1e-6
        A, B, t = (torch.tensor(v) for v in ((X[a] - mean) / std, (X[b] - mean) / std, y[a]))
        for seed in range(5):
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 48), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(48, 1))
            optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
            for _ in range(12):
                net.train()
                for i in torch.randperm(len(t)).split(128):
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(A[i]).squeeze(1), t[i])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            net.eval()
            with torch.no_grad():
                out[b] += torch.sigmoid(net(B).squeeze(1)).numpy() / 5
    rank = lambda v: (np.argsort(np.argsort(v)) + 1)
    area = lambda v: (rank(v + 1e-9 * np.random.default_rng(0).random(len(v)))[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum())
    levels = np.array([dict(good=0, check=1, doubt=2)[r["level"]] for r in rows])
    log(f"ranking a wrong word above a right one: today's labels {100 * area(levels):.1f}%, model's own doubt {100 * area(-X[:, 0]):.1f}%, new detector {100 * area(out):.1f}%")
    share = (levels > 0).mean()
    cut = np.quantile(out, 1 - share)
    for name, m in (("today's labels", levels > 0), ("new detector", out > cut)):
        log(f"RESULT {name}: marks {100 * m.mean():.0f}% of the words, catches {100 * y[m].sum() / y.sum():.0f}% of the wrong ones, {100 * y[m].mean():.0f}% of the marked words are really wrong")
    size, S = None, lambda v: np.bincount(np.unique(texts, return_inverse=True)[1], v)
    draw = np.random.default_rng(0).integers(0, len(names), (3000, len(names)))
    gain = 100 * (S(y * (out > cut)) - S(y * (levels > 0)))[draw].sum(1) / S(y)[draw].sum(1)
    log(f"RESULT difference in wrong words caught: {100 * (y[out > cut].sum() - y[levels > 0].sum()) / y.sum():+.1f} points (95% range {np.percentile(gain, 2.5):+.1f} to {np.percentile(gain, 97.5):+.1f})")
    for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        m = (out >= lo) & (out < hi)
        if m.any():
            log(f"  detector says {100 * lo:.0f}-{min(100, 100 * hi):.0f}% wrong: {m.sum()} words, really wrong {100 * y[m].mean():.0f}%")


{"clues": clues, "learn": learn}[sys.argv[1]]()
