"""
Picker, step 2: a small network that chooses the best of the final model's 8 answers.

It reads the signs and one whole answer, and gives a score. The final model's own points are added.
Warm-up on AES and TLA lines (never on Ramses answers), then training on the practice lists of picker_lists.py.

    python picker.py            train one picker, then check it on validation
    python picker.py --tiny     two minutes, only to see that the code runs
"""
import json, math, multiprocessing, os, random, sys, time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import picker_lists as K
import ramses_transliterator as R
from ramses_transliterator import DEVICE, PAD, START, UNKNOWN, fast, pad

SEED = 1
CONFIG = dict(size=256, layers=3, heads=4, dropout=0.2,
              warmup_rounds=30, warmup_rate=5e-4, hidden_signs=0.25, hidden_letters=0.30,
              rounds=12, rate=3e-4, hidden=0.05, letters_per_batch=24000,
              closeness=0.5,                              # one more wrong letter makes an answer e^2 = 7 times less wanted
              kept_aside=0.05)                            # share of the lists used only to choose the best round


class Picker(nn.Module):
    def __init__(self, n_signs, n_letters, c):
        super().__init__()
        size = c["size"]
        self.sign_embedding, self.sign_position = nn.Embedding(n_signs, size), nn.Embedding(R.MAX_LENGTH, size)
        self.letter_embedding, self.letter_position = nn.Embedding(n_letters, size), nn.Embedding(R.MAX_LENGTH, size)
        self.drop = nn.Dropout(c["dropout"])
        options = dict(d_model=size, nhead=c["heads"], dim_feedforward=4 * size, dropout=c["dropout"],
                       activation="gelu", batch_first=True, norm_first=True)
        self.sign_reader = nn.TransformerEncoder(nn.TransformerEncoderLayer(**options), c["layers"],
                                                 norm=nn.LayerNorm(size), enable_nested_tensor=False)
        self.answer_reader = nn.TransformerDecoder(nn.TransformerDecoderLayer(**options), c["layers"], norm=nn.LayerNorm(size))
        self.guess_sign, self.guess_letter = nn.Linear(size, n_signs), nn.Linear(size, n_letters)      # warm-up only
        self.score = nn.Linear(size, 1)
        nn.init.zeros_(self.score.weight)                                     # starts at zero: same choice as today
        nn.init.zeros_(self.score.bias)
        self.weights = nn.Parameter(torch.tensor([10.0, 0.0]))                # model points per letter, and in total

    def read_signs(self, signs):
        place = torch.arange(signs.shape[1], device=signs.device)
        return self.sign_reader(self.drop(self.sign_embedding(signs) + self.sign_position(place)), src_key_padding_mask=signs == PAD)

    def read_answers(self, memory, signs, letters):
        """no mask over later letters: it sees the whole answer at once"""
        place = torch.arange(letters.shape[1], device=letters.device)
        x = self.drop(self.letter_embedding(letters) + self.letter_position(place))
        return self.answer_reader(x, memory, tgt_key_padding_mask=letters == PAD, memory_key_padding_mask=signs == PAD)

    def forward(self, signs, letters, points, lengths):
        """signs: lists x signs. letters: (lists x 8) x letters. points: lists x 8"""
        n = points.shape[1]
        with fast():
            memory = self.read_signs(signs).repeat_interleave(n, 0)
            x = self.read_answers(memory, signs.repeat_interleave(n, 0), letters)
        return self.score(x[:, 0].float()).view(-1, n) + self.from_model(points, lengths)

    def from_model(self, points, lengths):
        return self.weights[0] * points + self.weights[1] * points * lengths


# ------------------------------------------------------------------ data
def wrong_letters(row):
    return [R.distance(text, row["correct"], 1) for text, _ in row["answers"]]


def load_lists(files, cache):
    rows = [json.loads(line) for f in files for line in open(f, encoding="utf-8")]
    if os.path.exists(cache) and len(json.load(open(cache))) == len(rows):
        wrong = json.load(open(cache))
    else:
        with multiprocessing.get_context("fork").Pool(8) as pool:
            wrong = pool.map(wrong_letters, rows, chunksize=200)
        json.dump(wrong, open(cache, "w"))
    for row, w in zip(rows, wrong):
        row["wrong"] = w
    return rows


def other_lines(folder):
    """AES and TLA lines in Ramses spelling, for the warm-up; lines that are also in the Ramses validation or test are left out"""
    sys.path.insert(0, "..")
    from all_data import lines
    out = [(R.count_numbers(signs[1:])[0], text) for signs, text, _, _ in lines(folder, "../.cache/ramses.zip")]
    return [(s, t) for s, t in out if len(s) <= 200 and len(t) <= 240]


def groups_of(rows, rng, limit):
    """lists of similar length go together"""
    rows, groups, group, longest = sorted(rows, key=lambda r: (r["longest"], rng.random())), [], [], 0
    for row in rows:
        longest = max(longest, row["longest"])
        if group and (len(group) + 1) * K.BEAMS * longest > limit:
            groups.append(group)
            group, longest = [], row["longest"]
        group.append(row)
    groups.append(group)
    rng.shuffle(groups)
    return groups


def tensors(group, vocabulary, rng=None, hidden=0.0):
    signs = pad([[UNKNOWN if rng and rng.random() < hidden else s for s in vocabulary.encode_signs(r["signs"])] for r in group])
    letters = pad([vocabulary.encode_text(text) for r in group for text, _ in r["answers"]])
    points = torch.tensor([[p for _, p in r["answers"]] for r in group], device=DEVICE)
    lengths = torch.tensor([[len(text) + 1.0 for text, _ in r["answers"]] for r in group], device=DEVICE)
    return signs, letters, points, lengths


# ------------------------------------------------------------------ training
def warm_up(model, vocabulary, lines, c, rng, log):
    optimizer = torch.optim.AdamW(model.parameters(), lr=c["warmup_rate"], weight_decay=0.01)
    total, k = c["warmup_rounds"] * math.ceil(len(lines) / 64), 0
    for number in range(1, c["warmup_rounds"] + 1):
        model.train()
        summed, order = [0.0, 0.0], sorted(lines, key=lambda r: len(r[1]) + rng.random() * 6)
        groups = [order[i:i + 64] for i in range(0, len(order), 64)]
        rng.shuffle(groups)
        for group in groups:
            k += 1
            signs, letters = pad([vocabulary.encode_signs(s) for s, _ in group]), pad([vocabulary.encode_text(t) for _, t in group])
            no_sign = (torch.rand(signs.shape, device=DEVICE) < c["hidden_signs"]) & (signs > UNKNOWN)
            no_letter = (torch.rand(letters.shape, device=DEVICE) < c["hidden_letters"]) & (letters > UNKNOWN)
            if not no_sign.any() or not no_letter.any():
                continue
            seen = torch.where(no_sign, UNKNOWN, signs)
            with fast():
                memory = model.read_signs(seen)
                a = model.guess_sign(memory)
                b = model.guess_letter(model.read_answers(memory, signs, torch.where(no_letter, UNKNOWN, letters)))
            one, two = F.cross_entropy(a.float()[no_sign], signs[no_sign]), F.cross_entropy(b.float()[no_letter], letters[no_letter])
            R.step(one + two, model.parameters(), optimizer, c["warmup_rate"] * max(1e-4, min(k / 500, 0.5 * (1 + math.cos(math.pi * k / total)))), 1.0)
            summed = [summed[0] + one.detach(), summed[1] + two.detach()]
        if number % 10 == 0 or number == c["warmup_rounds"]:
            log(f"warm-up {number}/{c['warmup_rounds']}: guessing signs {float(summed[0]) / len(groups):.2f}, letters {float(summed[1]) / len(groups):.2f}")


@torch.no_grad()
def choose(model, vocabulary, rows, c, picker=True):
    """for every list, the place of the chosen answer"""
    model.eval()
    place = {}
    for group in groups_of(rows, random.Random(0), 2 * c["letters_per_batch"]):
        signs, letters, points, lengths = tensors(group, vocabulary)
        s = model(signs, letters, points, lengths) if picker else model.from_model(points, lengths)
        for row, i in zip(group, s.argmax(1).tolist()):
            place[id(row)] = i
    return [place[id(r)] for r in rows]


def report(rows, places):
    wrong = np.array([r["wrong"][i] for r, i in zip(rows, places)])
    return f"perfect {100 * (wrong == 0).mean():.1f}%, wrong letters per line {wrong.mean():.2f}", 100 * (wrong == 0).mean()


def train(rows, aside, model, vocabulary, c, rng, log, file):
    own = [model.weights]
    rest = [p for n, p in model.named_parameters() if n != "weights"]
    optimizer = torch.optim.AdamW([dict(params=rest, weight_decay=0.01), dict(params=own, weight_decay=0.0)], lr=c["rate"])
    first = report(aside, [0] * len(aside))
    log(f"{len(rows)} lists to learn from, {len(aside)} kept aside. Kept-aside lists with today's choice: {first[0]}; "
        f"best possible {100 * np.mean([min(r['wrong']) == 0 for r in aside]):.1f}%")
    total, k, best = c["rounds"] * len(groups_of(rows, random.Random(0), c["letters_per_batch"])), 0, -1.0
    for number in range(1, c["rounds"] + 1):
        model.train()
        groups, summed = groups_of(rows, rng, c["letters_per_batch"]), 0
        for group in groups:
            k += 1
            wrong = torch.tensor([r["wrong"] for r in group], device=DEVICE, dtype=torch.float)
            wanted = (-(wrong - wrong.min(1, keepdim=True).values) / c["closeness"]).softmax(1)
            s = model(*tensors(group, vocabulary, rng, c["hidden"]))
            loss = -(wanted * s.log_softmax(1)).sum(1).mean()
            rate = c["rate"] * max(1e-4, min(k / 500, 0.5 * (1 + math.cos(math.pi * min(1, k / total)))))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for g, times in zip(optimizer.param_groups, (1, 30)):
                g["lr"] = rate * times
            optimizer.step()
            summed += loss.detach()
        text, perfect = report(aside, choose(model, vocabulary, aside, c))
        some = random.Random(1).sample(rows, min(3000, len(rows)))
        log(f"round {number}/{c['rounds']}, loss {float(summed) / len(groups):.3f}, kept-aside lists: {text}; "
            f"learned lists: {report(some, choose(model, vocabulary, some, c))[0].split(',')[0]}"
            + ("  saved" if perfect > best else ""))
        if perfect > best:
            best = perfect
            torch.save(dict(model=model.state_dict(), signs=vocabulary.signs, letters=vocabulary.letters, config=c, round=number), file)
    model.load_state_dict(torch.load(file)["model"])


# ------------------------------------------------------------------ validation
def validation_lists(out):
    file = out + "/validation_lists.jsonl"
    signs, gold = R.load_part(R.open_data("../.cache/ramses.zip"), "val")
    if not os.path.exists(file):
        model, vocabulary, c = R.load_model("final_model/model.pt")
        short = [i for i, s in enumerate(signs) if len(s) <= K.LONGEST]
        with open(file, "w", encoding="utf-8") as f:
            for i, a in zip(short, K.best_answers(model, vocabulary, [signs[i] for i in short], K.BEAMS)):
                f.write(json.dumps(dict(line=i, signs=signs[i], correct=gold[i].strip("_"), answers=a), ensure_ascii=False) + "\n")
    rows = load_lists([file], out + "/validation_wrong.json")
    for r in rows:
        r["longest"] = max(len(t) for t, _ in r["answers"]) + 2
    today = open("final_model/val_answers.txt", encoding="utf-8").read().split("\n")[:-1]
    return rows, today, gold


def compare(name, new, old, gold, log):
    g = [x.strip("_") for x in gold]
    a, b = np.array([x == y for x, y in zip(new, g)], float), np.array([x == y for x, y in zip(old, g)], float)
    d = np.array([(R.distance(x, y, 2) - R.distance(z, y, 2)) / max(1, len(y)) for x, z, y in zip(new, old, g)])
    ix = np.random.default_rng(0).integers(0, len(g), (4000, len(g)))
    p, q = np.percentile(100 * (a - b)[ix].mean(1), [2.5, 97.5]), np.percentile(d[ix].mean(1), [2.5, 97.5])
    log(f"RESULT {name}: {R.show(R.score(new, gold))}; fixed {int(((a == 1) & (b == 0)).sum())}, broken {int(((a == 0) & (b == 1)).sum())}; "
        f"change in perfect lines {100 * (a - b).mean():+.1f} points ({p[0]:+.1f} to {p[1]:+.1f}), in score {d.mean():+.4f} ({q[0]:+.4f} to {q[1]:+.4f})")


def main(tiny):
    out, c = ("../.cache/picker_tiny2" if tiny else "picker"), dict(CONFIG)
    os.makedirs(out, exist_ok=True)
    began, log_file = time.time(), open(out + "/picker_log.txt", "a", buffering=1, encoding="utf-8")

    def log(text):
        text = f"{time.strftime('%H:%M')}  [picker] {text}  ({(time.time() - began) / 60:.0f} min)"
        print(text, flush=True)
        log_file.write(text + "\n")

    files = [f"picker/lists_part_{p + 1}.jsonl" for p in range(1 if tiny else K.PARTS)]
    if not all(map(os.path.exists, files)):
        log("ready, waiting for the last helper")
    while not all(map(os.path.exists, files)):
        time.sleep(10)
    rows = load_lists(files, out + "/wrong.json")
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    lines = other_lines("../.cache/aes_tla")
    if tiny:
        rows, lines = rows[:3000], lines[:2000]
        c.update(warmup_rounds=2, rounds=2)
    vocabulary = R.Vocabulary.from_lines([(r["signs"], r["correct"], None) for r in rows] + [(s, t, None) for s, t in lines])
    for r in rows:
        r["longest"] = max(len(t) for t, _ in r["answers"]) + 2
    rows = [r for r in rows if r["longest"] <= 250]
    keys = sorted({tuple(r["signs"]) for r in rows})
    random.Random(0).shuffle(keys)
    test_keys = set(keys[:int(c["kept_aside"] * len(keys))])
    aside, learn = [r for r in rows if tuple(r["signs"]) in test_keys], [r for r in rows if tuple(r["signs"]) not in test_keys]
    # lists where all 8 answers are equally good teach nothing
    learn = [r for r in learn if min(r["wrong"]) != max(r["wrong"])]

    model = Picker(len(vocabulary.signs) + 4, len(vocabulary.letters) + 4, c).to(DEVICE)
    log(f"starts: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} million numbers, warm-up on {len(lines)} AES and TLA lines")
    warm_up(model, vocabulary, lines, c, rng, log)
    train(learn, aside, model, vocabulary, c, rng, log, out + "/picker.pt")

    lists, today, gold = validation_lists(out)
    assert sum(today[r["line"]] == r["answers"][0][0] for r in lists) >= len(lists) - 5
    log(f"RESULT today: {R.show(R.score(today, gold))}; best possible with these 8 answers: "
        f"{100 * (sum(min(r['wrong']) == 0 for r in lists) + sum(today[i] == gold[i].strip('_') for i in set(range(len(gold))) - {r['line'] for r in lists})) / len(gold):.1f}% perfect")
    for name, on in (("with the picker", True), ("control, only the learned weights of the model points", False)):
        new = list(today)
        for r, i in zip(lists, choose(model, vocabulary, lists, c, on)):
            new[r["line"]] = r["answers"][i][0]
        compare(name, new, today, gold, log)
        if on:
            R.save_answers(out, "val_picked", new, R.score(new, gold))
    log(f"weights of the model points: {[round(x, 3) for x in model.weights.tolist()]}")
    log("FINISHED")


if __name__ == "__main__":
    main("--tiny" in sys.argv)
