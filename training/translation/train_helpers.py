"""Four helper reading models. Each one learns from three quarters of the training TEXTS and then reads the quarter it never saw.
Their wrong readings are real mistakes with the right answer beside them, for a later step where the reading model practises on them.
Same recipe as train_main.py. Dev lines and test files are never used for this, except one score per helper at the end.
Start: python train_helpers.py   (waits until the English training has finished and the graphics card is free; can be started again)"""
import collections, contextlib, json, math, os, random, subprocess, sys, time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE, HERE + "/helpers"]
import night_tools as N
import ramses_transliterator as R

TINY = "--tiny" in sys.argv
SEED = 1
HELPERS = 4
C = dict(R.CONFIG, size=512, layers=6, heads=8, dropout=0.3, lines_per_round=74144, tune_rounds=10, tune_lines=36888, tune_rate=1e-4)
if TINY:
    C.update(warmup_rounds=1, rounds=1, lines_per_round=192, tune_rounds=1, tune_lines=128, size=64, layers=2, heads=4)
    R.DEVICE = N.DEV = sys.modules["better_model1"].DEV = "cpu"
    R.fast = N.amp = contextlib.nullcontext                                # the short trial runs on the processor
OUT = HERE + "/helper_models" + ("_tiny" if TINY else "")
os.makedirs(OUT, exist_ok=True)
BEGAN = time.time()


def log(text):
    text = f"{time.strftime('%H:%M')}  [helper models] {text}  ({(time.time() - BEGAN) / 60:.0f} min)"
    print(text, flush=True)
    for path in (OUT + "/training_log.txt", os.path.dirname(HERE) + "/LIVE.log"):
        open(path, "a", encoding="utf-8").write(text + "\n")


class CountingVocabulary(R.Vocabulary):
    """counts repeated number signs before it looks the signs up"""
    def encode_signs(self, signs):
        return super().encode_signs(R.count_numbers(list(signs))[0])


def round_lines(data, rng, phase, n):
    """one round: (signs, text, word ends). The last sign of each word carries a mark, which is taken off here."""
    out = []
    for signs, text in N.epoch_lines(data, {"balance", "long"}, rng, phase, n):
        ends = [2 if s.endswith("|") else 1 for s in signs]
        signs, ends = R.count_numbers([s.rstrip("|") for s in signs], ends)
        if max(len(signs), len(text)) <= C["max_train_length"]:
            out.append((signs, text, ends))
    return out


def split_training_lines():
    """the part (0 to 3) of every training line. Lines of one text stay together. Lines whose text is not named
    (Ramses, TLA) stay together in blocks of 50 neighbours."""
    lines = N.rows("model1_train", True)
    names = [r.text or f"block {r.src} {i // 50}" for i, r in enumerate(lines)]
    size, filled, part = collections.Counter(names), [0] * HELPERS, {}
    order = sorted(size)
    random.Random(0).shuffle(order)
    for name in sorted(order, key=lambda name: -size[name]):               # large texts first, always into the emptiest part
        part[name] = filled.index(min(filled))
        filled[part[name]] += size[name]
    return [part[name] for name in names]


class HelperData:
    """three quarters to learn from, one quarter to read"""
    label = False
    tag = staticmethod(lambda source: [])

    def __init__(self, helper, parts):
        lines = N.rows("model1_train", True)
        self.train = [r for r, p in zip(lines, parts) if p != helper]
        self.unseen = [(i, r) for i, (r, p) in enumerate(zip(lines, parts)) if p == helper]
        self.dev = N.rows("model1_dev")
        self.y = [r.translit for r in self.dev]


def wait_for_the_card():
    """starts only when the English training has ended and the graphics card has had 9 GB free for three minutes"""
    english, calm, said = HERE + "/english_dictionary/training_log.txt", 0, 0
    while calm < 3:
        used, total = map(int, subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                              capture_output=True, text=True, check=True).stdout.split("\n")[0].split(","))
        ended = "FINISHED" in open(english, encoding="utf-8").read() or time.time() - os.path.getmtime(english) > 2400
        calm = calm + 1 if ended and total - used > 9000 else 0
        if time.time() - said > 1800:
            said = time.time()
            log("waiting for the English training to finish")
        time.sleep(60)


def train_and_read(helper, parts):
    data = HelperData(helper, parts)
    name = f"helper {helper + 1}/{HELPERS}"
    vocabulary = CountingVocabulary.from_lines([(R.count_numbers([s for s in r.signs if s != "UNK"])[0], r.translit, None) for r in data.train])
    encode = lambda signs: R.Vocabulary.encode_signs(vocabulary, signs)                 # lines from round_lines are counted already
    data.vocab = vocabulary
    for r in data.train:
        r.words = [w[:-1] + [w[-1] + "|"] for w in r.words]
    torch.manual_seed(SEED + helper)
    rng = random.Random(SEED + helper)
    model = R.new_model(vocabulary, C)
    log(f"{name} starts: learns from {len(data.train)} lines, will read {len(data.unseen)} others, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} million numbers, "
        f"{C['warmup_rounds']} + {C['rounds']} + {C['tune_rounds']} rounds")

    # 1. warm-up: guess hidden signs
    guess = nn.Linear(C["size"], len(vocabulary.signs) + 4).to(R.DEVICE)
    parameters = [*model.parameters(), *guess.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=C["learning_rate"], weight_decay=C["weight_decay"])
    total, k = C["warmup_rounds"] * math.ceil(C["lines_per_round"] / C["batch"]), 0
    for _ in range(C["warmup_rounds"]):
        model.train()
        groups, summed = R.make_batches(round_lines(data, rng, 1, C["lines_per_round"]), rng, C), 0
        for group in groups:
            k += 1
            signs = R.pad([encode(r[0]) for r in group])
            hidden = (torch.rand(signs.shape, device=R.DEVICE) < C["warmup_hidden"]) & (signs != R.PAD) & (signs != R.UNKNOWN)
            if not hidden.any():
                continue
            with R.fast():
                guesses = guess(model.read(torch.where(hidden, R.UNKNOWN, signs)))
            loss = F.cross_entropy(guesses.float()[hidden], signs[hidden])
            R.step(loss, parameters, optimizer, C["learning_rate"] * max(1e-4, min(k / 500, 1 - k / (total * 1.1))), C["clip"])
            summed += loss.detach()
        log(f"{name}, warm-up, hidden-sign loss {float(summed) / len(groups):.2f}")

    # 2. everything, then 3. only the lines in TLA spelling
    word_end = nn.Linear(C["size"], 1).to(R.DEVICE)
    parameters = [*model.parameters(), *word_end.parameters()]
    some = random.Random(1).sample(range(len(data.dev)), 10 if TINY else 500)
    for phase, rounds, peak, n in ((1, C["rounds"], C["learning_rate"], C["lines_per_round"]), (2, C["tune_rounds"], C["tune_rate"], C["tune_lines"])):
        optimizer = torch.optim.AdamW(parameters, lr=peak, weight_decay=C["weight_decay"])
        total, k = rounds * math.ceil(n / C["batch"]) * 1.05, 0
        for number in range(1, rounds + 1):
            model.train()
            groups, summed = R.make_batches(round_lines(data, rng, phase, n), rng, C), 0
            for group in groups:
                k += 1
                signs = R.pad([[R.UNKNOWN if rng.random() < C["hidden"] else s for s in encode(r[0])] for r in group])
                letters, ends = R.pad([vocabulary.encode_text(r[1]) for r in group]), R.pad([r[2] for r in group])
                with R.fast():
                    memory = model.read(signs)
                    guesses, end_guesses = model.write(memory, signs, letters[:, :-1]), word_end(memory)
                loss = F.cross_entropy(guesses.float().reshape(-1, guesses.shape[-1]), letters[:, 1:].reshape(-1),
                                       ignore_index=R.PAD, label_smoothing=C["label_smoothing"])
                real = ends > 0
                loss = loss + C["word_end_weight"] * F.binary_cross_entropy_with_logits(end_guesses.float().squeeze(-1)[real], (ends[real] == 2).float())
                rate = min(k / (1000 if phase == 1 else 200), 0.5 * (1 + math.cos(math.pi * min(1, k / total))))
                R.step(loss, parameters, optimizer, peak * max(1e-4, rate), C["clip"])
                summed += loss.detach()
            if number <= 2 or number % 10 == 0 or number == rounds:
                log(f"{name}, part {phase}, round {number}/{rounds}, loss {float(summed) / len(groups):.3f}, {len(some)} dev lines: {N.fmt(N.evaluate([model], data, 1, ids=some)[0])}")
    torch.save(dict(model=model.state_dict(), signs=vocabulary.signs, letters=vocabulary.letters, config=C, seed=SEED + helper), f"{OUT}/helper_{helper + 1}.pt")
    result = N.evaluate([model], data, ids=some if TINY else None)[0]
    log(f"RESULT {name} on the dev lines: " + N.fmt(result))

    # read the lines this helper never saw, exactly as the dashboard reads (8 beams), and keep its two best answers
    known = {tuple(r.signs) for r in data.train}
    lines = [(i, r) for i, r in data.unseen if len(r.signs) <= 60 and "UNK" not in r.signs][:40 if TINY else None]
    rows, wrong = [], 0
    for at in range(0, len(lines), 3000):
        some_lines = lines[at:at + 3000]
        for (i, r), answers in zip(some_lines, N.beam([model], [r.signs for _, r in some_lines], vocabulary, 8, 2)):
            rows.append(dict(line=i, source=r.src, text=r.text, signs=r.signs, correct=r.translit, read=[t for t, _ in answers],
                             score=[s for _, s in answers], same_signs_in_training=tuple(r.signs) in known))
            wrong += answers[0][0] != r.translit
        log(f"{name} has read {len(rows)} of {len(lines)} unseen lines, {100 * wrong / len(rows):.0f}% of them have a mistake")
    path = f"{OUT}/mistakes_{helper + 1}.json"
    json.dump(rows, open(path + ".part", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(path + ".part", path)


def main():
    parts = split_training_lines()
    log("lines in each part: " + ", ".join(str(parts.count(h)) for h in range(HELPERS)))
    if not TINY:
        wait_for_the_card()
    for helper in range(1 if TINY else HELPERS):
        if os.path.exists(f"{OUT}/mistakes_{helper + 1}.json") and not TINY:
            log(f"helper {helper + 1}/{HELPERS} is done already")
            continue
        train_and_read(helper, parts)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log("FINISHED")


main()
