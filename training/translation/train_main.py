"""The main model (all periods, TLA spelling), retrained with the final Ramses recipe.
Same data, size and period balance as the current main model f_large1. New: number signs are counted, the encoder marks
where words end, 5% hidden signs, joined lines, 100 slow rounds, and the last round is kept (nothing is chosen on the dev lines)."""
import json, math, os, random, sys, time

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
C = dict(R.CONFIG, size=512, layers=6, heads=8, dropout=0.3, lines_per_round=74144, tune_rounds=10, tune_lines=36888, tune_rate=1e-4)
if TINY:
    C.update(warmup_rounds=1, rounds=2, lines_per_round=6400, tune_rounds=1, tune_lines=3200)
OUT = HERE + "/main_model" + ("_tiny" if TINY else "")
os.makedirs(OUT, exist_ok=True)
BEGAN = time.time()


def log(text):
    text = f"{time.strftime('%H:%M')}  [main model] {text}  ({(time.time() - BEGAN) / 60:.0f} min)"
    print(text, flush=True)
    open(OUT + "/training_log.txt", "a", encoding="utf-8").write(text + "\n")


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


class MainData:
    """training and dev lines; the plural fix of the current main model is kept"""
    label = False
    tag = staticmethod(lambda source: [])

    def __init__(self):
        self.train, self.dev = N.rows("model1_train", True), N.rows("model1_dev")
        self.y = [r.translit for r in self.dev]


def main():
    data = MainData()
    vocabulary = CountingVocabulary.from_lines([(R.count_numbers([s for s in r.signs if s != "UNK"])[0], r.translit, None) for r in data.train])
    encode = lambda signs: R.Vocabulary.encode_signs(vocabulary, signs)                 # lines from round_lines are counted already
    data.vocab = vocabulary
    for r in data.train:
        r.words = [w[:-1] + [w[-1] + "|"] for w in r.words]
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = R.new_model(vocabulary, C)
    log(f"starts: {len(data.train)} lines, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} million numbers, "
        f"{C['warmup_rounds']} + {C['rounds']} + {C['tune_rounds']} rounds. Checked on {len(data.dev)} dev lines at the end")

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
        log(f"warm-up, hidden-sign loss {float(summed) / len(groups):.2f}")

    # 2. everything, then 3. only the lines in TLA spelling
    word_end = nn.Linear(C["size"], 1).to(R.DEVICE)
    parameters = [*model.parameters(), *word_end.parameters()]
    some = random.Random(1).sample(range(len(data.dev)), 100 if TINY else 500)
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
            if number <= 2 or number % 5 == 0 or number == rounds:
                log(f"part {phase}, round {number}/{rounds}, loss {float(summed) / len(groups):.3f}, {len(some)} dev lines: {N.fmt(N.evaluate([model], data, 1, ids=some)[0])}")
        torch.save(dict(model=model.state_dict(), signs=vocabulary.signs, letters=vocabulary.letters, config=C, seed=SEED), OUT + ("/model.pt" if phase == 2 else "/before_tuning.pt"))

    # 4. all dev lines, next to the current main model
    result, new = N.evaluate([model], data)
    log("RESULT new:     " + N.fmt(result))
    data.vocab = R.Vocabulary.from_lines([([s for s in r.signs if s != "UNK"], r.translit, None) for r in data.train])
    old_model = R.new_model(data.vocab, dict(size=512, layers=6, heads=8, dropout=0.3))
    old_model.load_state_dict(torch.load(os.path.dirname(HERE) + "/.cache/m1/f_large1.pt", map_location=R.DEVICE))
    result_old, old = N.evaluate([old_model], data)
    log("RESULT current: " + N.fmt(result_old))
    good_new, good_old = np.array([a == g for a, g in zip(new, data.y)]), np.array([a == g for a, g in zip(old, data.y)])
    texts, inverse = np.unique([r.text for r in data.dev], return_inverse=True)            # lines of one text belong together
    change = np.bincount(inverse, good_new.astype(float) - good_old)
    size, draw = np.bincount(inverse), np.random.default_rng(0).integers(0, len(texts), (5000, len(texts)))
    low, high = np.percentile(100 * change[draw].sum(1) / size[draw].sum(1), [2.5, 97.5])
    log(f"RESULT perfect lines: {int((good_new & ~good_old).sum())} fixed, {int((good_old & ~good_new).sum())} broken, "
        f"change {100 * (good_new.mean() - good_old.mean()):+.1f} points (95% range {low:+.1f} to {high:+.1f}, {len(texts)} texts)")
    json.dump(dict(new=new, current=old, correct=data.y, scores=dict(new=result, current=result_old)), open(OUT + "/dev_answers.json", "w"), ensure_ascii=False)
    log("FINISHED")


main()
