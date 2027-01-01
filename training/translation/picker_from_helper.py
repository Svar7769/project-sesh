"""Last picker test: helper 1 can already read and never saw part 1. It is turned into a picker and learns from the part 1 lists.
Checked on validation with the final model's 8 answers."""
import json, math, random, sys, time

import numpy as np
import torch
from torch import nn

import picker as P
import ramses_transliterator as R
from picker import choose, compare, groups_of, load_lists, report, tensors, validation_lists

TINY = "--tiny" in sys.argv
C = dict(P.CONFIG, rounds=8, letters_per_batch=12000, rate=3e-5, rate_new=3e-4, dropout=0.1)


class ReadingPicker(nn.Module):
    """the helper reads the signs and a whole answer; what it holds at the end of the answer, and on average, gives the score"""
    def __init__(self, helper, size):
        super().__init__()
        self.helper, self.score = helper, nn.Linear(2 * size, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        self.weights = nn.Parameter(torch.tensor([10.0, 0.0]))
        self.inside = None
        helper.decoder.register_forward_hook(lambda m, i, out: setattr(self, "inside", out))

    def from_model(self, points, lengths):
        return self.weights[0] * points + self.weights[1] * points * lengths

    def forward(self, signs, letters, points, lengths):
        n = points.shape[1]
        with R.fast():
            memory = self.helper.read(signs).repeat_interleave(n, 0)
            self.helper.write(memory, signs.repeat_interleave(n, 0), letters)
        x, real = self.inside.float(), (letters != R.PAD)
        last = x[torch.arange(len(x), device=x.device), real.sum(1) - 1]
        mean = (x * real[..., None]).sum(1) / real.sum(1, keepdim=True)
        return self.score(torch.cat([last, mean], 1)).view(-1, n) + self.from_model(points, lengths)


def main():
    began, file = time.time(), "../.cache/picker_from_helper.pt"

    def log(text):
        text = f"{time.strftime('%H:%M')}  [picker 2] {text}  ({(time.time() - began) / 60:.0f} min)"
        print(text, flush=True)
        open("picker/picker_log.txt", "a", encoding="utf-8").write(text + "\n")

    rows = load_lists(["picker/lists_part_1.jsonl"], "picker/wrong_part_1.json")
    for r in rows:
        r["longest"] = max(len(t) for t, _ in r["answers"]) + 2
    rows = [r for r in rows if r["longest"] <= 250]
    keys = sorted({tuple(r["signs"]) for r in rows})
    random.Random(0).shuffle(keys)
    test_keys = set(keys[:int(0.1 * len(keys))])
    aside, learn = [r for r in rows if tuple(r["signs"]) in test_keys], [r for r in rows if tuple(r["signs"]) not in test_keys and min(r["wrong"]) != max(r["wrong"])]
    if TINY:
        aside, learn, C["rounds"] = aside[:200], learn[:600], 1
    torch.manual_seed(1)
    rng = random.Random(1)
    helper, vocabulary, c = R.load_model("picker/helper_1/model.pt")
    for m in helper.modules():
        if isinstance(m, nn.Dropout):
            m.p = C["dropout"]
        if isinstance(m, nn.MultiheadAttention):
            m.dropout = C["dropout"]
    model = ReadingPicker(helper, c["size"]).to(R.DEVICE)
    new, old = [*model.score.parameters()], [*helper.parameters()]
    optimizer = torch.optim.AdamW([dict(params=old, times=1), dict(params=new, times=C["rate_new"] / C["rate"]),
                                   dict(params=[model.weights], times=300, weight_decay=0.0)], lr=C["rate"], weight_decay=0.01)
    log(f"starts from helper 1: {len(learn)} lists to learn from, {len(aside)} kept aside. Today's choice there: {report(aside, [0] * len(aside))[0]}; "
        f"best possible {100 * np.mean([min(r['wrong']) == 0 for r in aside]):.1f}%")
    total, k, best = C["rounds"] * len(groups_of(learn, random.Random(0), C["letters_per_batch"])), 0, -1.0
    few = random.Random(1).sample(learn, min(1500, len(learn)))
    for number in range(1, C["rounds"] + 1):
        model.train()
        groups, summed = groups_of(learn, rng, C["letters_per_batch"]), 0
        for group in groups:
            k += 1
            wrong = torch.tensor([r["wrong"] for r in group], device=R.DEVICE, dtype=torch.float)
            wanted = (-(wrong - wrong.min(1, keepdim=True).values) / C["closeness"]).softmax(1)
            loss = -(wanted * model(*tensors(group, vocabulary, rng, C["hidden"])).log_softmax(1)).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(old + new, 1.0)
            for g in optimizer.param_groups:
                g["lr"] = C["rate"] * g["times"] * max(1e-4, min(k / 300, 0.5 * (1 + math.cos(math.pi * min(1, k / total)))))
            optimizer.step()
            summed += loss.detach()
        text, perfect = report(aside, choose(model, vocabulary, aside, C))
        log(f"round {number}/{C['rounds']}, loss {float(summed) / len(groups):.3f}, kept-aside lists: {text}; learned lists: "
            f"{report(few, choose(model, vocabulary, few, C))[0].split(',')[0]} (today {report(few, [0] * len(few))[1]:.1f}%){'  saved' if perfect > best else ''}")
        if perfect > best:
            best = perfect
            torch.save(model.state_dict(), file)
    model.load_state_dict(torch.load(file))
    lists, today, gold = validation_lists("picker")
    log(f"RESULT today: {R.show(R.score(today, gold))}")
    for name, on in (("picker from helper 1", True), ("control, only the weights of the model points", False)):
        answers = list(today)
        for r, i in zip(lists, choose(model, vocabulary, lists, C, on)):
            answers[r["line"]] = r["answers"][i][0]
        compare(name, answers, today, gold, log)
    log("FINISHED")


main()
