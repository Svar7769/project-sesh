"""
Picker, step 1: practice lists.

The training lines are split into 4 parts. A helper model learns from 3 parts and writes its 8 best answers for the
part it never saw. The picker will learn from these lists. The helpers are not used for anything else.

    python picker_lists.py            all 4 parts, continues where it stopped
    python picker_lists.py --tiny     one minute, only to see that the code runs
"""
import json, os, random, sys, time

import torch

import ramses_transliterator as R
from ramses_transliterator import DEVICE, END, MAX_LENGTH, PAD, START, UNKNOWN, fast, pad

PARTS, BEAMS, LONGEST = 4, 8, 120                         # longer lines are cut into pieces, so they are left out


@torch.no_grad()
def best_answers(model, vocabulary, lines, beams):
    """keeps the best few answers alive at every letter and returns all of them, best first, with their points"""
    model.eval()
    order, out, start = sorted(range(len(lines)), key=lambda i: len(lines[i])), {}, 0
    size = 256 if beams == 1 else 24
    while start < len(order):
        longest = len(lines[order[min(start + size, len(order)) - 1]])
        n_lines = size if longest < 60 else max(4, size // 3)
        part = order[start:start + n_lines]
        start += n_lines
        signs, n = pad([vocabulary.encode_signs(lines[i]) for i in part]), len(part)
        limit = (3 * (signs != PAD).sum(1) + 10).clamp(max=MAX_LENGTH - 1).repeat_interleave(beams)
        with fast():
            memory = model.read(signs).repeat_interleave(beams, 0)
        signs = signs.repeat_interleave(beams, 0)
        letters = torch.full((n * beams, 1), START, device=DEVICE)
        points = torch.full((n, beams), -1e9, device=DEVICE)
        points[:, 0] = 0
        done = torch.zeros(n * beams, dtype=torch.bool, device=DEVICE)
        length = torch.ones(n * beams, device=DEVICE)
        for position in range(1, MAX_LENGTH):
            with fast():
                logits = model.write(memory, signs, letters)[:, -1]
            chance = logits.float().softmax(-1).clamp_min(1e-9).log()
            n_letters = chance.shape[1]
            chance[:, [PAD, START, UNKNOWN]] = -1e9
            chance[done] = -1e9
            chance[done, PAD] = 0
            points, best = (points.view(-1, 1) + chance).view(n, -1).topk(beams, 1)
            origin = (best // n_letters + torch.arange(n, device=DEVICE)[:, None] * beams).view(-1)
            letter = (best % n_letters).view(-1)
            letters = torch.cat([letters[origin], letter[:, None]], 1)
            was_done = done[origin]
            length = length[origin] + (~was_done).float()
            done = was_done | (letter == END) | (position >= limit)
            if done.all():
                break
        final = points / length.view(n, beams)
        ranking, final = final.argsort(1, descending=True).tolist(), final.tolist()
        letters = letters.tolist()
        for row, i in enumerate(part):
            out[i] = [(vocabulary.decode_text(letters[row * beams + b][1:]).strip("_"), round(final[row][b], 5)) for b in ranking[row]]
    return [out[i] for i in range(len(lines))]


def part_of_each_line(read):
    """lines with the same signs always go into the same part, so no helper has seen the answer"""
    keys = [tuple(line.split()) for line in read("src-train.txt")]
    different = sorted(set(keys))
    random.Random(0).shuffle(different)
    part = {k: i % PARTS for i, k in enumerate(different)}
    return [part[k] for k in keys]


def main(tiny):
    out = "../.cache/picker_tiny" if tiny else "picker"
    os.makedirs(out, exist_ok=True)
    read = R.open_data("../.cache/ramses.zip")
    parts, lines_all = part_of_each_line(read), R.load_training(read)
    c = dict(R.CONFIG, rounds=50, lines_per_round=49000)     # as much practice as about 37 rounds with all the lines
    if tiny:
        c.update(rounds=1, warmup_rounds=1, lines_per_round=1280, beams=1)
    for p in range(1 if tiny else PARTS):
        file = f"{out}/lists_part_{p + 1}.jsonl"
        if os.path.exists(file):
            continue
        folder, began = f"{out}/helper_{p + 1}", time.time()

        def others(name):
            rows = read(name)
            return [r for r, q in zip(rows, parts) if q != p] if name.endswith("train.txt") else rows

        if not os.path.exists(folder + "/model.pt"):
            print(f"helper {p + 1}: learns from {sum(q != p for q in parts)} lines, will answer {sum(q == p for q in parts)}", flush=True)
            R.train(others, 11 + p, folder, c)
        model, vocabulary, _ = R.load_model(folder + "/model.pt")
        rows = [(i, *lines_all[i][:2]) for i, q in enumerate(parts) if q == p and 0 < len(lines_all[i][0]) <= LONGEST]
        rows = rows[:200] if tiny else rows
        lists = best_answers(model, vocabulary, [r[1] for r in rows], BEAMS)
        first = sum(a[0][0] == r[2] for a, r in zip(lists, rows))
        among = sum(any(x == r[2] for x, _ in a) for a, r in zip(lists, rows))
        with open(file + ".part", "w", encoding="utf-8") as f:
            for (i, signs, text), a in zip(rows, lists):
                f.write(json.dumps(dict(line=i, signs=signs, correct=text, answers=a), ensure_ascii=False) + "\n")
        os.rename(file + ".part", file)
        print(f"part {p + 1}: {len(rows)} lists, first answer right {100 * first / len(rows):.1f}%, right answer among the 8 "
              f"{100 * among / len(rows):.1f}%  ({(time.time() - began) / 60:.0f} min)", flush=True)
        del model
        torch.cuda.empty_cache()
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main("--tiny" in sys.argv)
