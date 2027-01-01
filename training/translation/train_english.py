"""English with the dictionary: every content word comes with its meanings, so the model can choose instead of guess.
Same data and start as the current English model (night2); the only new thing is the list of meanings in the input.
  part 1: one round over all lines, to learn how to use the meanings (start: night1)
  part 2: seven rounds over the lines translated by scholars; the best round on the dev lines is kept, as before"""
import json, os, random, re, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE + "/app", HERE, os.path.dirname(HERE), HERE + "/helpers"]
import experiments as X
from reader import table

TINY = "--tiny" in sys.argv
OUT = HERE + "/english_dictionary" + ("_tiny" if TINY else "")
os.makedirs(OUT, exist_ok=True)
X.MAXB, BEGAN = 768, time.time()
M = json.load(open(HERE + "/app/meanings.json", encoding="utf-8"))


def log(text):
    text = f"{time.strftime('%H:%M')}  [English + dictionary] {text}  ({(time.time() - BEGAN) / 60:.0f} min)"
    print(text, flush=True)
    open(OUT + "/training_log.txt", "a", encoding="utf-8").write(text + "\n")


def meanings(word):
    """up to three meanings in a few words, the usual one first; nothing for grammar words"""
    out = []
    for number, _ in M["word"].get(word, []):
        form, english, german, kind = M["book"][number]
        text = english or german
        if text.startswith("["):
            continue
        text = "; ".join(p.strip() for p in re.sub(r"\s*[\(\[][^\)\]]*[\)\]]?", "", text).split(";")[:2] if p.strip())[:34].strip()
        if text and text not in out:
            out.append(text)
    return " / ".join(out[:3])


def with_dictionary(text):
    """'reading < line before # similar line = its English' -> the same + ' | word: meanings | word: meanings'"""
    reading, seen = re.split(r" [<#] ", text)[0], []
    for w in reading.split():
        if not w.startswith("=") and w not in seen and meanings(w):
            seen.append(w)
    for w in seen:
        more = f" | {w}: {meanings(w)}"
        if len((text + more).encode()) >= X.MAXB:
            break
        text += more
    return text


def train(name, start, rows, rounds, rate, dev, keep_best):
    rows = [r for r in rows if X.size(r) <= X.MAXB]
    torch.manual_seed(0)
    rng, model = random.Random(0), X.load(start)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    plan = [X.batches(rows, rng)[:15 if TINY else None] for _ in range(rounds)]
    total, k, best, told = sum(map(len, plan)), 0, -1, time.time()
    warm = min(300, total // 10) or 1
    log(f"{name} starts: {len(rows)} lines, {rounds} round(s), {total} steps")
    for number, groups in enumerate(plan, 1):
        summed = 0
        for i, g in enumerate(groups, 1):
            k += 1
            for q in optimizer.param_groups:
                q["lr"] = rate * min(k / warm, (total - k) / max(1, total - warm))
            summed += X.step(model, optimizer, g)
            if time.time() - told > 150:
                told = time.time()
                log(f"{name} round {number}/{rounds}, {100 * k / total:.0f}% done, loss {float(summed) / i:.3f}")
        bleu, chrf = X.score(X.translate(model, [a for a, _ in dev]), [b for _, b in dev])
        saved = not keep_best or chrf > best
        log(f"{name} round {number}/{rounds} finished, loss {float(summed) / len(groups):.3f}, dev lines: BLEU {bleu:.1f} chrF {chrf:.1f}{'  saved' if saved else ''}")
        if saved:
            best = chrf
            model.save_pretrained(f"{OUT}/{name}")
    del model, optimizer
    torch.cuda.empty_cache()


def main():
    tr, dv = table("model2_train"), table("model2_dev")
    key = lambda r: r["id"].split(":")[1]
    guesses = json.load(open(X.C + "/m1/night_guesses.json"))
    has = lambda r: r["source"].startswith("TLA") and guesses.get(key(r), "").strip() != ""
    guess = lambda rows: [dict(r, translit=guesses[key(r)]) if has(r) else r for r in rows]
    human, machine = [r for r in tr if r["translated_by"] == "human"], [r for r in tr if r["translated_by"] != "human"]
    if TINY:
        human, machine, dv = human[:300], machine[:300], dv[:40]
    near = X.Closest(tr)
    add = lambda rows: [(with_dictionary(a), b) for a, b in rows]
    plain = lambda rows: [(r["translit"], r["english"]) for r in rows]
    build = lambda rows: X.build(rows, ctx=True, near=near)
    H, D = build(human), build(dv)
    HG, MG = ([x for x, r in zip(build(guess(rows)), rows) if has(r)] for rows in (human, machine))
    log(f"input example: {with_dictionary(D[3][0])[:420]}")
    train("part1", X.C + "/night1", add(plain(human + machine) + H + HG + MG), 1, 1e-4, add(D), False)
    train("part2", OUT + "/part1", add(H + HG + plain(human)), 1 if TINY else 7, 5e-5, add(D), True)

    # the comparison, with 8 beams, as the dashboard uses it (similar line, no line before)
    check = json.load(open(HERE + "/english_check_new.json"))[:10 if TINY else None]
    ask = lambda texts, gold: X.build([dict(translit=t, text_id="typed", english=g) for t, g in zip(texts, gold)], near=near)
    sets = {"dev lines, correct reading": X.build(dv, near=near), "89 sentences, correct reading": ask([q["correct"] for q in check], [q["expert"] for q in check]),
            "89 sentences, our reading": ask([q["read_new"] for q in check], [q["expert"] for q in check])}
    answers = {}
    for label, path, change in (("current", X.C + "/night2", lambda r: r), ("dictionary", OUT + "/part2", add)):
        model = X.load(path)
        for name, rows in sets.items():
            answers[f"{name} | {label}"] = X.translate(model, [a for a, _ in change(rows)], beams=8)
            log("RESULT %s, %s: BLEU %.1f chrF %.1f" % (name, label, *X.score(answers[f"{name} | {label}"], [b for _, b in rows])))
        del model
        torch.cuda.empty_cache()
    json.dump(dict(answers, gold={n: [b for _, b in r] for n, r in sets.items()}), open(OUT + "/answers.json", "w"), ensure_ascii=False)
    log("FINISHED")


main()
