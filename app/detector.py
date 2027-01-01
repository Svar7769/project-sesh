"""The detector: for every word of our reading, the chance that it was read wrong. It does not look at the English.
Its clues are how sure the reading model was and what the database knows about the word, its signs and its neighbours."""
import collections, difflib, json, math

import numpy as np
import torch

import ramses_transliterator as R

GOOD, DOUBT = 0.2, 0.6                                    # below: looks right; above: probably wrong


def level_of(chance):
    return "good" if chance < GOOD else "doubt" if chance >= DOUBT else "check"


class Detector:
    def __init__(self, path, evidence):
        d = json.load(open(path, encoding="utf-8"))
        self.nets = [[np.array(m) for m in net] for net in d["nets"]]
        self.mean, self.std, self.often = np.array(d["mean"]), np.array(d["std"]), d["often"]
        self.pairs, self.evidence = d["pairs"], evidence

    def clues(self, model, vocabulary, signs, answers):
        """answers: the 8 best readings of these signs, [(text, points)], best first"""
        best = answers[0][0]
        words = best.split()
        points = [p * (len(t) + 1) for t, p in answers]
        chance = [math.exp(p - max(points)) for p in points]
        share = [0.0] * len(words)
        for (t, _), c in zip(answers, chance):
            for b in difflib.SequenceMatcher(None, words, t.split(), False).get_matching_blocks():
                for i in range(b.size):
                    share[b.a + i] += c / sum(chance)
        with torch.no_grad(), R.fast():                   # how sure was the model of every letter?
            s, y = R.pad([vocabulary.encode_signs(signs)]), R.pad([vocabulary.encode_text(best)])
            p = model.write(model.read(s), s, y[:, :-1]).float().softmax(-1)[0]
        letter = p.gather(1, y[0, 1:, None]).squeeze(1).tolist()
        at, around, rows = 0, ["<"] + words + [">"], []
        log = lambda a, b: math.log1p(self.pairs.get(a + " " + b, 0))
        for i, (w, (a, b)) in enumerate(zip(words, self.evidence.match(words, signs))):
            own, piece = letter[at:at + len(w) + 1], signs[a:b]
            at += len(w) + 1
            e = self.evidence.about(w, piece)
            rows.append([share[i], min(own), float(np.mean(own)), own[-1], chance[1] if len(chance) > 1 else 0, float(np.exp(points[0] / len(best))),
                         math.log1p(e["seen"]), e["seen"] / e["of"] if e["of"] else -0.2, float(e["known"]), math.log1p(max([n for _, n in e["instead"]], default=0)),
                         math.log1p(self.often.get(w, 0)), log(around[i], w), log(w, around[i + 2]), len(w), len(piece), len(words), float("-" in w), float(w[0] == "=")])
        none = [1.0] * 6 + [0.0, 1.0, 1.0]
        return [r + (rows[i - 1][:9] if i else none) + (rows[i + 1][:9] if i + 1 < len(rows) else none) for i, r in enumerate(rows)]

    def chances(self, model, vocabulary, signs, answers):
        if not answers[0][0].split():
            return []
        x = (np.array(self.clues(model, vocabulary, signs, answers)) - self.mean) / self.std
        out = 0
        for w1, b1, w2, b2 in self.nets:
            h = x @ w1.T + b1
            h = h * 0.5 * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))
            out = out + 1 / (1 + np.exp(-(h @ w2.T + b2)[:, 0])) / len(self.nets)
        return [float(q) for q in out]
