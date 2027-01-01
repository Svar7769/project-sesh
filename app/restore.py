"""Tools like in DeepMind's Ithaca, for hieroglyphs: which sign is missing, and from which period is this line?
Both only count our training lines (no network), so every answer can be traced back to real texts."""
import collections, json, math, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TIMES = ["Old Egyptian period", "Middle Egyptian period", "New Kingdom", "Late period"]
# which neighbours are compared, from loose to strict (-1 = the sign before the gap, 1 = the sign after it)
NEIGHBOURS = [(-1,), (1,), (-1, 1), (-2, -1), (1, 2), (-2, -1, 1), (-1, 1, 2), (-2, -1, 1, 2), (-3, -2, -1, 1), (-1, 1, 2, 3), (-3, -2, -1, 1, 2, 3)]
EDGE, GAP = 0, 1


class Restorer:
    def __init__(self, lines, trust=1.5):
        """lines: lists of signs"""
        names = sorted({s for line in lines for s in line})
        self.number, self.names, self.trust = {s: i + 2 for i, s in enumerate(names)}, ["", "?"] + names, trust
        flat = [EDGE] * 3
        for line in lines:
            flat += [self.number[s] for s in line] + [EDGE] * 3
        self.all = np.array(flat, dtype=np.int32)
        count = np.bincount(self.all, minlength=len(self.names)).astype(float)
        count[:2] = 0
        self.common = count / count.sum()

    def fill(self, signs, at, best=5):
        """the most likely signs for the gap at this place: [(sign, chance, how many texts have it between the same two signs)]"""
        line = [EDGE] * 3 + [self.number.get(s, GAP) for s in signs] + [EDGE] * 3
        at += 3
        chance, middle = self.common, np.arange(3, len(self.all) - 3)
        middle = middle[self.all[middle] > 1]
        same = {}
        for d in (-3, -2, -1, 1, 2, 3):
            same[d] = self.all[middle + d] == line[at + d] if line[at + d] != GAP else None
        both = None
        for group in NEIGHBOURS:
            if any(same[d] is None for d in group):
                continue
            fits = np.logical_and.reduce([same[d] for d in group])
            found = np.bincount(self.all[middle[fits]], minlength=len(self.names))
            if group == (-1, 1):
                both = found
            chance = (found + self.trust * chance) / (found.sum() + self.trust)
        order = np.argsort(-chance)[:best]
        return [(self.names[i], float(chance[i]), int(both[i]) if both is not None else 0) for i in order]


class Dater:
    """compares the signs of a line, and pairs of signs, with how common they are in each period"""
    def __init__(self, table):
        self.weights, self.start, self.cool = table["weights"], np.array(table["start"]), table["cool"]

    @staticmethod
    def parts(signs):
        s = [x for x in signs if x != "?"]
        return set(s) | {a + " " + b for a, b in zip(signs, signs[1:]) if "?" not in (a, b)}

    @classmethod
    def learn(cls, lines, times, smooth=0.5):
        count, total = collections.defaultdict(lambda: np.zeros(4)), np.zeros(4)
        for signs, t in zip(lines, times):
            total[t] += 1
            for p in cls.parts(signs):
                count[p][t] += 1
        weights = {p: np.round(np.log((c + smooth) / (total + 2 * smooth)) - np.log((c.sum() + smooth) / (total.sum() + 2 * smooth)), 2).tolist()
                   for p, c in count.items() if c.sum() >= 3}
        return dict(weights=weights, start=[0.0] * 4, cool=1.0)

    def points(self, signs):
        out = self.start.copy()
        for p in self.parts(signs):
            if p in self.weights:
                out += self.weights[p]
        return out

    def date(self, signs):
        """chances of the four periods, and the signs that speak most for the first one"""
        points = self.points(signs) / self.cool
        chance = np.exp(points - points.max())
        chance /= chance.sum()
        top = int(chance.argmax())
        why = sorted(((self.weights[p][top], p) for p in self.parts(signs) if p in self.weights), reverse=True)[:3]
        return chance.tolist(), [p.split() for w, p in why if w > 0.3]
