"""Shows where a reading comes from. Every word is matched to its signs, and to what the database says about those signs."""
import math

MAX_SIGNS = 12


class Evidence:
    def __init__(self, spellings, meanings=None):
        """spellings: word -> {"D21-X1": how often}; meanings: word -> list of dictionary meanings"""
        self.spell, self.meanings = spellings, meanings or {}
        self.read_as = {}                                   # signs -> {word: how often}
        for w, c in spellings.items():
            for g, n in c.items():
                self.read_as.setdefault(g, {})[w] = n
        self.usual = {w: [set(g.split("-")) for g, _ in sorted(c.items(), key=lambda x: -x[1])[:12]] for w, c in spellings.items()}

    def fit(self, word, signs):
        """how well these signs suit this word"""
        n = self.spell.get(word, {}).get("-".join(signs), 0)
        if n:
            return 3 + 0.3 * math.log(n) + 0.4 * len(signs)
        s = set(signs)
        like = max((len(s & u) / len(s | u) for u in self.usual.get(word, ())), default=0.15)
        return 3 * like - 1

    def match(self, words, signs):
        """cuts the signs into one piece for each word, in order, in the way that suits best"""
        n, m = len(signs), len(words)
        best, back = [[-1e9] * (n + 1) for _ in range(m + 1)], [[0] * (n + 1) for _ in range(m + 1)]
        best[0][0] = 0
        for i, w in enumerate(words):
            for a in range(n + 1):
                if best[i][a] < -1e8:
                    continue
                if best[i][a] - 4 > best[i + 1][a]:             # a word that no sign explains
                    best[i + 1][a], back[i + 1][a] = best[i][a] - 4, a
                for b in range(a + 1, min(n, a + MAX_SIGNS) + 1):
                    v = best[i][a] + self.fit(w, signs[a:b])
                    if v > best[i + 1][b]:
                        best[i + 1][b], back[i + 1][b] = v, a
        if best[m][n] < -1e8:
            return [(0, 0)] * m
        pieces, b = [], n
        for i in range(m, 0, -1):
            pieces.append((back[i][b], b))
            b = back[i][b]
        return pieces[::-1]

    def about(self, word, signs):
        """seen: how often the database reads exactly these signs as this word; of: how often it has these signs at all"""
        read = self.read_as.get("-".join(signs), {})
        return dict(seen=read.get(word, 0), of=sum(read.values()), known=word in self.spell,
                    instead=[[w, n] for w, n in sorted(read.items(), key=lambda x: -x[1]) if w != word][:3])


def level(share, e):
    """good: the model is sure and the database usually reads these signs this way
    doubt: the word is unknown, or neither the model nor the database supports it
    check: everything in between"""
    supported = e["seen"] > 0 and e["seen"] / e["of"] >= 0.5
    if supported and share >= 0.9:
        return "good"
    if not e["known"] or (not supported and share < 0.9):
        return "doubt"
    return "check"
