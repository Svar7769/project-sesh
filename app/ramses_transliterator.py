"""
Reading Late Egyptian hieroglyphs: sign codes -> transliteration.

One small transformer, trained from scratch on the Ramses transliteration corpus only.
Everything is in this file: data, network, training, reading and scoring.

    python ramses_transliterator.py train --seed 1            train one model (about 45 minutes on an RTX 3080 Ti)
    python ramses_transliterator.py score --model runs/seed_1/model.pt --part val
    python ramses_transliterator.py score --model runs/seed_1/model.pt --part test
    python ramses_transliterator.py read  --model runs/seed_1/model.pt "M17 Z7 I9 D21 Aa1 Y1"

Needs Python 3.10+, numpy, PyTorch and an NVIDIA graphics card.

Data: Ramses transliteration corpus V. 2019-09-01, University of Liege / Projet Ramses,
CC BY-NC-SA 4.0, https://zenodo.org/records/4954597 (Rosmorduc 2020). It is downloaded if it is missing.

The recipe
  1. Repeated number signs are counted:  V20 V20 V20 -> V20 x3.
  2. Warm-up, 8 rounds: a quarter of the signs is hidden and the encoder guesses them from both sides.
  3. Training, 100 rounds: the decoder writes the transliteration letter by letter. At the same time
     the encoder marks where each word ends, 5% of the signs are hidden, and some neighbouring
     lines are joined into longer ones.
  4. The model after the last round is kept. Validation is only watched, never used to choose.
  5. Reading: beam search with 8 beams.
"""
import argparse, hashlib, json, math, os, random, sys, time, urllib.request, zipfile
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DATA_URL = "https://zenodo.org/records/4954597/files/ramses-trl_2021_05_29.zip?download=1"
DATA_MD5 = "46a29429e1298c23c613d22b81ff0a06"

PAD, START, END, UNKNOWN = 0, 1, 2, 3
MAX_LENGTH = 256                                          # longest line the network can hold
NUMBER_SIGNS = {"Z1", "V20", "V1", "M12", "D50", "I8"}    # 1, 10, 100, 1,000, 10,000, 100,000

CONFIG = dict(
    size=384, layers=4, heads=6, dropout=0.25,            # the network, 17 million numbers
    learning_rate=5e-4, weight_decay=0.01, batch=64, long_batch=24, clip=1.0,
    warmup_rounds=8, warmup_hidden=0.25,                  # guessing hidden signs
    rounds=100, lines_per_round=66000, max_train_length=250,
    hidden=0.05, joined_lines=0.04, label_smoothing=0.1, word_end_weight=0.5,
    beams=8, split_over=120, split_size=80,               # lines over 120 signs are read in parts of about 80
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ data
def open_data(path):
    if not os.path.exists(path):
        print("downloading the Ramses corpus ...", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    with open(path, "rb") as f:
        if hashlib.md5(f.read()).hexdigest() != DATA_MD5:
            sys.exit(f"{path} is not the file these results were made with")
    archive = zipfile.ZipFile(path)
    return lambda name: archive.read("ramses-trl/data/" + name).decode("utf-8").splitlines()


def word_ends(line):
    """'M17 Z7 _ I9 _' -> [1, 2, 2]: 2 = a word ends after this sign, 1 = the word goes on"""
    ends = []
    for sign in line.split():
        if sign != "_":
            ends.append(1)
        elif ends:
            ends[-1] = 2
    return ends


def count_numbers(signs, ends=None):
    """V20 V20 V20 -> V20 x3"""
    out, out_ends, i = [], [], 0
    while i < len(signs):
        j = i + 1
        while signs[i] in NUMBER_SIGNS and j < len(signs) and signs[j] == signs[i]:
            j += 1
        out.append(signs[i])
        if j - i > 1:
            out.append(f"x{j - i}")
            out_ends.append(1)
        out_ends.append(ends[j - 1] if ends else 1)
        i = j
    return out, out_ends


def load_training(read):
    """list of (signs, transliteration, word ends)"""
    lines = []
    for signs, text, separated in zip(read("src-train.txt"), read("tgt-train.txt"), read("src-sep-train.txt")):
        signs, ends = signs.split(), word_ends(separated)
        assert len(signs) == len(ends)
        lines.append((*count_numbers(signs, ends), "".join(text.split()).strip("_")))
    return [(signs, text, ends) for signs, ends, text in lines]


def load_part(read, part):
    """validation or test: signs, and the correct answers as they stand in the file"""
    return ([count_numbers(line.split())[0] for line in read(f"src-{part}.txt")],
            ["".join(line.split()) for line in read(f"tgt-{part}.txt")])


class Vocabulary:
    def __init__(self, signs, letters):
        self.signs, self.letters = signs, letters
        self.sign_id = {s: i + 4 for i, s in enumerate(signs)}
        self.letter_id = {c: i + 4 for i, c in enumerate(letters)}

    @classmethod
    def from_lines(cls, lines):
        """signs seen only once are treated as unknown, so the model learns what to do with strange signs"""
        count = Counter(s for signs, _, _ in lines for s in signs)
        return cls(sorted(s for s, n in count.items() if n > 1), sorted({c for _, text, _ in lines for c in text}))

    def encode_signs(self, signs):
        return [self.sign_id.get(s, UNKNOWN) for s in signs][:MAX_LENGTH]

    def encode_text(self, text):
        return [START] + [self.letter_id.get(c, UNKNOWN) for c in text][:MAX_LENGTH - 2] + [END]

    def decode_text(self, ids):
        text = ""
        for i in ids:
            if i == END:
                break
            if i >= 4:
                text += self.letters[i - 4]
        return text


def pad(lists):
    longest = max(map(len, lists))
    return torch.tensor([x + [PAD] * (longest - len(x)) for x in lists], device=DEVICE)


# ------------------------------------------------------------------ network
class Transliterator(nn.Module):
    """The encoder reads all the signs. The decoder writes one letter at a time."""
    def __init__(self, n_signs, n_letters, size, layers, heads, dropout):
        super().__init__()
        self.sign_embedding = nn.Embedding(n_signs, size)
        self.letter_embedding = nn.Embedding(n_letters, size)
        self.sign_position = nn.Embedding(MAX_LENGTH, size)
        self.letter_position = nn.Embedding(MAX_LENGTH, size)
        self.drop = nn.Dropout(dropout)
        options = dict(d_model=size, nhead=heads, dim_feedforward=4 * size, dropout=dropout,
                       activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**options), layers,
                                             norm=nn.LayerNorm(size), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**options), layers, norm=nn.LayerNorm(size))
        self.output = nn.Linear(size, n_letters)

    def read(self, signs):
        place = torch.arange(signs.shape[1], device=signs.device)
        x = self.drop(self.sign_embedding(signs) + self.sign_position(place))
        return self.encoder(x, src_key_padding_mask=signs == PAD)

    def write(self, memory, signs, letters):
        n = letters.shape[1]
        place = torch.arange(n, device=letters.device)
        later = torch.ones(n, n, dtype=torch.bool, device=letters.device).triu(1)      # hide later letters
        x = self.drop(self.letter_embedding(letters) + self.letter_position(place))
        x = self.decoder(x, memory, tgt_mask=later, memory_key_padding_mask=signs == PAD)
        return self.output(x)


def new_model(vocabulary, c):
    return Transliterator(len(vocabulary.signs) + 4, len(vocabulary.letters) + 4,
                          c["size"], c["layers"], c["heads"], c["dropout"]).to(DEVICE)


def fast():
    return torch.autocast(DEVICE, dtype=torch.bfloat16)


# ------------------------------------------------------------------ training
def make_batches(lines, rng, c):
    """lines of similar length go together; long lines go in smaller groups"""
    groups, block = [], c["batch"] * 50
    for i in range(0, len(lines), block):
        part, j = sorted(lines[i:i + block], key=lambda r: len(r[1])), 0
        while j < len(part):
            group = part[j:j + c["batch"]]
            longest = max(len(group[-1][1]), max(len(r[0]) for r in group))
            n = c["batch"] if longest < 130 else c["long_batch"]
            groups.append(part[j:j + n])
            j += n
    rng.shuffle(groups)
    return groups


def step(loss, parameters, optimizer, learning_rate, clip):
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(parameters, clip)
    optimizer.step()


def guess_hidden_signs(model, vocabulary, lines, rng, c, log):
    """warm-up: hide signs and let the encoder guess them from both sides"""
    guess = nn.Linear(c["size"], len(vocabulary.signs) + 4).to(DEVICE)
    parameters = list(model.parameters()) + list(guess.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=c["learning_rate"], weight_decay=c["weight_decay"])
    total, k = c["warmup_rounds"] * math.ceil(c["lines_per_round"] / c["batch"]), 0
    for _ in range(c["warmup_rounds"]):
        model.train()
        groups, summed = make_batches(rng.sample(lines, c["lines_per_round"]), rng, c), 0
        for group in groups:
            k += 1
            signs = pad([vocabulary.encode_signs(r[0]) for r in group])
            hidden = (torch.rand(signs.shape, device=DEVICE) < c["warmup_hidden"]) & (signs != PAD) & (signs != UNKNOWN)
            if not hidden.any():
                continue
            with fast():
                guesses = guess(model.read(torch.where(hidden, UNKNOWN, signs)))
            loss = F.cross_entropy(guesses.float()[hidden], signs[hidden])
            step(loss, parameters, optimizer, c["learning_rate"] * max(1e-4, min(k / 500, 1 - k / (total * 1.1))), c["clip"])
            summed += loss.detach()
    log(f"warm-up done, hidden-sign loss {float(summed) / len(groups):.2f}")


def join_lines(lines, chosen, rng, c):
    """some lines are replaced by 2 to 6 neighbouring lines joined into one"""
    for _ in range(int(c["joined_lines"] * len(chosen))):
        i = rng.randrange(len(lines) - 6)
        some = lines[i:i + rng.randint(2, 6)]
        signs, text, ends = [s for r in some for s in r[0]], "_".join(r[1] for r in some), [e for r in some for e in r[2]]
        if len(signs) <= 235 and len(text) <= 250:
            chosen[rng.randrange(len(chosen))] = (signs, text, ends)
    return chosen


def train(read, seed, folder, c):
    os.makedirs(folder, exist_ok=True)
    began, log_file = time.time(), open(folder + "/log.txt", "a", buffering=1, encoding="utf-8")

    def log(text):
        text = f"{time.strftime('%H:%M')}  [seed {seed}] {text}  ({(time.time() - began) / 60:.0f} min)"
        print(text, flush=True)
        log_file.write(text + "\n")

    lines = load_training(read)
    vocabulary = Vocabulary.from_lines(lines)
    lines = [r for r in lines if max(len(r[0]), len(r[1])) <= c["max_train_length"]]
    signs_val, gold_val = load_part(read, "val")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = new_model(vocabulary, c)
    log(f"starts: {len(lines)} lines, {sum(p.numel() for p in model.parameters()) / 1e6:.1f} million numbers, {c['rounds']} rounds")
    guess_hidden_signs(model, vocabulary, lines, rng, c, log)

    word_end = nn.Linear(c["size"], 1).to(DEVICE)
    parameters = list(model.parameters()) + list(word_end.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=c["learning_rate"], weight_decay=c["weight_decay"])
    total, k = c["rounds"] * math.ceil(c["lines_per_round"] / c["batch"]) * 1.05, 0
    for number in range(1, c["rounds"] + 1):
        model.train()
        groups, summed = make_batches(join_lines(lines, rng.sample(lines, c["lines_per_round"]), rng, c), rng, c), 0
        for group in groups:
            k += 1
            signs = pad([[UNKNOWN if rng.random() < c["hidden"] else s for s in vocabulary.encode_signs(r[0])] for r in group])
            letters = pad([vocabulary.encode_text(r[1]) for r in group])
            ends = pad([r[2] for r in group])
            with fast():
                memory = model.read(signs)
                guesses = model.write(memory, signs, letters[:, :-1])
                end_guesses = word_end(memory)
            loss = F.cross_entropy(guesses.float().reshape(-1, guesses.shape[-1]), letters[:, 1:].reshape(-1),
                                   ignore_index=PAD, label_smoothing=c["label_smoothing"])
            real = ends > 0
            loss = loss + c["word_end_weight"] * F.binary_cross_entropy_with_logits(
                end_guesses.float().squeeze(-1)[real], (ends[real] == 2).float())
            rate = min(k / 1000, 0.5 * (1 + math.cos(math.pi * min(1, k / total))))
            step(loss, parameters, optimizer, c["learning_rate"] * max(1e-4, rate), c["clip"])
            summed += loss.detach()
        if number % 5 == 0 or number == c["rounds"]:
            quick = score(transliterate(model, vocabulary, signs_val[:600], c, beams=1), gold_val[:600])
            log(f"round {number}/{c['rounds']}, loss {float(summed) / len(groups):.3f}, "
                f"600 validation lines: {quick['paper']:.3f}, perfect {quick['perfect']:.1f}%")

    torch.save(dict(model=model.state_dict(), signs=vocabulary.signs, letters=vocabulary.letters, config=c, seed=seed),
               folder + "/model.pt")
    answers = transliterate(model, vocabulary, signs_val, c)
    result = score(answers, gold_val)
    save_answers(folder, "val", answers, result)
    log("FINISHED, all validation lines: " + show(result))


# ------------------------------------------------------------------ reading
@torch.no_grad()
def beam_search(model, vocabulary, lines, beams):
    """keeps the best few answers alive at every letter and returns the best one for each line"""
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
        winner = (points / length.view(n, beams)).argsort(1, descending=True)[:, 0].tolist()
        letters = letters.tolist()
        for row, i in enumerate(part):
            out[i] = vocabulary.decode_text(letters[row * beams + winner[row]][1:])
    return [out[i] for i in range(len(lines))]


def transliterate(model, vocabulary, lines, c, beams=None):
    pieces, owner = [], []
    for i, signs in enumerate(lines):
        n = 1 if len(signs) <= c["split_over"] else max(2, round(len(signs) / c["split_size"]))
        for q in range(n):
            pieces.append(signs[len(signs) * q // n:len(signs) * (q + 1) // n])
            owner.append(i)
    out = [[] for _ in lines]
    for i, text in zip(owner, beam_search(model, vocabulary, pieces, beams or c["beams"])):
        out[i].append(text)
    return ["_".join(parts).strip("_") for parts in out]


# ------------------------------------------------------------------ scoring
def distance(a, b, swap):
    """letters to change to get from a to b; swap = the price of replacing one letter by another"""
    codes, index = np.array([ord(x) for x in b], dtype=int), np.arange(len(b) + 1)
    row = index.copy()
    for i, x in enumerate(a, 1):
        new = np.empty_like(row)
        new[0] = i
        new[1:] = np.minimum(row[1:] + 1, row[:-1] + np.where(codes == ord(x), 0, swap))
        row = np.minimum.accumulate(new - index) + index
    return int(row[-1])


def score(answers, gold):
    """paper:  as described in Rosmorduc 2020: a swap is 2 edits, mean over the sentences
       script: as in the published script: a swap is 1 edit, all mistakes divided by all symbols
       perfect: sentences without any mistake"""
    clean = [g.strip("_") for g in gold]
    right = sum(a == g for a, g in zip(answers, clean))
    return dict(paper=float(np.mean([distance(a, g, 2) / max(1, len(g)) for a, g in zip(answers, clean)])),
                script=sum(distance(a + "_", g, 1) for a, g in zip(answers, gold)) / sum(map(len, gold)),
                perfect=100 * right / len(gold), n_perfect=right, n=len(gold))


def show(s):
    return f"paper {s['paper']:.4f}, script {s['script']:.4f}, perfect {s['perfect']:.1f}% ({s['n_perfect']} of {s['n']})"


def save_answers(folder, part, answers, result):
    with open(f"{folder}/{part}_answers.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(answers) + "\n")
    with open(f"{folder}/{part}_result.json", "w") as f:
        json.dump(result, f, indent=1)


# ------------------------------------------------------------------ commands
def load_model(path):
    saved = torch.load(path, map_location=DEVICE)
    vocabulary = Vocabulary(saved["signs"], saved["letters"])
    model = new_model(vocabulary, saved["config"])
    model.load_state_dict(saved["model"])
    return model.eval(), vocabulary, saved["config"]


def main():
    p = argparse.ArgumentParser(description="Hieroglyph sign codes to transliteration (Ramses corpus)")
    p.add_argument("command", choices=["train", "score", "read"])
    p.add_argument("signs", nargs="?", help='for read: the sign codes, for example "M17 Z7 I9"')
    p.add_argument("--data", default="data/ramses.zip")
    p.add_argument("--seed", type=int, default=1, help="the random start")
    p.add_argument("--out", default="runs", help="folder for the trained models")
    p.add_argument("--model")
    p.add_argument("--part", choices=["val", "test"], default="val")
    a = p.parse_intermixed_args()
    if a.command == "train":
        return train(open_data(a.data), a.seed, f"{a.out}/seed_{a.seed}", CONFIG)
    if not a.model:
        sys.exit("give the model with --model")
    model, vocabulary, c = load_model(a.model)
    if a.command == "read":
        return print(transliterate(model, vocabulary, [count_numbers((a.signs or "").split())[0]], c)[0].replace("_", " "))
    signs, gold = load_part(open_data(a.data), a.part)
    answers = transliterate(model, vocabulary, signs, c)
    result = score(answers, gold)
    save_answers(os.path.dirname(os.path.abspath(a.model)), a.part, answers, result)
    print(a.part, show(result))


if __name__ == "__main__":
    main()
