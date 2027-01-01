import csv, random
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageOps

REFS = Path("refs")
UNAS = Path("data/Dataset/Manual/Preprocessed")    # one folder per wall photo
OUT = Path("sesh_signs")
COPIES = 13
SIZE = 150
TEST_PLATES, VAL_PLATES = 2, 1
NO_MIRROR = {"D54", "D55"}  # these two differ only in direction
random.seed(0); np.random.seed(0)

def square(img):
    img = ImageOps.grayscale(img)
    bg = int(np.median(np.asarray(img)))
    side = max(img.size)
    canvas = Image.new("L", (side, side), bg)
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.resize((SIZE, SIZE), Image.LANCZOS)

def augment(img, code):
    bg = int(np.median(np.asarray(img)))
    if code not in NO_MIRROR and random.random() < 0.5:
        img = ImageOps.mirror(img)
    img = img.rotate(random.uniform(-12, 12), resample=Image.BICUBIC, fillcolor=bg)
    low = random.randint(40, SIZE)                 # lower resolution
    img = img.resize((low, low)).resize((SIZE, SIZE), Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(random.uniform(0, 1.5)))
    a = np.asarray(img, dtype=float)
    a = (a - 128) * random.uniform(0.4, 1.0) + 128 # worn, low contrast
    a += np.random.normal(0, random.uniform(0, 20), a.shape)
    return Image.fromarray(a.clip(0, 255).astype("uint8"))

def save(img, split, code, name):
    folder = OUT / split / code                    # folder name = label
    folder.mkdir(parents=True, exist_ok=True)
    img.save(folder / f"{name}.png")

if OUT.exists():
    raise SystemExit(f"{OUT} already exists, rename or remove it first")

plates = sorted(p for p in UNAS.iterdir() if p.is_dir())
print("wall photos found:", [p.name for p in plates], flush=True)
random.shuffle(plates)
split_of = {}
for i, p in enumerate(plates):
    split_of[p.name] = ("test" if i < TEST_PLATES else
                        "val" if i < TEST_PLATES + VAL_PLATES else "train")
print("split:", split_of, flush=True)

known = {p.stem for p in REFS.glob("*.png")}
jobs = [("train", p.stem, f"font_{p.stem}", p) for p in sorted(REFS.glob("*.png"))]
skipped = Counter()
for plate in plates:
    for p in sorted(plate.glob("*.png")):
        code = p.stem.split("_")[-1]
        if code not in known:                      # includes UNKNOWN
            skipped[code] += 1
            continue
        jobs.append((split_of[plate.name], code, f"unas_{plate.name}_{p.stem}", p))

made, test = Counter(), []
for n, (split, code, name, path) in enumerate(jobs, 1):
    img = square(Image.open(path))
    save(img, split, code, name); made[split] += 1
    if split == "train":                           # only training is augmented
        for k in range(1, COPIES):
            save(augment(img, code), split, code, f"{name}_aug{k}"); made[split] += 1
    if split == "test":
        test.append((code, str(OUT / split / code / f"{name}.png")))
    if n % 500 == 0:
        print(f"{n}/{len(jobs)} source images done", flush=True)

random.shuffle(test)                               # 50 crops, all different signs
probe = list({code: path for code, path in test}.items())[:50]
with open(OUT / "probe50.csv", "w", newline="") as f:
    csv.writer(f).writerows([("code", "path"), *probe])

print("images:", dict(made))
print("skipped labels:", dict(skipped))
print("probe crops:", len(probe))
