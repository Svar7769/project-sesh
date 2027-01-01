"""M1: find the sign that looks most like a photo, with no training.
Every picture becomes a list of 384 numbers (DINOv2). Pictures that look alike get similar numbers.
    python lookup.py val      look at the results while we still change things
    python lookup.py test     only once, at the end"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import Dinov2Model

ROOT, MODEL = Path("sesh_signs"), "facebook/dinov2-small"
NO_MIRROR = {"D54", "D55"}                         # these two differ only in direction
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
MEAN, STD = (torch.tensor(x).view(3, 1, 1) for x in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))

def log(text):
    print(text, flush=True)
    with open("LIVE.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + text + "\n")

def load(path, mirror):
    img = ImageOps.autocontrast(Image.open(path).convert("L"))
    img = ImageOps.mirror(img) if mirror else img
    a = np.asarray(img.resize((224, 224)).convert("RGB"), dtype="float32") / 255
    return (torch.from_numpy(a).permute(2, 0, 1) - MEAN) / STD

@torch.no_grad()
def embed(model, paths, name, mirror=False):
    out = []
    for i in range(0, len(paths), 128):
        v = model(pixel_values=torch.stack([load(p, mirror) for p in paths[i:i + 128]]).to(device)).last_hidden_state[:, 0]
        out.append(torch.nn.functional.normalize(v, dim=1).cpu())
    log(f"{name}: {len(paths)} pictures read")
    return torch.cat(out)

def best_per_sign(sim, codes):
    """for every photo the best score of each sign"""
    names = sorted(set(codes)); at = {c: j for j, c in enumerate(names)}
    best = torch.full((len(sim), len(names)), -2.0)
    best.scatter_reduce_(1, torch.tensor([at[c] for c in codes]).expand(len(sim), -1), sim, "amax")
    return names, best

def measures(tops, truth, photo):
    """tops: the 5 best signs of every photo; photo: the signs that have training photos"""
    hit1, hit5 = np.array([t[0] == c for t, c in zip(tops, truth)]), np.array([c in t for t, c in zip(tops, truth)])
    each = {c: [i for i, x in enumerate(truth) if x == c] for c in set(truth)}
    seen = np.array([c in photo for c in truth])
    pct = lambda x: round(100 * float(np.mean(x)), 1) if len(x) else None
    return dict(photos=len(truth), signs=len(each), top1=pct(hit1), top5=pct(hit5), top1_per_sign=pct([hit1[i].mean() for i in each.values()]),
                top5_per_sign=pct([hit5[i].mean() for i in each.values()]), top5_with_photos=pct(hit5[seen]), n_with_photos=int(seen.sum()),
                top5_font_only_signs=pct(hit5[~seen]), n_font_only_signs=int((~seen).sum()))

if __name__ == "__main__":
    split = sys.argv[1]
    model = Dinov2Model.from_pretrained(MODEL).to(device).eval()
    refs = sorted(p for p in (ROOT / "train").glob("*/*.png") if "_aug" not in p.stem)
    codes, font = [p.parent.name for p in refs], torch.tensor([p.stem.startswith("font_") for p in refs])
    photos = sorted((ROOT / split).glob("*/*.png")); truth = [p.parent.name for p in photos]
    photo = {c for c, f in zip(codes, font) if not f}
    log(f"M1 on {split}: {len(photos)} photos, {len(refs)} references, device {device}")
    R = embed(model, refs, "references")
    plain, turned = embed(model, photos, split) @ R.T, embed(model, photos, split + " mirrored", True) @ R.T
    turned[:, torch.tensor([c in NO_MIRROR for c in codes])] = -2.0
    sim = torch.maximum(plain, turned)
    result, tops = dict(split=split, model=MODEL, device=device, size=224, no_mirror=sorted(NO_MIRROR)), {}
    for name, keep in (("font only", font), ("font + photos", torch.ones(len(refs), dtype=bool))):
        names, best = best_per_sign(sim[:, keep], [c for c, k in zip(codes, keep.tolist()) if k])
        tops[name] = [[names[j] for j in row] for row in best.topk(5).indices.tolist()]
        result[name] = measures(tops[name], truth, photo)
    common = [c for c, _ in sorted(((c, sum(x == c and not f for x, f in zip(codes, font.tolist()))) for c in photo), key=lambda x: -x[1])[:5]]
    result["always the 5 most common signs"] = measures([common] * len(truth), truth, photo) | dict(signs_used=common)
    if split == "test":
        probe = {Path(r["path"]).name for r in csv.DictReader(open(ROOT / "probe50.csv"))}
        pick = [i for i, p in enumerate(photos) if p.name in probe]
        result["probe50"] = {n: measures([t[i] for i in pick], [truth[i] for i in pick], photo) for n, t in tops.items()}
    for n in ("font only", "font + photos", "always the 5 most common signs"):
        log(f"RESULT {split}, {n}: top 1 {result[n]['top1']}%  top 5 {result[n]['top5']}%")
    Path("results").mkdir(exist_ok=True)
    json.dump(dict(result, photos=[dict(path=str(p), truth=t, **{n: x[i] for n, x in tops.items()}) for i, (p, t) in enumerate(zip(photos, truth))]),
              open(f"results/m1_{split}.json", "w"), indent=1)
