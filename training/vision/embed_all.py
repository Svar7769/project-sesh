"""Turn every sign picture of all datasets into DINOv2 numbers, once, so that we can compare reference sets quickly.
Two ways to prepare a picture: "square" (as it is) and "tight" (cut to the sign first, so that flat signs get bigger)."""
import io, json, re, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageFilter, ImageOps
from transformers import Dinov2Model
from lookup import MODEL, MEAN, STD, device, log

def grey(raw):
    im = Image.open(io.BytesIO(raw)).convert("RGBA")
    back = Image.new("RGBA", im.size, "white"); back.alpha_composite(im)
    return back.convert("L")

def tight(im):
    """cut to the part that differs from the background"""
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(1)), float)
    d = np.abs(a - np.median(a)); on = d > max(12, .35 * np.percentile(d, 99.5))
    y, x = np.where(on.mean(1) > .02)[0], np.where(on.mean(0) > .02)[0]
    if len(x) < 4 or len(y) < 3:
        return im
    m = max(2, int(.06 * max(x[-1] - x[0], y[-1] - y[0])))
    return im.crop((max(0, x[0] - m), max(0, y[0] - m), min(im.width, x[-1] + m + 1), min(im.height, y[-1] + m + 1)))

def prepare(im, way):
    im = tight(im) if way == "tight" else im
    side = max(im.size); sq = Image.new("L", (side, side), int(np.median(np.asarray(im))))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return ImageOps.autocontrast(sq).resize((224, 224), Image.BICUBIC)

def tensor(im):
    return (torch.from_numpy(np.asarray(im.convert("RGB"), dtype="float32") / 255).permute(2, 0, 1) - MEAN) / STD

def pictures():
    """(set, sign, name, bytes)"""
    fix = {p.stem.upper(): p.stem for p in Path("refs").glob("*.png")}
    for p in sorted(Path("refs").glob("*.png")):
        yield "font", p.stem, p.name, p.read_bytes()
    for p in sorted(Path("data/Dataset/Manual/Preprocessed").glob("*/*.png")):
        c = fix.get(p.stem.split("_")[-1].upper())
        if c: yield "unas" + p.parent.name, c, p.name, p.read_bytes()
    z = zipfile.ZipFile("zip/stelae.zip")
    for n in sorted(z.namelist()):
        if "/dataset/" in n and n.lower().endswith(("png", "jpg", "jpeg")):
            c = fix.get(n.split("/")[-2].upper())
            if c: yield "stelae", c, n.split("/")[-1], z.read(n)
    z = zipfile.ZipFile("zip/mmm.zip")
    for n in sorted(z.namelist()):
        m = re.fullmatch(r"MMM/([A-Z]{3})/(\w+?)_\d+_(.+)\.png", n)
        c = m and fix.get(m[3].upper())
        if c: yield "mmm" + m[1], c, n.split("/")[-1], z.read(n)
    z = zipfile.ZipFile("zip/meh.zip")
    for page in json.loads(z.read("MEH/annotations.json")):
        im = Image.open(io.BytesIO(z.read("MEH/images/" + page["image_name"]))).convert("RGB")
        for l in page["lines"]:
            for h in l["hieroglyphs"]:
                c, b = fix.get(str(h["text"]).upper()), (h["x1"], h["y1"], h["x2"], h["y2"])
                if c and b[2] - b[0] > 5 and b[3] - b[1] > 5:
                    f = io.BytesIO(); im.crop(b).save(f, "PNG"); yield "meh_" + page["image_name"][:-4], c, "_".join(map(str, b)), f.getvalue()

if __name__ == "__main__":
    model = Dinov2Model.from_pretrained(MODEL).to(device).eval()
    items = list(pictures()); log(f"embed_all: {len(items)} pictures, 2 ways, with mirror")
    out = {}
    with ThreadPoolExecutor(12) as pool, torch.no_grad():
        for way in ("square", "tight"):
            A, B = [], []
            for i in range(0, len(items), 256):
                x = torch.stack(list(pool.map(lambda t: tensor(prepare(grey(t[3]), way)), items[i:i + 256]))).to(device)
                for keep, batch in ((A, x), (B, x.flip(3))):
                    with torch.autocast(device, dtype=torch.float16):
                        v = model(pixel_values=batch).last_hidden_state[:, 0]
                    keep.append(torch.nn.functional.normalize(v.float(), dim=1).half().cpu())
                if i // 256 % 20 == 0: log(f"embed_all {way}: {i + len(x)} of {len(items)}")
            out[way], out[way + "_turned"] = torch.cat(A), torch.cat(B)
    torch.save(dict(out, sets=[t[0] for t in items], codes=[t[1] for t in items], names=[t[2] for t in items]), "embedded.pt")
    log("embed_all done")
