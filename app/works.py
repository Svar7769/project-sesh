"""My work: every photo or typed text is kept as one file in my_work/, on this computer only.
A work has lines. A line has its boxes or typed signs, the reading and the English."""
import glob, io, json, os, re, time
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PLACE = os.environ.get("SESH_DATA", HERE) + "/my_work"

def path(number, end):
    if not re.fullmatch(r"\d{6,25}", str(number)): raise ValueError("not a work number")
    return f"{PLACE}/{number}{end}"

def keep_photo(number, im):
    os.makedirs(PLACE, exist_ok=True); im.save(path(number, ".jpg"), quality=92); small = im.copy(); small.thumbnail((240, 240)); small.save(path(number, "_small.jpg"), quality=85)

def photo(number):
    p = path(number, ".jpg"); return Image.open(p).convert("RGB") if os.path.exists(p) else None

def save(work):
    os.makedirs(PLACE, exist_ok=True); work["saved"] = time.strftime("%Y-%m-%d %H:%M:%S"); p = path(work["id"], ".json")
    with open(p + ".new", "w", encoding="utf-8") as f: json.dump(work, f, ensure_ascii=False)
    os.replace(p + ".new", p); return dict(saved=work["saved"])

def load(number):
    with open(path(number, ".json"), encoding="utf-8") as f: return json.load(f)

def listed():
    """for the start page: name, how much is read, how much to check"""
    out = []
    for p in glob.glob(PLACE + "/*.json"):
        try: w = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError): continue
        read = [l["result"] for l in w["lines"] if l.get("result")]
        out.append(dict(id=w["id"], name=w["name"], photo=w["kind"] == "photo", lines=len(w["lines"]), read=len(read), saved=w.get("saved", ""), english=" ".join(r["english"] for r in read)[:400],
                        check=sum(c["level"] != "good" for r in read if r["source"] == "model" for c in r["cards"]), words=" ".join(r["translit"] for r in read)[:400], who=" ".join(n["who"] for r in read for n in r.get("names") or [])))
    return sorted(out, key=lambda w: w["saved"], reverse=True)

def remove(number):
    """nothing is really deleted: the files move to my_work/deleted"""
    os.makedirs(PLACE + "/deleted", exist_ok=True)
    for end in (".json", ".jpg", "_small.jpg"):
        if os.path.exists(path(number, end)): os.replace(path(number, end), f"{PLACE}/deleted/{number}{end}")
