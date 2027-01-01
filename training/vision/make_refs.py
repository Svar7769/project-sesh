import re, unicodedata
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path("refs")
OUT.mkdir(exist_ok=True)
font = ImageFont.truetype("f.ttf", 180)

def gardiner(ch):
    # "EGYPTIAN HIEROGLYPH A001" -> "A1"
    name = unicodedata.name(ch, "EGYPTIAN HIEROGLYPH V011D" if ch == "\U0001342F" else "")   # new in Unicode 15, unknown to older Python
    m = re.fullmatch(r"EGYPTIAN HIEROGLYPH ([A-Z]+?)(\d+)([A-Z]*)", name)
    if not m:
        return None
    letter, num, suffix = m.groups()
    return ("Aa" if letter == "AA" else letter) + str(int(num)) + suffix

count = 0
for cp in range(0x13000, 0x13430):
    ch = chr(cp)
    code = gardiner(ch)
    if code is None:
        continue
    x0, y0, x1, y1 = font.getbbox(ch)
    w, h = x1 - x0, y1 - y0
    side = int(max(w, h) * 1.2)   # square, so shapes are not stretched
    img = Image.new("L", (side, side), 255)
    pos = ((side - w) / 2 - x0, (side - h) / 2 - y0)
    ImageDraw.Draw(img).text(pos, ch, font=font, fill=0)
    img.resize((224, 224), Image.LANCZOS).convert("RGB").save(OUT / f"{code}.png")
    count += 1
print("saved", count, "reference signs")
