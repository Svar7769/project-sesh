"""Pictures for the signs that the Noto font does not have, as a small second font (signs2.ttf).
Drawings: JSesh (S. Rosmorduc), most of them by S. J. P. Thomas. His terms allow web sites, databases and publications,
but not other hieroglyphic word processors: ask before this app is given to others."""
import collections, io, json, os, re, zipfile

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import SVGPath, parse_path
from fontTools.ttLib import TTFont

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.dirname(os.path.dirname(HERE)) + "/.cache/dictionary"


def main():
    keyboard = json.load(open(HERE + "/keyboard.json", encoding="utf-8"))
    have = TTFont(HERE + "/signs.ttf").getBestCmap()
    picture = {s: c for s, c in keyboard["picture"].items() if ord(c) in have}
    unicode_of = {}
    for line in open(STORE + "/Unikemet.txt", encoding="utf-8"):
        if line.startswith("U+") and "\tkEH_JSesh\t" in line:
            code, _, names = line.rstrip("\n").split("\t", 2)
            for n in names.split():
                unicode_of.setdefault(n, int(code[2:], 16))
    archive = zipfile.ZipFile(STORE + "/jsesh.zip")
    drawing = {n.split("/")[-1][:-4]: n for n in archive.namelist() if n.endswith(".svg")}
    signs = {s for g in keyboard["groups"] for s in g["signs"]} | set(keyboard["about"])
    texts = json.load(open(HERE + "/texts.json", encoding="utf-8"))["known"]
    signs |= {s for line in texts for s in line.split()} | {s for t in json.load(open(HERE + "/autotest.json", encoding="utf-8")) for s in t["signs"]}
    glyphs, widths, cmap, private, missing = {".notdef": TTGlyphPen(None).glyph()}, {".notdef": (500, 0)}, {}, 0xE000, []
    for s in sorted(signs - set(picture)):
        name = s if s in drawing else re.sub(r"[A-Z]$", lambda m: m[0].lower(), s)
        point = unicode_of.get(s) or unicode_of.get(name)
        if point in have:
            picture[s] = chr(point)
            continue
        try:
            path, box = RecordingPen(), BoundsPen(None)
            source = archive.read(drawing[name])
            try:
                SVGPath.fromstring(source).draw(path)
            except NotImplementedError:                                            # broken paths inside: draw the ones that can be read
                path = RecordingPen()
                for d in re.findall(rb'<path[^>]*?\sd="([^"]+)"', source, re.S):
                    try:
                        one = RecordingPen()
                        parse_path(d.decode(), one)
                        path.value += one.value
                    except (NotImplementedError, ValueError):
                        pass
            path.replay(box)
            x0, y0, x1, y1 = box.bounds
        except (KeyError, NotImplementedError, TypeError):
            missing.append(s)
            continue
        scale = 1000 / 18 / (100 if max(x1 - x0, y1 - y0) > 100 else 1)            # a full sign is 18 units high, or 1800 in some files
        pen = TTGlyphPen(None)
        path.replay(TransformPen(Cu2QuPen(pen, 1.0, reverse_direction=False), (scale, 0, 0, -scale, 49 - x0 * scale, y1 * scale)))
        if not point or point in cmap:
            point, private = private, private + 1
        g = f"g{point:X}"
        glyphs[g], cmap[point] = pen.glyph(), g
        widths[g], picture[s] = (round((x1 - x0) * scale) + 98, 49), chr(point)
    font = FontBuilder(1000, isTTF=True)
    font.setupGlyphOrder(list(glyphs))
    font.setupCharacterMap(cmap)
    font.setupGlyf(glyphs)
    font.setupHorizontalMetrics({g: (w, font.font["glyf"][g].xMin if hasattr(font.font["glyf"][g], "xMin") else 0) for g, (w, _) in widths.items()})
    font.setupHorizontalHeader(ascent=1324, descent=-326)
    font.setupNameTable(dict(familyName="Signs2", styleName="Regular", copyright="Drawings from JSesh, S. J. P. Thomas and S. Rosmorduc"))
    font.setupOS2(sTypoAscender=1324, sTypoDescender=-326, usWinAscent=1500, usWinDescent=400)
    font.setupPost()
    font.save(HERE + "/signs2.ttf")
    keyboard["picture"] = picture
    json.dump(keyboard, open(HERE + "/keyboard.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("new pictures", len(cmap), "all signs with a picture", sum(s in picture for s in signs), "of", len(signs), "still without", missing)


if __name__ == "__main__":
    main()
