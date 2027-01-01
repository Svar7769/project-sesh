"""Reads the signs on a photo. Finder draws a box around every sign, Namer says which sign is in a box.
Trained with sesh_vision/find_signs.py and train_signs.py. The photo stays on this computer."""
import base64, functools, io, json, os, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("SESH_MODELS", HERE)
dev = "cuda" if torch.cuda.is_available() else "cpu"
MEAN, STD, GOAL = .449, .226, 48                                     # GOAL: signs are shown to the finder about this big, in pixels
NO_MIRROR = {"D54", "D55"}                                           # these two differ only in direction

class Finder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import ResNetConfig, ResNetModel
        self.body = ResNetModel(ResNetConfig(embedding_size=64, hidden_sizes=[64, 128, 256, 512], depths=[3, 4, 6, 3], layer_type="basic"))
        C = torch.nn.Conv2d; block = lambda a, b: torch.nn.Sequential(C(a, b, 3, 1, 1, bias=False), torch.nn.GroupNorm(16, b), torch.nn.SiLU())
        self.side = torch.nn.ModuleList([C(d, 128, 1) for d in (64, 128, 256, 512)]); self.mix = torch.nn.ModuleList([block(128, 128) for _ in range(3)])
        self.out = torch.nn.Sequential(block(128, 128), block(128, 128), C(128, 5, 1)); torch.nn.init.constant_(self.out[-1].bias[0], -4.)
    def forward(self, x):
        h = self.body(x, output_hidden_states=True).hidden_states[-4:]
        y = self.side[3](h[3])
        for k in (2, 1, 0): y = self.mix[k](self.side[k](h[k]) + F.interpolate(y, size=h[k].shape[-2:], mode="bilinear", align_corners=False))
        return self.out(y)                                                            # one answer for every 4 x 4 pixels

def prepare(im):
    a = torch.from_numpy(np.asarray(im.convert("L"), dtype="float32").copy())[None, None].to(dev) / 255
    lo, hi = torch.quantile(a.flatten()[:: max(1, a.numel() // 200000)], torch.tensor([.01, .99], device=dev)); return ((a - lo) / (hi - lo + 1e-3)).clamp(0, 1)
norm = lambda a: ((a - MEAN) / STD).expand(-1, 3, -1, -1)

def overlap(a, b):
    w = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0); i = w[..., 0] * w[..., 1]
    A = lambda t: (t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1]); return i / (A(a)[:, None] + A(b)[None] - i + 1e-6), i / torch.minimum(A(a)[:, None], A(b)[None]).clamp(min=1e-6)

@torch.no_grad()
def one_pass(net, a, scale, low):
    H, W = a.shape[-2:]; h, w = max(64, round(H * scale)), max(64, round(W * scale)); x = F.interpolate(a, size=(h, w), mode="bilinear", antialias=scale < 1, align_corners=False)
    x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="replicate"); big = torch.zeros(5, x.shape[2] // 4, x.shape[3] // 4, device=dev); T, step = 1024, 896
    for y in range(0, max(1, x.shape[2] - 128), step):                                # big photos in pieces
        for z in range(0, max(1, x.shape[3] - 128), step):
            with torch.autocast(dev, dtype=torch.bfloat16): o = net(norm(x[:, :, y:y + T, z:z + T]))[0].float()
            o[0] = o[0].sigmoid(); m = 16 if y else 0; n = 16 if z else 0; big[:, y // 4 + m:y // 4 + o.shape[1], z // 4 + n:z // 4 + o.shape[2]] = o[:, m:, n:]
    p = big[0]; peak = (p == F.max_pool2d(p[None, None], 3, 1, 1)[0, 0]) & (p > low); yy, xx = peak.nonzero(as_tuple=True); s = p[yy, xx]
    bw, bh = big[1, yy, xx].clamp(0, 7).exp(), big[2, yy, xx].clamp(0, 7).exp(); cx, cy = (xx + big[3, yy, xx]) * 4, (yy + big[4, yy, xx]) * 4
    b = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) / torch.tensor([w / W, h / H] * 2, device=dev); k = s.argsort(descending=True)[:3000]; return b[k], s[k]

def thin(b, s, same=.45, inside=.8):
    keep = []; iou, part = overlap(b, b); gone = torch.zeros(len(b), dtype=torch.bool, device=b.device)
    for i in range(len(b)):
        if not gone[i]: keep.append(i); gone |= (iou[i] > same)
    return b[keep], s[keep]

def find(net, im, low=.45):
    """boxes in pixels of the photo. First rough looks at several sizes, to learn how big the signs are. Then one look at the right size.
    Only boxes that the model is sure of count there: many weak ones on rough stone used to win and gave a far too small size"""
    a = prepare(im); side = max(im.size); tries = []
    for goal in (350, 500, 700, 1000, 1400, 2000):
        b, s = one_pass(net, a, min(2., goal / side), .3); keep = s >= .45
        if keep.any(): tries.append(((s[keep] - .35).sum().item(), ((b[keep, 2] - b[keep, 0]) * (b[keep, 3] - b[keep, 1])).sqrt().median().item()))
    size = max(tries)[1] if tries else side / 8
    return thin(*one_pass(net, a, min(3., max(.1, GOAL / size), 4000 / side), low))

def ready(x):
    lo, hi = torch.quantile(x.flatten(1), .01, 1), torch.quantile(x.flatten(1), .99, 1)
    x = ((x - lo[:, None, None, None]) / (hi - lo + 1e-4)[:, None, None, None]).clamp(0, 1)
    return ((x - MEAN) / STD).expand(-1, 3, -1, -1)

class Namer(torch.nn.Module):
    """names the sign in one box"""
    def __init__(self, kind, signs):
        super().__init__(); self.kind = kind
        from transformers import Dinov2Config, Dinov2Model, ResNetConfig, ResNetModel
        self.body = (ResNetModel(ResNetConfig(embedding_size=64, hidden_sizes=[256, 512, 1024, 2048], depths=[3, 4, 6, 3], layer_type="bottleneck")) if kind == "resnet"
                     else Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, image_size=518, patch_size=14)))
        self.head = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(2048 if kind == "resnet" else 768, signs))
    def forward(self, x):
        if self.kind == "resnet": return self.head(self.body(x).pooler_output.flatten(1))
        h = self.body(pixel_values=x).last_hidden_state; return self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))


def square(im, size):
    side = max(im.size); sq = Image.new("L", (side, side), int(np.median(np.asarray(im))))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return torch.from_numpy(np.asarray(sq.resize((size, size), Image.BICUBIC)).copy())

class Vision:
    def __init__(self):
        f = torch.load(MODELS + "/finder.pt", map_location="cpu"); self.finder = Finder(); self.finder.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in f["net"].items()}); self.finder.to(dev).eval(); self.limit = f["limit"]
        s = torch.load(MODELS + "/signs_model.pt", map_location="cpu"); self.signs, self.size = s["signs"], s["size"]
        self.namer = Namer(s["kind"], len(self.signs)); self.namer.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in s["net"].items()}); self.namer.to(dev).eval()
        self.turns = torch.tensor([c not in NO_MIRROR for c in self.signs], device=dev).float(); self.photos = {}

    def to_cpu(self):
        """when other work fills the graphics card, go on without it. Slower, same answers"""
        global dev
        dev = "cpu"; self.finder.to(dev); self.namer.to(dev); self.turns = self.turns.to(dev); torch.cuda.empty_cache()

    def run(self, job, *a):
        try: return job(*a)
        except torch.cuda.OutOfMemoryError: pass
        self.to_cpu(); return job(*a)

    def take(self, data):
        im = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"); key = str(time.time_ns()); self.photos = dict(list(self.photos.items())[-3:]); self.photos[key] = im
        return dict(id=key, width=im.width, height=im.height)

    @torch.no_grad()
    def name(self, im, boxes, n=8):
        """for every box the most probable signs, best first"""
        out = []
        for i in range(0, len(boxes), 64):
            x = torch.stack([square(im.crop([int(round(v)) for v in b]).convert("L"), self.size) for b in boxes[i:i + 64]])[:, None].to(dev).float() / 255
            p = (self.namer(ready(x)).float().softmax(1) + self.namer(ready(x.flip(3))).float().softmax(1) * self.turns) / (1 + self.turns); v, k = p.topk(n, 1)
            out += [[[self.signs[j], round(q, 3)] for j, q in zip(a, b)] for a, b in zip(k.tolist(), v.tolist())]
        return out

    def find(self, key, region):
        """all signs inside one part of the photo, as boxes in pixels of the whole photo"""
        im = self.photos[key]; x0, y0, x1, y1 = [int(v) for v in region]; x0, y0, x1, y1 = max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1); part = im.crop((x0, y0, x1, y1))
        b, s = find(self.finder, part, self.limit); b = [[round(max(0, q[0]) + x0, 1), round(max(0, q[1]) + y0, 1), round(min(part.width, q[2]) + x0, 1), round(min(part.height, q[3]) + y0, 1)] for q in b.tolist()][:400]
        b = [q for q in b if q[2] - q[0] > 3 and q[3] - q[1] > 3]; return [dict(box=q, top=t) for q, t in zip(b, self.name(im, b))] if b else []

    @functools.lru_cache(maxsize=None)
    def glyph(self, code):
        """patch features of the printed sign, which looks left, and of its mirror image"""
        if not hasattr(self, "fonts"): self.fonts = [ImageFont.truetype(HERE + f, 200) for f in ("/signs.ttf", "/signs2.ttf")]; self.picture = json.load(open(HERE + "/keyboard.json"))["picture"]
        def draw(font, ch): im = Image.new("L", (700, 420), 0); ImageDraw.Draw(im).text((150, 60), ch, font=font, fill=255); return im
        ch = self.picture[code]; im = next((d for f in self.fonts for d in [draw(f, ch)] if d.getbbox() and d.tobytes() != draw(f, "\U0010FFFD").tobytes()), None)
        if im is None: return None
        im = ImageOps.invert(im.crop(im.getbbox())); return self.patches([im, ImageOps.mirror(im)])

    @torch.no_grad()
    def patches(self, ims):
        x = torch.stack([square(i, self.size) for i in ims])[:, None].to(dev).float() / 255
        h = self.namer.body(pixel_values=ready(x)).last_hidden_state[:, 1:].float(); return F.normalize(h, dim=-1)

    def look_left(self, im, signs):
        """True: the signs look left, so the line starts on the left. None: cannot tell. Compares the clearest signs with the printed sign and its mirror image"""
        if not hasattr(self, "sides"): self.sides = json.load(open(HERE + "/facing.json"))
        total = 0.
        for code, box in sorted([s for s in signs if s[0] in self.sides], key=lambda s: -self.sides[s[0]])[:8]:
            g = self.glyph(code)
            if g is None: continue
            g = g.to(dev); c = im.crop([int(round(q)) for q in box]).convert("L"); q = self.patches([c, ImageOps.mirror(c)])
            total += ((q * g).sum(-1).mean(1).sum() - (q * g.flip(0)).sum(-1).mean(1).sum()).item() / 2
        return None if abs(total) < .04 else total > 0

    def have(self, key, stored):
        """the photo is in memory, or comes back from your saved work"""
        if key not in self.photos:
            im = stored(key)
            if im is None: return False
            self.photos = dict(list(self.photos.items())[-3:]); self.photos[key] = im
        return True
