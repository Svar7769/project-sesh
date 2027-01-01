"""Find the signs on a photo: one box around every sign, without naming it.
    python find_signs.py 12000      learns from the MEH pages, 5 stone pages are kept out to check it
For every small square of the photo the model says: is the middle of a sign here, how big is it, and where exactly."""
import io, json, math, sys, time, zipfile
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from lookup import MEAN, STD, log

STONE = "26 27 37 54 57 58 59 62 63 66 69 image_1 77 image_2 84 image_3 89 94 95 image_7 130 131 image_8 338".split()
DEVP, CROP, GOAL = ["27", "63", "131", "image_2", "89"], 512, 48          # GOAL: signs are shown to the model about this big
dev = "cuda" if torch.cuda.is_available() else "cpu"

class Finder(torch.nn.Module):
    def __init__(self, ready=True):
        super().__init__()
        from transformers import ResNetConfig, ResNetModel
        name = "microsoft/resnet-34"
        self.body = ResNetModel.from_pretrained(name) if ready else ResNetModel(ResNetConfig(embedding_size=64, hidden_sizes=[64, 128, 256, 512], depths=[3, 4, 6, 3], layer_type="basic"))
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
norm = lambda a: ((a - MEAN.to(a.device).mean()) / STD.to(a.device).mean()).expand(-1, 3, -1, -1)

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

def find(net, im, low=.3):
    """boxes in pixels of the photo. First rough looks at several sizes, to learn how big the signs are. Then one look at the right size.
    Only boxes that the model is sure of count there: many weak ones on rough stone used to win and gave a far too small size"""
    a = prepare(im); side = max(im.size); tries = []
    for goal in (350, 500, 700, 1000, 1400, 2000):
        b, s = one_pass(net, a, min(2., goal / side), .3); keep = s >= .45
        if keep.any(): tries.append(((s[keep] - .35).sum().item(), ((b[keep, 2] - b[keep, 0]) * (b[keep, 3] - b[keep, 1])).sqrt().median().item()))
    size = max(tries)[1] if tries else side / 8
    return thin(*one_pass(net, a, min(3., max(.1, GOAL / size), 4000 / side), low))

def match(b, t):
    """how many boxes sit on a real sign (at least half shared), each sign only once"""
    if not len(b) or not len(t): return 0
    iou, _ = overlap(b, t); used, n = set(), 0
    for i in range(len(b)):
        v, j = iou[i].max(0) if not used else torch.where(torch.tensor([k in used for k in range(len(t))], device=iou.device), -1., iou[i]).max(0)
        if v >= .5: used.add(j.item()); n += 1
    return n

def pages():
    z = zipfile.ZipFile("zip/meh.zip"); out = []
    for p in json.loads(z.read("MEH/annotations.json")):
        im = Image.open(io.BytesIO(z.read("MEH/images/" + p["image_name"]))).convert("L"); b = np.array([[h["x1"], h["y1"], h["x2"], h["y2"]] for l in p["lines"] for h in l["hieroglyphs"]], float)
        b = b[(b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)]; out.append((p["image_name"][:-4], im, b))
    return out

if __name__ == "__main__":
    from train_signs import carve, noise
    STEPS, BATCH = int(sys.argv[1]), 8; rng = np.random.default_rng(0); torch.manual_seed(0)
    P = pages(); train = [p for p in P if p[0] not in DEVP]; w = np.array([(4. if n in STONE else 1.) * len(b) ** .3 for n, _, b in train]); w /= w.sum()
    net = Finder().to(dev); opt = torch.optim.AdamW([dict(params=net.body.parameters(), lr=1e-4), dict(params=[q for n, q in net.named_parameters() if not n.startswith("body")], lr=5e-4)], weight_decay=.02)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * (.5 + .5 * math.cos(math.pi * min(1, s / STEPS))) + .01)
    log(f"[finder] learning from {len(train)} pages, {sum(len(b) for _, _, b in train)} signs, {STEPS} steps")
    def sample(_):
        r = np.random.default_rng(rng_seed.pop()); n, im, b = train[r.choice(len(train), p=w)]; med = np.median(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
        s = np.exp(r.uniform(np.log(24), np.log(96))) / med; side = CROP / s; sx, sy = side * r.uniform(.87, 1.15), side * r.uniform(.87, 1.15); c = b[r.integers(len(b))]
        x0, y0 = (c[0] + c[2]) / 2 - r.uniform(.1, .9) * sx, (c[1] + c[3]) / 2 - r.uniform(.1, .9) * sy; fill = int(np.median(np.asarray(im)[::7, ::7]))
        cut = Image.new("L", (max(8, int(sx)), max(8, int(sy))), fill); cut.paste(im, (-int(x0), -int(y0))); a = np.asarray(cut.resize((CROP, CROP), Image.BILINEAR if s > .6 else Image.BOX), dtype="float32") / 255
        t = (b - [x0, y0, x0, y0]) * [CROP / sx, CROP / sy] * 2 if False else (b - np.array([x0, y0, x0, y0])) * np.array([CROP / sx, CROP / sy, CROP / sx, CROP / sy]); cx, cy = t[:, [0, 2]].mean(1), t[:, [1, 3]].mean(1); ok = (cx > 0) & (cx < CROP) & (cy > 0) & (cy < CROP); t = t[ok]
        if r.random() < .5: a = a[:, ::-1]; t = np.stack([CROP - t[:, 2], t[:, 1], CROP - t[:, 0], t[:, 3]], 1)
        G = CROP // 4; heat, reg, has = np.zeros((G, G), "float32"), np.zeros((4, G, G), "float32"), np.zeros((G, G), "float32"); g = np.arange(G) + .5
        for q in t:
            bw, bh, cx, cy = q[2] - q[0], q[3] - q[1], (q[0] + q[2]) / 8, (q[1] + q[3]) / 8; i, j = min(G - 1, int(cy)), min(G - 1, int(cx))
            e = np.exp(-((g - j - .5) / max(.6, bw / 4 * .14)) ** 2 / 2)[None] * np.exp(-((g - i - .5) / max(.6, bh / 4 * .14)) ** 2 / 2)[:, None]; heat = np.maximum(heat, e)
            for di in (0, 1, -1):
                for dj in (0, 1, -1):
                    u, v = i + di, j + dj
                    if 0 <= u < G and 0 <= v < G and (has[u, v] == 0 or (di == 0 and dj == 0)): has[u, v] = 1. if di == dj == 0 else .3; reg[:, u, v] = np.log(max(bw, 1)), np.log(max(bh, 1)), cx - v, cy - u
        return a.copy(), heat, reg, has, n not in STONE
    rng_seed = []; best, t0, run = -1, time.time(), 0.; dv = [(n, im, torch.tensor(b, dtype=torch.float32, device=dev)) for n, im, b in P if n in DEVP]; pool = ThreadPoolExecutor(10); nxt = None
    def load():
        rng_seed.extend(rng.integers(1 << 60, size=BATCH).tolist()); return [pool.submit(sample, 0) for _ in range(BATCH)]
    queue = [load() for _ in range(6)]
    for s in range(1, STEPS + 1):
        got = [f.result() for f in queue.pop(0)]; queue.append(load()); x, heat, reg, has = (torch.from_numpy(np.stack([g[k] for g in got])).to(dev) for k in range(4)); x = x[:, None]; drawn = torch.tensor([g[4] for g in got], device=dev)
        R = lambda lo, hi: torch.rand(BATCH, 1, 1, 1, device=dev) * (hi - lo) + lo
        with torch.no_grad():
            c = drawn & (torch.rand(BATCH, device=dev) < .75)
            if c.any(): x[c] = carve(x[c]).clamp(0, 1)
            lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True); x = (x - lo) / (hi - lo + 1e-3)
            if rng.random() < .3: k = int(rng.integers(200, 400)); x = F.interpolate(F.interpolate(x, size=k, mode="area"), size=CROP, mode="bilinear", align_corners=False)
            x = (x - .5) * R(.4, 1.1) + .5 + noise(BATCH, CROP, dev) * R(0, 1) ** 2 * .12 + R(-.3, .3) * torch.linspace(-1, 1, CROP, device=dev)[None, None, None] + R(-.3, .3) * torch.linspace(-1, 1, CROP, device=dev)[None, None, :, None]
            x = torch.where(R(0, 1) < .15, 1 - x, x).clamp(0, 1)
        net.train()
        with torch.autocast(dev, dtype=torch.bfloat16): o = net(norm(x))
        o = o.float(); p = o[:, 0].sigmoid().clamp(1e-4, 1 - 1e-4); pos = heat > .99
        l1 = -(torch.where(pos, (1 - p) ** 2 * p.log(), (1 - heat) ** 4 * p ** 2 * (1 - p).log())).sum() / pos.sum().clamp(min=1); d = (o[:, 1:] - reg).abs() * has[:, None]; l2 = (d[:, :2].sum() + .5 * d[:, 2:].sum()) / has.sum().clamp(min=1)
        loss = l1 + l2; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); plan.step(); run += loss.item()
        if s % 1000 == 0 or s == STEPS:
            net.eval(); F_ = [(find(net, im, .1), b) for _, im, b in dv]; rows = []
            for lim in (.2, .25, .3, .35, .4, .45, .5):
                hit = sum(match(b[sc > lim], t) for (b, sc), t in F_); got_, real = sum(int((sc > lim).sum()) for (_, sc), _ in F_), sum(len(t) for _, t in F_); pr, rc = hit / max(1, got_), hit / real; rows.append((2 * pr * rc / max(1e-6, pr + rc), lim, pr, rc))
            f1, lim, pr, rc = max(rows); new = f1 > best
            if new: best = f1; torch.save(dict(net={k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, limit=lim, step=s, dev=dict(found=rc, right=pr)), "finder.pt")
            log(f"[finder] step {s} of {STEPS}, loss {run / 1000 if s % 1000 == 0 else 0:.2f} | 5 other stones: finds {100 * rc:.1f}% of the signs, {100 * pr:.1f}% of its boxes are right (limit {lim}){' | saved' if new else ''} | {(time.time() - t0) / 60:.1f} min"); run = 0.
