"""Teach a model to name one boxed sign.   python train_signs.py dino|resnet
Learns from: stelae photos, 7 Unas walls, drawings, and the font drawn as if it was carved in stone.
Kept out: STN, 5 MEH stones and wall 21 (to choose the best step), BAH and the museum photos (final tests)."""
import json, math, sys, time
import numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from embed_all import pictures, grey
from lookup import MEAN, STD, log
from PIL import Image

DEVP = ["meh_" + k for k in ("27", "63", "131", "image_2", "89")]
KIND, SIZE, BATCH, STEPS = sys.argv[1], 168, 128, int(sys.argv[2]) if len(sys.argv) > 2 else 7000
torch.manual_seed(0); rng = np.random.default_rng(0); dev = "cuda"
TRAIN = {"font", "stelae", "mmmABD", "mmmBIO", "mmmDEN", "mmmMED", "mmmSPL", "mmmSTH", "mmmUNC"} | {"unas" + k for k in "3 9 20 22 23 39 41".split()}
DRAWN = {"font", "mmmABD", "mmmBIO", "mmmDEN", "mmmMED", "mmmSPL", "mmmSTH", "mmmUNC"}

def square(im):
    side = max(im.size); sq = Image.new("L", (side, side), int(np.median(np.asarray(im))))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return np.asarray(sq.resize((SIZE, SIZE), Image.BICUBIC))

def noise(n, size, dev):
    """stone grain: random dots of several sizes"""
    out = torch.zeros(n, 1, size, size, device=dev)
    for g in (size, size // 2, size // 5, size // 14, size // 40):
        out += torch.rand(n, 1, 1, 1, device=dev) * F.interpolate(torch.randn(n, 1, g, g, device=dev), size=size, mode="bilinear", align_corners=False)
    return out / out.std((2, 3), keepdim=True)

def carve(x):
    """a black and white drawing becomes a cut in stone: a height map, lit from one side"""
    n = len(x); ink = (x < .5 * (x.amin((2, 3), keepdim=True) + x.amax((2, 3), keepdim=True))).float()
    k = int(rng.choice([3, 5, 7])); deep = F.avg_pool2d(ink, k, 1, k // 2)
    sign = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < .75, 1., -1.)          # cut in, or raised
    dx, dy = deep[:, :, 1:-1, 2:] - deep[:, :, 1:-1, :-2], deep[:, :, 2:, 1:-1] - deep[:, :, :-2, 1:-1]
    a = torch.rand(n, 1, 1, 1, device=x.device) * 2 * math.pi
    light = F.pad(dx * a.cos() + dy * a.sin(), (1, 1, 1, 1))
    return .5 + sign * 1.5 * light - .25 * torch.rand(n, 1, 1, 1, device=x.device) * deep

def change(x, flip_ok, drawn):
    """x: 0..1 pictures. Turn, move, loosen the box, add neighbours, grain, shadow and blur"""
    n = len(x); R = lambda lo, hi: torch.rand(n, device=x.device) * (hi - lo) + lo
    cut = drawn & (torch.rand(n, device=x.device) < .7)
    if cut.any(): x = x.clone(); x[cut] = carve(x[cut])
    lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True); x = (x - lo) / (hi - lo + 1e-4)
    near = x[torch.randperm(n, device=x.device)]; side = torch.randint(0, 4, (n,), device=x.device)       # a piece of a neighbour sign at an edge
    w = (R(0, .22) * SIZE).long() * (R(0, 1) < .5); g = torch.arange(SIZE, device=x.device)
    col = torch.where(side[:, None] == 0, g[None] < w[:, None], g[None] >= SIZE - w[:, None])
    m = torch.where((side < 2)[:, None, None], col[:, None, :].expand(-1, SIZE, -1), torch.where(side[:, None] == 2, g[None] < w[:, None], g[None] >= SIZE - w[:, None])[:, :, None].expand(-1, -1, SIZE))[:, None]
    x = torch.where(m, near, x)
    a, sx, sy = R(-.16, .16), R(.82, 1.25), R(.82, 1.25); f = torch.where(flip_ok & (R(0, 1) < .5), -1., 1.)
    M = torch.zeros(n, 2, 3, device=x.device); sh = R(-.12, .12)
    M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1] = a.cos() * sx * f, -a.sin() * sx + sh, a.sin() * sy * f, a.cos() * sy; M[:, 0, 2], M[:, 1, 2] = R(-.12, .12), R(-.12, .12)
    x = F.grid_sample(x, F.affine_grid(M, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    if rng.random() < .5:                                                            # a small photo made bigger
        s = int(rng.integers(36, 110)); x = F.interpolate(F.interpolate(x, size=s, mode="area"), size=SIZE, mode="bilinear", align_corners=False)
    x = (x - .5) * R(.35, 1.1)[:, None, None, None] + .5 + noise(n, SIZE, x.device) * (R(0, 1) ** 2 * .13)[:, None, None, None]
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, SIZE, device=x.device), torch.linspace(-1, 1, SIZE, device=x.device), indexing="ij")
    x = x + (R(-.25, .25)[:, None, None] * xx + R(-.25, .25)[:, None, None] * yy)[:, None]
    return torch.where((R(0, 1) < .12)[:, None, None, None], 1 - x, x)

def ready(x):
    lo, hi = torch.quantile(x.flatten(1), .01, 1), torch.quantile(x.flatten(1), .99, 1)
    x = ((x - lo[:, None, None, None]) / (hi - lo + 1e-4)[:, None, None, None]).clamp(0, 1)
    return ((x - MEAN.to(x.device).mean()) / STD.to(x.device).mean()).expand(-1, 3, -1, -1)

class Namer(torch.nn.Module):
    def __init__(self, kind, signs):
        super().__init__()
        from transformers import AutoModel
        self.body = AutoModel.from_pretrained({"dino": "facebook/dinov2-small", "resnet": "microsoft/resnet-50"}[kind]); self.kind = kind
        d = 2048 if kind == "resnet" else 768
        self.head = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(d, signs))
    def forward(self, x):
        if self.kind == "resnet": return self.head(self.body(x).pooler_output.flatten(1))
        h = self.body(pixel_values=x).last_hidden_state; return self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))

if __name__ == "__main__":
    items = list(pictures())
    with ThreadPoolExecutor(12) as pool: X = torch.from_numpy(np.stack(list(pool.map(lambda t: square(grey(t[3])), items))))[:, None]
    sets, codes = np.array([t[0] for t in items]), np.array([t[1] for t in items]); signs = sorted(set(codes[sets == "font"])); at = {c: i for i, c in enumerate(signs)}
    Y = torch.tensor([at[c] for c in codes]); drawn = torch.tensor(np.isin(sets, list(DRAWN))); keep = ~np.isin(codes, ["D54", "D55"]); flip_ok = torch.tensor(keep)
    meh = np.char.startswith(sets, "meh_") & ~np.isin(sets, DEVP); tr = np.where(np.isin(sets, list(TRAIN)) | meh)[0]; cnt = np.bincount(Y[tr].numpy(), minlength=len(signs))
    w = cnt[Y[tr].numpy()] ** -.6; w = w * np.where(sets[tr] == "font", .6, np.where(drawn[tr].numpy(), .6, 1.3)); w /= w.sum()
    look = {n: np.where(np.isin(sets, s))[0] for n, s in dict(STN=["mmmSTN"], stones=DEVP, wall21=["unas21"]).items()}
    net = Namer(KIND, len(signs)).to(dev); ema = Namer(KIND, len(signs)).to(dev).eval(); ema.load_state_dict(net.state_dict())
    lr = 6e-5 if KIND == "dino" else 3e-4
    opt = torch.optim.AdamW([dict(params=net.body.parameters(), lr=lr), dict(params=net.head.parameters(), lr=1e-3)], weight_decay=.05)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * (.5 + .5 * math.cos(math.pi * min(1, s / STEPS))) + .01)
    log(f"[{KIND}] learning from {len(tr)} pictures of {int((cnt > 0).sum())} signs, {STEPS} steps"); best, t0, run = -1, time.time(), 0.
    for s in range(1, STEPS + 1):
        i = torch.from_numpy(rng.choice(tr, BATCH, p=w)); x = X[i].to(dev, non_blocking=True).float() / 255
        with torch.no_grad(): x = ready(change(x, flip_ok[i].to(dev), drawn[i].to(dev)))
        net.train()
        with torch.autocast(dev, dtype=torch.bfloat16): loss = F.cross_entropy(net(x).float(), Y[i].to(dev), label_smoothing=.1)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); plan.step(); run += loss.item()
        with torch.no_grad():
            k = min(.998, s / (s + 50))
            for a, b in zip(ema.state_dict().values(), net.state_dict().values()): a.copy_(a * k + b * (1 - k) if a.is_floating_point() else b)
        if s % 500 == 0 or s == STEPS:
            res = {}
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                for n, q in look.items():
                    o = []
                    for j in torch.from_numpy(q).split(256):
                        z = X[j].to(dev).float() / 255; o.append((ema(ready(z)).float().softmax(1) + ema(ready(z.flip(3))).float().softmax(1) * flip_ok[j].to(dev)[:, None]).cpu())
                    top = torch.cat(o).topk(5, 1).indices; y = Y[q]; res[n] = [100 * (top[:, 0] == y).float().mean().item(), 100 * (top == y[:, None]).any(1).float().mean().item()]
            mark = sum(res["STN"]) + sum(res["stones"]); new = mark > best
            if new: best = mark; torch.save(dict(net={k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, kind=KIND, signs=signs, size=SIZE, step=s, res=res), f"signs_{KIND}.pt")
            log(f"[{KIND}] step {s} of {STEPS}, loss {run / 500:.2f} | new stone STN: first {res['STN'][0]:.1f}%, among 5 {res['STN'][1]:.1f}% | 5 other stones: {res['stones'][0]:.1f}%, {res['stones'][1]:.1f}% | wall 21: {res['wall21'][0]:.1f}%, {res['wall21'][1]:.1f}%{' | saved' if new else ''} | {(time.time() - t0) / 60:.1f} min"); run = 0.
