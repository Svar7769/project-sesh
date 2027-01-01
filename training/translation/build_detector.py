"""Makes detector.json for the dashboard: the detector of find_wrong_words.py, now trained on all its lines, and the word counts it needs"""
import collections, json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE), HERE + "/helpers"]
import night_tools as N
torch.set_num_threads(4)
rows = json.load(open(HERE + "/wrong_word_clues.json"))
X = np.array([r["clues"] + r["near"] for r in rows], np.float32); y = torch.tensor([float(not r["right"]) for r in rows])
mean, std = X.mean(0), X.std(0) + 1e-6
A, nets = torch.tensor((X - mean) / std), []
for seed in range(5):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 48), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(48, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=0.05)
    for _ in range(12):
        for i in torch.randperm(len(y)).split(128):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(A[i]).squeeze(1), y[i])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    nets.append([np.round(p.detach().numpy().astype(float), 5).tolist() for p in (net[0].weight, net[0].bias, net[3].weight, net[3].bias)])
pairs, often = collections.Counter(), collections.Counter()
for r in N.rows("model1_train", True):
    w = ["<"] + r.translit.split() + [">"]
    pairs.update(a + " " + b for a, b in zip(w, w[1:])); often.update(w)
json.dump(dict(nets=nets, mean=mean.tolist(), std=std.tolist(), often=often, pairs=pairs), open(HERE + "/app/detector.json", "w", encoding="utf-8"), ensure_ascii=False)
