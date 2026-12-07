"""Pick a threshold from your own labelled data.

usage: python calibrate.py path/to/genuine_folder [path/to/fake_folder]

Prints the reconstruction-error stats and writes the best threshold
into config.json. With only genuine images it uses mean + 3*std
(autoencoders trained on genuine docs only). With both, it picks the
threshold with the highest accuracy.
"""
import glob, json, os, sys
import numpy as np, torch
from PIL import Image
from app import model, to_tensor, CFG, BASE


def scores(folder):
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if p.lower().endswith((".jpg", ".jpeg")):
            x, _ = to_tensor(Image.open(p))
            with torch.no_grad():
                out.append(float(((model(x) - x) ** 2).mean()))
    return np.array(out)


if len(sys.argv) < 2:
    sys.exit(__doc__)
g = scores(sys.argv[1]); print(f"genuine: n={len(g)} mean={g.mean():.5f} std={g.std():.5f}")
if len(sys.argv) > 2:
    f = scores(sys.argv[2]); print(f"fake:    n={len(f)} mean={f.mean():.5f} std={f.std():.5f}")
    cands = np.unique(np.concatenate([g, f]))
    acc = [((g <= t).sum() + (f > t).sum()) / (len(g) + len(f)) for t in cands]
    t = float(cands[int(np.argmax(acc))]); print(f"best accuracy {max(acc):.3f} at threshold {t:.5f}")
else:
    t = float(g.mean() + 3 * g.std()); print(f"threshold (mean+3std) = {t:.5f}")
CFG["threshold"] = t
json.dump(CFG, open(os.path.join(BASE, "config.json"), "w"), indent=2)
print("config.json updated")
