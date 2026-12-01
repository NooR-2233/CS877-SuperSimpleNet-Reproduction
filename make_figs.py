"""Make a results picture from YOUR trained models (weights/mine).
Run from ~/ssn-project/SuperSimpleNet:   python make_figs.py
Output: results_strip.png  (rows: input / true defect / model's predicted map)
The first defective test image of each category is used (not hand-picked)."""
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_mine import get_mvtec, get_visa          # same loaders as your eval
from model.supersimplenet import SuperSimpleNet

CASES = [("mvtec", "bottle"), ("mvtec", "screw"),
         ("mvtec", "capsule"), ("visa", "macaroni2")]
RUN = "mine"
config = {
    "weights_path": Path("./weights"), "datasets_folder": Path("./datasets"),
    "seed": 42, "batch": 8, "num_workers": 0, "run_id": RUN,
    "ratio": "1", "adapt_cls_feat": False,
}
loaders = {"mvtec": get_mvtec, "visa": get_visa}
cache = {}


def hw(t):  # tensor -> 2D numpy
    return t.squeeze().cpu().numpy()


@torch.no_grad()
def example(ds, cat):
    if ds not in cache:
        cache[ds] = dict(loaders[ds](config))
    dm = cache[ds][cat]
    model = SuperSimpleNet(image_size=dm.image_size, config=config)
    model.load_model(config["weights_path"] / RUN / ds / cat / "1" / "weights.pt")
    model.to("cuda").eval()
    maps, imgs, gts, labs = [], [], [], []
    for b in dm.test_dataloader():
        m, _ = model.forward(b["image"].to("cuda"))
        maps.append(m.cpu()); imgs.append(b["image"]); gts.append(b["mask"]); labs.append(b["label"])
    maps, imgs, gts, labs = map(torch.cat, (maps, imgs, gts, labs))
    lo, hi = maps.min(), maps.max()            # same min-max as eval(), whole category
    maps = (maps - lo) / (hi - lo)
    i = next(k for k in range(len(labs)) if labs[k] == 1 and gts[k].sum() > 0)
    img = imgs[i].permute(1, 2, 0).numpy()
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    return img, hw(gts[i]), hw(maps[i])


fig, ax = plt.subplots(3, len(CASES), figsize=(2.6 * len(CASES), 7.4))
for c, (ds, cat) in enumerate(CASES):
    img, gt, pm = example(ds, cat)
    ax[0, c].imshow(img); ax[0, c].set_title(f"{cat} ({ds.upper() if ds=='visa' else 'MVTec'})", fontsize=11)
    ax[1, c].imshow(gt, cmap="gray", vmin=0, vmax=1)
    ax[2, c].imshow(img); ax[2, c].imshow(pm, cmap="jet", alpha=0.55, vmin=0, vmax=1)
for r, name in enumerate(["Input image", "True defect", "My model's map"]):
    ax[r, 0].set_ylabel(name, fontsize=12)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout()
plt.savefig("results_strip.png", dpi=200)
print("saved results_strip.png")
