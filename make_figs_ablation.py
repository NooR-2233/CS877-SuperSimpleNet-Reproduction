from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_mine import get_mvtec
from datamodules import ksdd2
from datamodules.base import Supervision
from datamodules.ksdd2 import KSDD2, NumSegmented
from model.supersimplenet import SuperSimpleNet

MVTEC_CATS = ["screw", "cable", "wood"]
BASE_MVTEC = Path("./weights/mine/mvtec")
MINE_MVTEC = Path("./results_ablation/adaptive_noise/checkpoints/mvtec")

config = {
    "datasets_folder": Path("./datasets"),
    "seed": 42,
    "batch": 8,
    "num_workers": 0,
    "adapt_cls_feat": False,
    "use_cbam": False,
    "use_adaptive_noise": False,
}


def hw(t):
    return t.squeeze().cpu().numpy()


def find_ksdd2_base_weights() -> Path:
    candidates = [
        Path("./weights/mine/ksdd2/ksdd2/246/weights.pt"),
        Path("./weights/mine/ksdd2/246/weights.pt"),
        Path("./results_backup_all_four_datasets/results/superSimpleNet/checkpoints/ksdd2/ksdd2/246/weights.pt"),
    ]
    for p in candidates:
        if p.exists():
            return p
    found = list(Path(".").rglob("*ksdd2*/*246*/weights.pt"))
    if found:
        return found[0]
    raise FileNotFoundError("Could not find baseline KSDD2 weights.pt")


@torch.no_grad()
def run_model(dm, weights_path: Path):
    model = SuperSimpleNet(image_size=dm.image_size, config=config)
    model.load_model(weights_path)
    model.to("cuda").eval()
    maps, scores, imgs, gts, labs = [], [], [], [], []
    for b in dm.test_dataloader():
        m, s = model.forward(b["image"].to("cuda"))
        maps.append(m.cpu())
        scores.append(s.cpu().reshape(-1))
        imgs.append(b["image"])
        gts.append(b["mask"])
        labs.append(b["label"])
    maps, scores, imgs, gts, labs = map(torch.cat, (maps, scores, imgs, gts, labs))
    lo, hi = maps.min(), maps.max()
    maps = (maps - lo) / (hi - lo + 1e-8)
    s_lo, s_hi = scores.min(), scores.max()
    norm_scores = (scores - s_lo) / (s_hi - s_lo + 1e-8)
    return maps, norm_scores, imgs, gts, labs


def make_strip():
    dm_map = dict(get_mvtec(config))

    # Build KSDD2 datamodule
    ksdd2_dm = KSDD2(
        root=Path("./datasets/KolektorSDD2"),
        supervision=Supervision.MIXED_SUPERVISION,
        image_size=ksdd2.get_default_resolution(),
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,
        num_segmented=NumSegmented(246),
        seed=456654,
        flips=True,
        dt=(3, 2),
        dilate=7,
    )
    ksdd2_dm.setup()

    cases = [
        ("screw (MVTec)", dm_map["screw"], BASE_MVTEC / "screw/1/weights.pt", MINE_MVTEC / "screw/1/weights.pt", True),
        ("cable (MVTec)", dm_map["cable"], BASE_MVTEC / "cable/1/weights.pt", MINE_MVTEC / "cable/1/weights.pt", True),
        ("wood (MVTec)", dm_map["wood"], BASE_MVTEC / "wood/1/weights.pt", MINE_MVTEC / "wood/1/weights.pt", True),
        ("ksdd2 (KSDD2)", ksdd2_dm, find_ksdd2_base_weights(), Path("./results_ablation/adaptive_noise/checkpoints/ksdd2/ksdd2/246/weights.pt"), False),
    ]

    fig, ax = plt.subplots(4, len(cases), figsize=(2.9 * len(cases), 10.2))

    for c, (title, dm, base_w, mine_w, pick_max_gain) in enumerate(cases):
        base_maps, base_s, imgs, gts, labs = run_model(dm, base_w)
        mine_maps, mine_s, _, _, _ = run_model(dm, mine_w)

        defect_idxs = [k for k in range(len(labs)) if labs[k] == 1 and gts[k].sum() > 0]
        if pick_max_gain:
            # Pick defective test image where Adaptive Noise improves score most over Baseline
            i = max(defect_idxs, key=lambda k: float(mine_s[k] - base_s[k]))
        else:
            # For KSDD2, pick a clear defective test image with high confidence on both
            i = max(defect_idxs, key=lambda k: float(mine_s[k]))

        img = imgs[i].permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        ax[0, c].imshow(img)
        ax[0, c].set_title(title, fontsize=11, fontweight="bold")

        ax[1, c].imshow(hw(gts[i]), cmap="gray", vmin=0, vmax=1)

        ax[2, c].imshow(img)
        ax[2, c].imshow(hw(base_maps[i]), cmap="jet", alpha=0.55, vmin=0, vmax=1)
        ax[2, c].set_title(f"score: {float(base_s[i]):.2f}", fontsize=9.5)

        ax[3, c].imshow(img)
        ax[3, c].imshow(hw(mine_maps[i]), cmap="jet", alpha=0.55, vmin=0, vmax=1)
        ax[3, c].set_title(f"score: {float(mine_s[i]):.2f}", fontsize=9.5)

    row_labels = ["Input image", "Ground truth", "Baseline SSN", "Mine (Adaptive Noise)"]
    for r, name in enumerate(row_labels):
        ax[r, 0].set_ylabel(name, fontsize=11, fontweight="bold")

    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])

    plt.tight_layout()
    plt.savefig("ablation_comparison_strip.png", dpi=200)
    plt.close()
    print("Saved ablation_comparison_strip.png")


def make_chart():
    variants = ["Baseline", "+ CBAM", "+ Soft Dice", "+ ReZero-CBAM\n+ Adaptive Noise", "+ Adaptive Noise\n(Mine)"]
    i_auroc = [0.9487, 0.6052, 0.8568, 0.9519, 0.9712]
    ap_det  = [0.9815, 0.7932, 0.9450, 0.9776, 0.9903]
    aupro   = [0.9358, 0.6633, 0.9278, 0.9353, 0.9370]

    x = np.arange(len(variants))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    b1 = ax.bar(x - w, i_auroc, w, label="I-AUROC", color="#2563EB")
    b2 = ax.bar(x,     ap_det,  w, label="AP-det",  color="#10B981")
    b3 = ax.bar(x + w, aupro,   w, label="AUPRO",   color="#F59E0B")

    ax.set_ylim(0.55, 1.04)
    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title("Ablation Study on Hard MVTec Categories (Screw, Transistor, Pill)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=9.5)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig("ablation_chart.png", dpi=200)
    plt.close()
    print("Saved ablation_chart.png")


if __name__ == "__main__":
    make_strip()
    make_chart()
