import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from datamodules.mvtec import MVTec
from model.supersimplenet import SuperSimpleNet
from run_ablation import get_base_config, EXPERIMENTS

FIG_DIR = Path("deliverable3/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Copy polished multi-seed chart
shutil.copy("multiseed_chart.png", FIG_DIR / "multiseed_chart.png")
print("Copied -> deliverable3/figures/multiseed_chart.png")

# 2. Generate Ablation + Subgroup 2-panel chart
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})

# Panel A: 3-Category Ablation (Screw, Transistor, Pill; Seed 42)
base_df = pd.read_csv("results_ablation/baseline_mvtec15.csv").set_index("category")
hard_cats = ["screw", "transistor", "pill"]

ablation_specs = [
    ("SSN\n(Baseline)", base_df.loc[hard_cats]),
    ("+ CBAM", pd.read_csv("results_ablation/cbam/mvtec/1/last.csv").set_index("category").loc[hard_cats]),
    ("+ Soft Dice", pd.read_csv("results_ablation/dice/mvtec/1/last.csv").set_index("category").loc[hard_cats]),
    ("+ ReZero-CBAM\n+ AN", pd.read_csv("results_ablation/res_cbam_adaptive/mvtec/1/last.csv").set_index("category").loc[hard_cats]),
    ("SSN + AN\n(Ours)", pd.read_csv("results_ablation/adaptive_noise/mvtec/1/last.csv").set_index("category").loc[hard_cats]),
]

names = [s[0] for s in ablation_specs]
i_aurocs = [s[1]["I-AUROC"].mean() * 100.0 for s in ablation_specs]
aupros = [s[1]["AUPRO"].mean() * 100.0 for s in ablation_specs]

x = np.arange(len(names))
w = 0.36
b1 = ax1.bar(x - w / 2, i_aurocs, w, label="Image AUROC (%) ↑", color="#4C72B0", edgecolor="black", linewidth=0.6)
b2 = ax1.bar(x + w / 2, aupros, w, label="Pixel AUPRO (%) ↑", color="#55A868", edgecolor="black", linewidth=0.6)

for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax1.set_xticks(x)
ax1.set_xticklabels(names, fontsize=8.5, fontweight="bold")
ax1.set_ylabel("Score (%) ↑", fontweight="bold")
ax1.set_ylim(50, 105)
ax1.set_title("(a) Architectural Ablation (3 Hard MVTec Categories)", fontweight="bold")
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(loc="lower right", frameon=True)

# Panel B: MVTec 15-Cat Subgroup Analysis (Object vs Texture vs All)
sub_df = pd.read_csv("results_multiseed/subgroup_analysis.csv")
order = ["Object (10)", "Texture (5)", "All MVTec (15)"]
sub_df = sub_df.set_index("Subgroup").loc[order].reset_index()

x2 = np.arange(len(order))
base_sub = sub_df["I-AUROC (Base)"].astype(float).values
an_sub = sub_df["I-AUROC (AN)"].astype(float).values

s1 = ax2.bar(x2 - w / 2, base_sub, w, label="SSN (Baseline)", color="#4C72B0", edgecolor="black", linewidth=0.6)
s2 = ax2.bar(x2 + w / 2, an_sub, w, label="SSN + Adaptive Noise (Ours)", color="#DD8452", edgecolor="black", linewidth=0.6)

for bars in (s1, s2):
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax2.set_xticks(x2)
ax2.set_xticklabels(order, fontweight="bold")
ax2.set_ylabel("Image AUROC (%) ↑", fontweight="bold")
ax2.set_ylim(95.5, 100.8)
ax2.set_title("(b) Subgroup Breakdown on MVTec AD (Seed 42)", fontweight="bold")
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="lower right", frameon=True)

plt.tight_layout()
plt.savefig(FIG_DIR / "ablation_subgroup_chart.png", dpi=300)
plt.close(fig)
print("Saved -> deliverable3/figures/ablation_subgroup_chart.png")

# 3. Qualitative Error Analysis & Failure Case Figure (Seed 43 paired checkpoints)
def find_weights(root_prefix: str, category: str) -> Path:
    candidates = list(Path(root_prefix).rglob(f"*{category}*/**/weights.pt"))
    if not candidates:
        candidates = list(Path(root_prefix).rglob(f"*{category}*/weights.pt"))
    if not candidates:
        raise FileNotFoundError(f"No weights.pt found under {root_prefix} for {category}")
    return sorted(candidates)[0]

@torch.no_grad()
def infer_category(category: str, variant: str, weights_path: Path):
    cfg = get_base_config(variant, EXPERIMENTS[variant])
    cfg["seed"] = 43
    dm = MVTec(
        root=Path("./datasets/mvtec"),
        category=category,
        image_size=cfg["image_size"],
        train_batch_size=16,
        eval_batch_size=16,
        num_workers=4,
        seed=43,
    )
    dm.setup()
    model = SuperSimpleNet(image_size=cfg["image_size"], config=cfg)
    model.load_model(weights_path)
    model.to(device).eval()

    imgs, gts, labs, maps, scores, paths = [], [], [], [], [], []
    for batch in dm.test_dataloader():
        amap, score = model.forward(batch["image"].to(device))
        imgs.append(batch["image"].cpu())
        gts.append(batch["mask"].cpu())
        labs.append(batch["label"].cpu())
        maps.append(amap.cpu())
        scores.append(score.cpu().reshape(-1))
        paths.extend(batch["image_path"])

    imgs = torch.cat(imgs)
    gts = torch.cat(gts)
    labs = torch.cat(labs)
    maps = torch.cat(maps)
    scores = torch.cat(scores)

    m_lo, m_hi = maps.min(), maps.max()
    maps_n = (maps - m_lo) / (m_hi - m_lo + 1e-8)
    s_lo, s_hi = scores.min(), scores.max()
    scores_n = (scores - s_lo) / (s_hi - s_lo + 1e-8)
    return imgs, gts, labs, maps_n, scores_n, paths

def denorm_img(t: torch.Tensor) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    arr = t.numpy() * std + mean
    arr = np.clip(arr.transpose(1, 2, 0), 0.0, 1.0)
    return arr

selections = []
case_specs = [
    ("screw", "success", "Screw (Gain: +5.21% I-AUROC)"),
    ("tile", "failure", "Tile (Failure Case: -0.68% I-AUROC)"),
    ("toothbrush", "failure", "Toothbrush (Failure/Edge Case)"),
]

for cat, mode, title_prefix in case_specs:
    w_base = find_weights("results_multiseed/baseline_seed43", cat)
    w_an = find_weights("results_multiseed/adaptive_noise_seed43", cat)
    imgs, gts, labs, b_maps, b_scores, paths = infer_category(cat, "baseline", w_base)
    _, _, _, a_maps, a_scores, _ = infer_category(cat, "adaptive_noise", w_an)

    anom_idx = torch.where(labs == 1)[0]
    norm_idx = torch.where(labs == 0)[0]

    if mode == "success":
        # Defective sample where Adaptive Noise improves anomaly score the most over Baseline
        diffs = a_scores[anom_idx] - b_scores[anom_idx]
        best_i = anom_idx[torch.argmax(diffs)].item()
        case_note = "True Defect Recovered"
    else:
        # Compare worst false-negative drop on defective vs worst false-positive rise on normal
        fn_drop = b_scores[anom_idx] - a_scores[anom_idx]
        fp_rise = a_scores[norm_idx] - b_scores[norm_idx]
        if fn_drop.max() >= fp_rise.max():
            best_i = anom_idx[torch.argmax(fn_drop)].item()
            case_note = "Weak Defect Under-Scored"
        else:
            best_i = norm_idx[torch.argmax(fp_rise)].item()
            case_note = "Normal Surface False Alarm"

    defect_type = Path(paths[best_i]).parent.name
    img_name = Path(paths[best_i]).name
    print(
        f"[{cat}] Selected {defect_type}/{img_name} ({case_note}): "
        f"Base score={b_scores[best_i]:.3f}, AN score={a_scores[best_i]:.3f}"
    )
    selections.append({
        "cat": cat,
        "title": f"{cat.capitalize()} ({defect_type})\n{case_note}",
        "img": denorm_img(imgs[best_i]),
        "gt": gts[best_i].squeeze().numpy(),
        "b_map": b_maps[best_i].squeeze().numpy(),
        "a_map": a_maps[best_i].squeeze().numpy(),
        "b_score": float(b_scores[best_i]),
        "a_score": float(a_scores[best_i]),
    })

fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.2), dpi=300)
col_titles = ["Input Test Image", "Ground Truth Mask", "SSN (Baseline) Heatmap", "SSN + Adaptive Noise (Ours) Heatmap"]

for r, item in enumerate(selections):
    axes[r, 0].imshow(item["img"])
    axes[r, 0].set_ylabel(item["title"], fontsize=9, fontweight="bold")

    axes[r, 1].imshow(item["gt"], cmap="gray", vmin=0, vmax=1)

    axes[r, 2].imshow(item["img"])
    axes[r, 2].imshow(item["b_map"], cmap="jet", alpha=0.50, vmin=0, vmax=1)
    axes[r, 2].set_xlabel(f"Norm. Score: {item['b_score']:.3f}", fontsize=8.5, fontweight="bold")

    axes[r, 3].imshow(item["img"])
    axes[r, 3].imshow(item["a_map"], cmap="jet", alpha=0.50, vmin=0, vmax=1)
    axes[r, 3].set_xlabel(f"Norm. Score: {item['a_score']:.3f}", fontsize=8.5, fontweight="bold")

    for c in range(4):
        if r == 0:
            axes[r, c].set_title(col_titles[c], fontsize=10, fontweight="bold", pad=8)
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])

fig.suptitle("Qualitative Error & Failure-Case Analysis on MVTec AD (Seed 43)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(FIG_DIR / "error_analysis_strip.png", dpi=300)
plt.close(fig)
print("Saved -> deliverable3/figures/error_analysis_strip.png")
ls_files = sorted(p.name for p in FIG_DIR.glob("*.png"))
print("All figures in deliverable3/figures/:", ls_files)
