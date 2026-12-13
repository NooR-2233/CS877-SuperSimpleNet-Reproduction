from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

raw_df = pd.read_csv("results_multiseed/all_seeds_raw.csv")
cats = ["screw", "tile", "toothbrush"]
cat_labels = ["Screw", "Tile", "Toothbrush", "3-Cat Mean"]
variants = ["baseline", "adaptive_noise"]
colors = {"baseline": "#4C72B0", "adaptive_noise": "#DD8452"}
labels = {"baseline": "Baseline (SuperSimpleNet)", "adaptive_noise": "+ Adaptive Noise (Ours)"}

metrics = [("I-AUROC", "Image AUROC (%) ↑"), ("AUPRO", "Pixel AUPRO (%) ↑")]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)

x = np.arange(len(cat_labels))
width = 0.36

for ax, (metric, ylabel) in zip(axes, metrics):
    for i, var in enumerate(variants):
        means, stds, per_cat_points = [], [], []
        sub_var = raw_df[raw_df["variant"] == var]

        for c in cats:
            vals = sub_var[sub_var["category"] == c].sort_values("seed")[metric].values * 100.0
            means.append(vals.mean())
            stds.append(vals.std(ddof=1))
            per_cat_points.append(vals)

        seed_means = sub_var.groupby("seed")[metric].mean().sort_index().values * 100.0
        means.append(seed_means.mean())
        stds.append(seed_means.std(ddof=1))
        per_cat_points.append(seed_means)

        offset = (-width / 2) if i == 0 else (width / 2)
        ax.bar(
            x + offset, means, width, yerr=stds, capsize=4,
            label=labels[var], color=colors[var], edgecolor="black", linewidth=0.6, alpha=0.9
        )

        for xi, pts, m, s in zip(x + offset, per_cat_points, means, stds):
            jitter = np.linspace(-0.06, 0.06, len(pts))
            ax.scatter(np.repeat(xi, len(pts)) + jitter, pts, color="black", s=18, zorder=4, alpha=0.8)
            top_y = max(m + s, float(np.max(pts))) + 0.45
            ax.text(xi, top_y, f"{m:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, fontweight="bold")
    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_ylim(80, 103.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

axes[0].legend(frameon=True, loc="lower right")
fig.suptitle("Multi-Seed Robustness on MVTec AD (Mean ± Std; Dots = Seeds 42, 43, 44)", fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.savefig("multiseed_chart.png", dpi=300)
print("Updated -> multiseed_chart.png")

summary_df = pd.read_csv("results_multiseed/multiseed_summary.csv")
tex_lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Multi-seed validation (mean $\pm$ std across seeds 42, 43, 44) on representative MVTec AD categories. Higher is better ($\uparrow$) for all metrics.}",
    r"\label{tab:multiseed}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"Category & Variant & I-AUROC & AP-det & P-AUROC & AP-loc & AUPRO \\",
    r"\midrule",
]
name_map = {"screw": "Screw", "tile": "Tile", "toothbrush": "Toothbrush", "MEAN_3CATS": r"\textbf{3-Cat Mean}"}
var_map = {"baseline": "Baseline", "adaptive_noise": "+ Adaptive Noise"}

for idx, row in summary_df.iterrows():
    if idx > 0 and idx % 2 == 0:
        tex_lines.append(r"\midrule")
    cat_str = name_map[row["category"]]
    var_str = var_map[row["variant"]]
    vals = [row[m].replace("±", r"$\pm$") for m in ["I-AUROC", "AP-det", "P-AUROC", "AP-loc", "AUPRO"]]
    tex_lines.append(f"{cat_str} & {var_str} & " + " & ".join(vals) + r" \\")

tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
Path("results_multiseed/multiseed_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
print("Updated -> results_multiseed/multiseed_table.tex")
