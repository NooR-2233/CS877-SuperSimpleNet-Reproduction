from pathlib import Path
import pandas as pd

METRICS = ["I-AUROC", "AP-det", "P-AUROC", "AP-loc", "AUPRO"]
base_df = pd.read_csv("results_ablation/baseline_mvtec15.csv").set_index("category")

exps = ["cbam", "adaptive_noise", "dice", "res_cbam_adaptive"]
found_any = False

for exp in exps:
    p = Path("results_ablation") / exp / "mvtec" / "1" / "last.csv"
    if not p.exists():
        continue
    found_any = True
    df = pd.read_csv(p).set_index("category")
    cats = [c for c in df.index if c in base_df.index]

    print(f"\n=== {exp.upper()} vs BASELINE ({len(cats)} categories completed) ===")
    rows = []
    for c in cats:
        row = {"category": c}
        for m in METRICS:
            val = df.loc[c, m]
            diff = val - base_df.loc[c, m]
            row[m] = f"{val:.4f} ({diff:+.4f})"
        rows.append(row)

    mean_row = {"category": "MEAN"}
    for m in METRICS:
        val = df.loc[cats, m].mean()
        diff = val - base_df.loc[cats, m].mean()
        mean_row[m] = f"{val:.4f} ({diff:+.4f})"
    rows.append(mean_row)

    print(pd.DataFrame(rows).to_string(index=False))

if not found_any:
    print("No ablation categories finished yet. Waiting for [cbam] screw...")
