
def _print_table1():
    import pandas as _pd
    from pathlib import Path as _Path
    print("=== TABLE 1: FOUR-BENCHMARK BASELINE REPRODUCTION ===")
    rows = []
    p_mvtec = _Path("results_backup_all_four_datasets/results/superSimpleNet/mvtec/1/last.csv")
    if p_mvtec.exists():
        v = _pd.read_csv(p_mvtec)["I-AUROC"].mean() * 100
        rows.append(("MVTec AD (15 cats)", "I-AUROC (%)", 98.30, v, v - 98.30))
    p_sensum = _Path("results_backup_all_four_datasets/results/superSimpleNet/sensum/1.0/last.csv")
    if p_sensum.exists():
        v = _pd.read_csv(p_sensum)["I-AUROC"].mean() * 100
        rows.append(("SensumSODF", "I-AUROC (%)", 98.00, v, v - 98.00))
    for label, p_str in [
        ("VisA (backup)", "results_backup_all_four_datasets/results/superSimpleNet/visa/1/last.csv"),
        ("VisA (eval_res/mine)", "eval_res/mine/1/visa/last.csv"),
    ]:
        p = _Path(p_str)
        if p.exists():
            df = _pd.read_csv(p)
            v = df["I-AUROC"].mean() * 100
            pcb4 = df.loc[df["category"] == "pcb4", "I-AUROC"].values[0] * 100 if "category" in df.columns and (df["category"] == "pcb4").any() else float("nan")
            rows.append((f"{label} [pcb4={pcb4:.2f}%]", "I-AUROC (%)", 93.60, v, v - 93.60))
    p_ksdd2 = _Path("results_backup_all_four_datasets/results/superSimpleNet/ksdd2/246/last.csv")
    if p_ksdd2.exists():
        v = _pd.read_csv(p_ksdd2)["AP-det"].mean() * 100
        rows.append(("KSDD2 (N=246, b16)", "AP-det (%)", 97.80, v, v - 97.80))
    print(_pd.DataFrame(rows, columns=["Dataset", "Metric", "Paper (5s)", "Reprod.", "Gap"]).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print()

_print_table1()

import pandas as pd

print("=== TABLE 2: MULTI-SEED VALIDATION (SEEDS 42, 43, 44) ===")
ms_df = pd.read_csv("results_multiseed/multiseed_summary.csv")
print(ms_df.to_string(index=False))

print("\n=== TABLE 3 & 5: FULL MVTEC 15-CAT & 3-CAT ABLATION (SEED 42) ===")
base15 = pd.read_csv("results_ablation/baseline_mvtec15.csv").set_index("category")
an15 = pd.read_csv("results_ablation/adaptive_noise/mvtec/1/last.csv").set_index("category")
print(f"MVTec 15-cat Baseline I-AUROC: {base15['I-AUROC'].mean()*100:.2f}% | AUPRO: {base15['AUPRO'].mean()*100:.2f}%")
print(f"MVTec 15-cat +Adaptive Noise I-AUROC: {an15['I-AUROC'].mean()*100:.2f}% | AUPRO: {an15['AUPRO'].mean()*100:.2f}%")

hard = ["screw", "transistor", "pill"]
ab_variants = {
    "Baseline": base15.loc[hard],
    "+ CBAM": pd.read_csv("results_ablation/cbam/mvtec/1/last.csv").set_index("category").loc[hard],
    "+ Soft Dice": pd.read_csv("results_ablation/dice/mvtec/1/last.csv").set_index("category").loc[hard],
    "+ ReZero-CBAM + AN": pd.read_csv("results_ablation/res_cbam_adaptive/mvtec/1/last.csv").set_index("category").loc[hard],
    "+ Adaptive Noise": an15.loc[hard],
}
ab_rows = []
for name, df in ab_variants.items():
    ab_rows.append({
        "Variant": name,
        "I-AUROC (%)": round(df["I-AUROC"].mean() * 100, 2),
        "AP-det (%)": round(df["AP-det"].mean() * 100, 2),
        "P-AUROC (%)": round(df["P-AUROC"].mean() * 100, 2),
        "AP-loc (%)": round(df["AP-loc"].mean() * 100, 2),
        "AUPRO (%)": round(df["AUPRO"].mean() * 100, 2),
    })
print("\n3-Category Hard Ablation (screw, transistor, pill):")
print(pd.DataFrame(ab_rows).to_string(index=False))

print("\n=== TABLE 4: COMPUTE COST & INFERENCE OVERHEAD ===")
print(pd.read_csv("results_multiseed/compute_cost.csv").to_string(index=False))

print("\n=== TABLE 6: SUBGROUP ANALYSIS & KSDD2 BOUNDARY ===")
print(pd.read_csv("results_multiseed/subgroup_analysis.csv").to_string(index=False))
ks_base = pd.read_csv("results_backup_all_four_datasets/results/superSimpleNet/ksdd2/246/last.csv")
ks_an = pd.read_csv("results_ablation/adaptive_noise/ksdd2/246/last.csv")
print(f"\nKSDD2 (N=246) Baseline -> I-AUROC: {ks_base['I-AUROC'].iloc[0]*100:.2f}%, AP-det: {ks_base['AP-det'].iloc[0]*100:.2f}%, AUPRO: {ks_base['AUPRO'].iloc[0]*100:.2f}%")
print(f"KSDD2 (N=246) + AN     -> I-AUROC: {ks_an['I-AUROC'].iloc[0]*100:.2f}%, AP-det: {ks_an['AP-det'].iloc[0]*100:.2f}%, AUPRO: {ks_an['AUPRO'].iloc[0]*100:.2f}%")
