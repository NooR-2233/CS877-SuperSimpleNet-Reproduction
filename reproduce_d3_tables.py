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
