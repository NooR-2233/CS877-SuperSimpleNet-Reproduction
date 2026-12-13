import gc
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from model.supersimplenet import SuperSimpleNet
from run_ablation import get_base_config, EXPERIMENTS

device = "cuda" if torch.cuda.is_available() else "cpu"

def benchmark_variant(variant_name: str, warmup: int = 30, iters: int = 200):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = get_base_config(variant_name, EXPERIMENTS[variant_name])
    model = SuperSimpleNet(image_size=cfg["image_size"], config=cfg).to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    x = torch.randn(1, 3, 256, 256, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()

        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    mean_ms = float(np.mean(times))
    std_ms = float(np.std(times))
    fps = 1000.0 / mean_ms

    del model, x
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "variant": variant_name,
        "total_params_M": round(total_params / 1e6, 3),
        "trainable_params_M": round(trainable_params / 1e6, 3),
        "latency_ms": f"{mean_ms:.2f} ± {std_ms:.2f}",
        "fps": round(fps, 1),
        "peak_infer_vram_MB": round(peak_vram_mb, 1),
    }

print("=== 1. COMPUTE COST & INFERENCE OVERHEAD (RTX 5070 Ti, batch=1, 256x256) ===")
cost_df = pd.DataFrame([benchmark_variant("baseline"), benchmark_variant("adaptive_noise")])
Path("results_multiseed").mkdir(exist_ok=True)
cost_df.to_csv("results_multiseed/compute_cost.csv", index=False)
print(cost_df.to_string(index=False))

print("\n=== 2. MVTEC AD SUBGROUP ANALYSIS: OBJECTS (10) vs TEXTURES (5) (Seed 42) ===")
TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}
base_df = pd.read_csv("results_ablation/baseline_mvtec15.csv")
an_df = pd.read_csv("results_ablation/adaptive_noise/mvtec/1/last.csv")
merged = base_df.merge(an_df, on="category", suffixes=("_base", "_an"))
merged["subgroup"] = merged["category"].apply(lambda c: "Texture (5)" if c in TEXTURES else "Object (10)")

sub_rows = []
for group_name, grp in list(merged.groupby("subgroup")) + [("All MVTec (15)", merged)]:
    row = {"Subgroup": group_name, "Count": len(grp)}
    for m in ["I-AUROC", "AP-det", "P-AUROC", "AP-loc", "AUPRO"]:
        b = grp[f"{m}_base"].mean() * 100
        a = grp[f"{m}_an"].mean() * 100
        row[f"{m} (Base)"] = f"{b:.2f}"
        row[f"{m} (AN)"] = f"{a:.2f}"
        row[f"Δ {m}"] = f"{(a - b):+.2f}"
    sub_rows.append(row)

sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv("results_multiseed/subgroup_analysis.csv", index=False)
print(sub_df.to_string(index=False))
