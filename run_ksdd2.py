from pathlib import Path
import pandas as pd
import torch

from datamodules.base import Supervision
from datamodules.ksdd2 import NumSegmented
from train import main_ksdd2

METRICS = ["I-AUROC", "AP-det", "P-AUROC", "AP-loc", "AUPRO"]
BASE_CSV = Path("results_backup_all_four_datasets/results/superSimpleNet/ksdd2/246/last.csv")
OUT_CSV = Path("results_ablation/adaptive_noise/ksdd2/246/last.csv")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = {
        "wandb_project": "ssn",
        "datasets_folder": Path("./datasets"),
        "num_workers": 1,
        "setup_name": "adaptive_noise",
        "dt": (3, 2),
        "dilate": 7,
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": False,
        "adapt_cls_feat": False,
        "noise_std": 0.015,
        "perlin_thr": 0.6,
        "seed": 456654,
        "batch": 16,
        "epochs": 300,
        "flips": True,
        "seg_lr": 0.0002,
        "dec_lr": 0.0002,
        "adapt_lr": 0.0001,
        "gamma": 0.4,
        "stop_grad": False,
        "clip_grad": True,
        "eval_step_size": 4,
        "results_save_path": Path("./results_ablation"),
        "ratio": NumSegmented.N246.value,
        # Novelty flags
        "use_cbam": False,
        "use_adaptive_noise": True,
        "use_dice_loss": False,
    }

    if OUT_CSV.exists():
        print(f"Already completed: {OUT_CSV} (skipping training)")
    else:
        print("=== [adaptive_noise] Training KolektorSDD2 (N246, batch=16) ===")
        main_ksdd2(
            device=device,
            config=config,
            supervision=Supervision.MIXED_SUPERVISION,
        )

    # Print comparison vs baseline
    base_df = pd.read_csv(BASE_CSV).iloc[0]
    new_df = pd.read_csv(OUT_CSV).iloc[0]

    print("\n=== KSDD2 (N246): ADAPTIVE_NOISE vs BASELINE ===")
    row = {"dataset": "ksdd2"}
    for m in METRICS:
        val = float(new_df[m])
        diff = val - float(base_df[m])
        row[m] = f"{val:.4f} ({diff:+.4f})"
    print(pd.DataFrame([row]).to_string(index=False))


if __name__ == "__main__":
    main()
