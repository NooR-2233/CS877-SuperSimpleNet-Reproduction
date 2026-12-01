import copy
import sys
from pathlib import Path

import pandas as pd
import torch
from pytorch_lightning import seed_everything

from common.results_writer import ResultsWriter
from datamodules.mvtec import MVTec
from model.supersimplenet import SuperSimpleNet
from train import train_and_eval

METRICS = [
    "AP-det",
    "AP-loc",
    "P-AUROC",
    "I-AUROC",
    "AUPRO",
    "seg-AP-det",
    "seg-I-AUROC",
]

HARD_CATS = ["screw", "transistor", "pill"]
ALL_MVTEC_CATS = [
    "screw", "pill", "capsule", "carpet", "grid",
    "tile", "wood", "zipper", "cable", "toothbrush",
    "transistor", "metal_nut", "bottle", "hazelnut", "leather",
]

EXPERIMENTS = {
    "baseline": {"use_cbam": False, "use_adaptive_noise": False, "use_dice_loss": False},
    "cbam": {"use_cbam": True, "use_adaptive_noise": False, "use_dice_loss": False},
    "adaptive_noise": {"use_cbam": False, "use_adaptive_noise": True, "use_dice_loss": False},
    "dice": {"use_cbam": False, "use_adaptive_noise": False, "use_dice_loss": True, "dice_weight": 0.5},
    "all": {"use_cbam": True, "use_adaptive_noise": True, "use_dice_loss": True, "dice_weight": 0.5},
    "res_cbam_adaptive": {"use_cbam": True, "use_adaptive_noise": True, "use_dice_loss": False},
}


def get_base_config(setup_name: str, flags: dict) -> dict:
    cfg = {
        "wandb_project": "ssn",
        "datasets_folder": Path("./datasets"),
        "num_workers": 8,
        "setup_name": setup_name,
        "dataset": "mvtec",
        "ratio": 1,
        "backbone": "wide_resnet50_2",
        "layers": ["layer2", "layer3"],
        "patch_size": 3,
        "noise": True,
        "perlin": True,
        "perlin_thr": 0.2,
        "no_anomaly": "empty",
        "bad": True,
        "overlap": True,
        "adapt_cls_feat": False,
        "noise_std": 0.015,
        "image_size": (256, 256),
        "seed": 42,
        "batch": 32,
        "epochs": 300,
        "flips": False,
        "seg_lr": 0.0002,
        "dec_lr": 0.0002,
        "adapt_lr": 0.0001,
        "gamma": 0.4,
        "stop_grad": True,
        "clip_grad": False,
        "eval_step_size": 4,
        "results_save_path": Path("./results_ablation"),
    }
    cfg.update(flags)
    return cfg


def run_experiment(exp_name: str, categories: list[str], device: str):
    config = get_base_config(exp_name, EXPERIMENTS[exp_name])
    out_dir = config["results_save_path"] / exp_name / "mvtec" / "1"
    csv_path = out_dir / "last.csv"

    results_writer = ResultsWriter(metrics=METRICS)
    done_cats = set()

    if csv_path.exists():
        prev_df = pd.read_csv(csv_path)
        for row in prev_df.to_dict("records"):
            results_writer.last_results.append(row)
            done_cats.add(row["category"])
        print(f"[{exp_name}] Resuming - already completed: {sorted(done_cats)}")

    for category in categories:
        if category in done_cats:
            print(f"[{exp_name}] Skipping {category} (already saved)")
            continue

        print(f"\n=== [{exp_name}] Training {category} ===")
        run_cfg = copy.deepcopy(config)
        run_cfg["category"] = category
        run_cfg["name"] = f"{category}_{exp_name}"

        seed_everything(run_cfg["seed"], workers=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        model = SuperSimpleNet(image_size=run_cfg["image_size"], config=run_cfg)
        datamodule = MVTec(
            root=Path(run_cfg["datasets_folder"]) / "mvtec",
            category=category,
            image_size=run_cfg["image_size"],
            train_batch_size=run_cfg["batch"],
            eval_batch_size=run_cfg["batch"],
            num_workers=run_cfg["num_workers"],
            seed=run_cfg["seed"],
        )
        datamodule.setup()

        results = train_and_eval(
            model=model, datamodule=datamodule, config=run_cfg, device=device
        )
        results_writer.add_result(category=category, last=results)
        results_writer.save(out_dir)


def print_summary(exp_names: list[str]):
    rows = []
    for name in exp_names:
        avg_csv = Path("./results_ablation") / name / "mvtec" / "1" / "avg.csv"
        if avg_csv.exists():
            df = pd.read_csv(avg_csv)
            row = df.iloc[0].to_dict()
            row["experiment"] = name
            rows.append(row)
    if rows:
        summary = pd.DataFrame(rows)[["experiment", "I-AUROC", "AP-det", "P-AUROC", "AP-loc", "AUPRO"]]
        print("\n=== ABLATION SUMMARY (MEAN) ===")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = sys.argv[1:]

    use_full = "--full" in args
    args = [a for a in args if a != "--full"]
    cats = ALL_MVTEC_CATS if use_full else HARD_CATS
    selected = args if args else ["cbam", "adaptive_noise", "dice", "all"]

    for name in selected:
        if name not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{name}'. Choose from: {list(EXPERIMENTS)}")
        run_experiment(name, cats, device)

    print_summary(list(EXPERIMENTS.keys()))
