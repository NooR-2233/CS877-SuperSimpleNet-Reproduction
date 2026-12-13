import copy
import sys
import time
from datetime import datetime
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
SUMMARY_METRICS = ["I-AUROC", "AP-det", "P-AUROC", "AP-loc", "AUPRO"]

TARGET_CATS = ["screw", "tile", "toothbrush"]
NEW_SEEDS = [43, 44]
ALL_SEEDS = [42, 43, 44]

VARIANTS = {
    "baseline": {"use_cbam": False, "use_adaptive_noise": False, "use_dice_loss": False},
    "adaptive_noise": {"use_cbam": False, "use_adaptive_noise": True, "use_dice_loss": False},
}

OUT_ROOT = Path("./results_multiseed")
SEED42_FILES = {
    "baseline": Path("./results_ablation/baseline_mvtec15.csv"),
    "adaptive_noise": Path("./results_ablation/adaptive_noise/mvtec/1/last.csv"),
}


def get_config(variant_name: str, seed: int) -> dict:
    cfg = {
        "wandb_project": "ssn",
        "datasets_folder": Path("./datasets"),
        "num_workers": 8,
        "setup_name": f"{variant_name}_seed{seed}",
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
        "seed": seed,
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
        "results_save_path": OUT_ROOT,
    }
    cfg.update(VARIANTS[variant_name])
    return cfg


def variant_csv_path(seed: int, variant: str) -> Path:
    if seed == 42:
        return SEED42_FILES[variant]
    return OUT_ROOT / f"seed_{seed}" / variant / "mvtec" / "1" / "last.csv"


def load_completed_cats(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(df["category"].astype(str).tolist())


def summarize_results(save_csv: bool = True) -> None:
    records = []
    for seed in ALL_SEEDS:
        for variant in VARIANTS:
            p = variant_csv_path(seed, variant)
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df = df[df["category"].isin(TARGET_CATS)].copy()
            df["seed"] = seed
            df["variant"] = variant
            records.append(df)

    if not records:
        print("No completed records found yet.")
        return

    full_df = pd.concat(records, ignore_index=True)
    if save_csv:
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        full_df.to_csv(OUT_ROOT / "all_seeds_raw.csv", index=False)

    print("\n" + "=" * 78)
    print("MULTI-SEED SUMMARY (MEAN ± STD ACROSS COMPLETED SEEDS)")
    print("=" * 78)

    summary_rows = []
    for cat in TARGET_CATS:
        for variant in VARIANTS:
            sub = full_df[(full_df["category"] == cat) & (full_df["variant"] == variant)]
            seeds_done = sorted(sub["seed"].unique().tolist())
            row = {
                "category": cat,
                "variant": variant,
                "seeds": ",".join(map(str, seeds_done)),
                "n": len(seeds_done),
            }
            for m in SUMMARY_METRICS:
                mean_val = sub[m].mean()
                std_val = sub[m].std(ddof=1) if len(sub) > 1 else 0.0
                row[m] = f"{mean_val:.4f} ± {std_val:.4f}"
            summary_rows.append(row)

    # Overall 3-category mean per seed, then mean ± std across seeds
    for variant in VARIANTS:
        sub = full_df[full_df["variant"] == variant]
        per_seed = sub.groupby("seed")[SUMMARY_METRICS].mean()
        seeds_done = sorted(per_seed.index.tolist())
        row = {
            "category": "MEAN_3CATS",
            "variant": variant,
            "seeds": ",".join(map(str, seeds_done)),
            "n": len(seeds_done),
        }
        for m in SUMMARY_METRICS:
            mean_val = per_seed[m].mean()
            std_val = per_seed[m].std(ddof=1) if len(per_seed) > 1 else 0.0
            row[m] = f"{mean_val:.4f} ± {std_val:.4f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    if save_csv:
        summary_df.to_csv(OUT_ROOT / "multiseed_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print("=" * 78 + "\n")


def run_single_job(seed: int, category: str, variant: str, device: str) -> None:
    cfg = get_config(variant, seed)
    out_dir = OUT_ROOT / f"seed_{seed}" / variant / "mvtec" / "1"
    csv_path = out_dir / "last.csv"

    writer = ResultsWriter(metrics=METRICS)
    if csv_path.exists():
        prev_df = pd.read_csv(csv_path)
        for row in prev_df.to_dict("records"):
            writer.last_results.append(row)

    cfg["category"] = category
    cfg["name"] = f"{category}_{variant}_s{seed}"

    seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = SuperSimpleNet(image_size=cfg["image_size"], config=cfg)
    datamodule = MVTec(
        root=Path(cfg["datasets_folder"]) / "mvtec",
        category=category,
        image_size=cfg["image_size"],
        train_batch_size=cfg["batch"],
        eval_batch_size=cfg["batch"],
        num_workers=cfg["num_workers"],
        seed=seed,
    )
    datamodule.setup()

    t0 = time.time()
    results = train_and_eval(model=model, datamodule=datamodule, config=cfg, device=device)
    elapsed_min = (time.time() - t0) / 60.0

    writer.add_result(category=category, last=results)
    writer.save(out_dir)
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] Saved seed={seed} | {category} | {variant} "
        f"({elapsed_min:.1f} min) -> I-AUROC={results['I-AUROC']:.4f}, AUPRO={results['AUPRO']:.4f}",
        flush=True,
    )


def main() -> None:
    dry_run = "--dry-run" in sys.argv
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build schedule ordered by seed -> category -> variant so partial progress stays paired
    schedule = []
    for seed in NEW_SEEDS:
        for category in TARGET_CATS:
            for variant in VARIANTS:
                done = load_completed_cats(variant_csv_path(seed, variant))
                schedule.append((seed, category, variant, category in done))

    pending = [item for item in schedule if not item[3]]
    print(f"Device: {device} | Total new runs: {len(schedule)} | Completed: {len(schedule) - len(pending)} | Remaining: {len(pending)}")

    for seed, category, variant, is_done in schedule:
        status = "DONE (skip)" if is_done else "PENDING"
        print(f"  - seed={seed} | category={category:<10} | variant={variant:<14} -> {status}")

    summarize_results(save_csv=not dry_run)

    if dry_run:
        print("Dry run passed. Run without --dry-run to start training.")
        return

    for idx, (seed, category, variant, _) in enumerate(pending, start=1):
        print(f"\n>>> [{idx}/{len(pending)}] Starting seed={seed} | category={category} | variant={variant} <<<", flush=True)
        run_single_job(seed=seed, category=category, variant=variant, device=device)
        summarize_results(save_csv=True)

    print("All 12 multi-seed runs finished!")


if __name__ == "__main__":
    main()
