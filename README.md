# CS877 Project: SuperSimpleNet Reproduction & Channel-Adaptive Multi-Scale Feature Perturbation (`d3-final`)

**Author:** Noor Ul Hassan (Reg. No. 583080)  
**Course:** CS877 Artificial Intelligence and Machine Learning — SEECS, NUST Islamabad  
**Target Journal:** *Journal of Intelligent Manufacturing* (Springer Nature, Scopus Q1, IF 7.7)  
**Base Paper:** Rolih, Fučka, & Skočaj (2025), *"No label left behind: a unified surface defect detection model for all supervision regimes"*, *Journal of Intelligent Manufacturing*, 37(8), 3189–3209.

---

## Overview of Proposed Extension: Adaptive Noise

We implement **Adaptive Noise** inside `model/supersimplenet.py` (`use_adaptive_noise=True`), a training-only modification to SuperSimpleNet's feature-space anomaly generator that adds **zero inference parameters (`33.719M`)**, **zero VRAM overhead (`260.6 MB`)**, and **zero test-time latency (`5.25 ms` vs. `5.23 ms` on RTX 5070 Ti)**:
1. **Channel-Normalized Gaussian Perturbation:** Rescales synthetic Gaussian noise by each channel's detached spatial standard deviation while preserving global noise magnitude (`chan_std / chan_std.mean(dim=1)`).
2. **Multi-Scale Perlin Mask Blending:** Blends one coarse Perlin octave (`[2^0, 2^2]`) and one fine Perlin octave (`[2^3, 2^5]`) at `0.5 / 0.5` weight to expose the model to both broad structural defects and pinpoint micro-cracks.

### Headline Results (3 Random Seeds: 42, 43, 44)
| Category | SSN (Baseline) I-AUROC (%) | SSN + Adaptive Noise (Ours) I-AUROC (%) | Delta | Std Reduction |
|---|---:|---:|---:|---:|
| Screw | 89.55 ± 4.15 | **94.47 ± 2.07** | **+4.92 pp** (3/3 seeds) | -50.1% |
| Tile | **99.66 ± 0.49** | 98.81 ± 0.82 | -0.85 pp | — |
| Toothbrush | **93.33 ± 1.69** | 92.87 ± 1.40 | -0.46 pp | -17.2% |
| **3-Cat Mean** | 94.18 ± 0.89 | **95.38 ± 0.42** | **+1.20 pp** | **-52.8%** |

---

## Deliverable 3 Artifacts

* **Final Report PDF (`sn-jnl` template):** `deliverable3/CS877_583080_Noor_Ul_Hassan.pdf`
* **One-Page Manuscript Plan:** `deliverable3/Manuscript_Plan_583080_Noor_Ul_Hassan.pdf`
* **LaTeX Source & Bibliography:** `deliverable3/main.tex`, `deliverable3/manuscript_plan.tex`, `deliverable3/references.bib`
* **Raw Result CSVs:**
  * Multi-seed raw & summary results: `results_multiseed/all_seeds_raw.csv`, `results_multiseed/multiseed_summary.csv`
  * Inference cost & subgroup tables: `results_multiseed/compute_cost.csv`, `results_multiseed/subgroup_analysis.csv`
  * Ablation & MVTec 15-category results: `results_ablation/baseline_mvtec15.csv`, `results_ablation/*/mvtec/1/last.csv`
  * KSDD2 (N=246) results: `results_backup_all_four_datasets/results/superSimpleNet/ksdd2/246/last.csv`, `results_ablation/adaptive_noise/ksdd2/246/last.csv`

---

## Exact Commands to Regenerate Every Table, Figure, and PDF

### 0. Environment Setup
```bash
conda activate ssn_env
```

### 1. Instant Verification of All Report Tables (From Committed Raw CSVs, No GPU Needed)
```bash
python reproduce_d3_tables.py
```

### 2. Table-by-Table & Figure-by-Figure Regeneration Map

| Report Artifact | Description | Regeneration Command | Primary Raw Data Source |
|---|---|---|---|
| **Table 1** | 4-dataset baseline reproduction vs. paper | `python train.py` (per dataset) + `python reproduce_d3_tables.py` | `results_backup_all_four_datasets/results/superSimpleNet/*/last.csv` |
| **Table 2** | 3-seed validation (`screw`, `tile`, `toothbrush`; seeds 42, 43, 44) | `python run_multiseed.py && python make_figs_multiseed.py` | `results_multiseed/all_seeds_raw.csv`, `results_multiseed/multiseed_summary.csv` |
| **Table 3** | Full 15-category MVTec AD vs. 2024–2025 SOTA | `python run_ablation.py && python compare_ablation.py` | `results_ablation/baseline_mvtec15.csv`, `results_ablation/adaptive_noise/mvtec/1/last.csv` |
| **Table 4** | Parameter count, RTX 5070 Ti latency/FPS, VRAM, & 300-epoch train time | `python benchmark_d3_stats.py` | `results_multiseed/compute_cost.csv`, `multiseed_train.log` |
| **Table 5** | 3-category architectural ablation (CBAM, Soft Dice, ReZero-CBAM, Adaptive Noise) | `python run_ablation.py && python compare_ablation.py` | `results_ablation/{cbam,dice,res_cbam_adaptive,adaptive_noise}/mvtec/1/last.csv` |
| **Table 6** | MVTec Object vs. Texture subgroup split & KSDD2 (N=246) boundary | `python benchmark_d3_stats.py && python run_ksdd2.py` | `results_multiseed/subgroup_analysis.csv`, `results_ablation/adaptive_noise/ksdd2/246/last.csv` |
| **Figure 1** | Multi-seed bar + individual seed-dot chart (`deliverable3/figures/multiseed_chart.png`) | `python make_figs_multiseed.py` | `results_multiseed/all_seeds_raw.csv` |
| **Figure 2** | 2-panel ablation + subgroup breakdown (`deliverable3/figures/ablation_subgroup_chart.png`) | `python make_d3_figures.py` | `results_ablation/*/mvtec/1/last.csv`, `results_multiseed/subgroup_analysis.csv` |
| **Figure 3** | Paired seed-43 qualitative error & failure-case heatmaps (`deliverable3/figures/error_analysis_strip.png`) | `python make_d3_figures.py` | Seed-43 `weights.pt` checkpoints + MVTec AD test split |

### 3. Recompile Deliverable 3 PDFs from LaTeX Source
```bash
cd deliverable3
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cp main.pdf CS877_583080_Noor_Ul_Hassan.pdf
pdflatex manuscript_plan.tex && pdflatex manuscript_plan.tex
cp manuscript_plan.pdf Manuscript_Plan_583080_Noor_Ul_Hassan.pdf
```
