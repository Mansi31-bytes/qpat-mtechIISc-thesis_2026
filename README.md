# Deep-Learning Quantitative Photoacoustic Tomography (QPAT) on Tissue mimicking  Phantoms

This repository contains the codebase, phantom optical-property database, and figures for the M.Tech thesis:

> **Phantom Development and Deep-Learning–Based Optical Absorption Coefficient Recovery for Multispectral Optoacoustic Tomography**
>
> Mansi (Sr. No. 10-10-01-10-51-24-1-25195), supervised by Dr. Sanhita Sinharay, Department of Bioengineering, Indian Institute of Science, Bengaluru — May 2026.

The work adapts the published deep-learning QPAT pipeline of Gröhl et al. (2024, *Photoacoustics* vol. 43) to a custom-developed agar–Intralipid–ICG phantom system, characterised on an iThera MSOT inVision 256-TF instrument, and evaluates its performance under three deployment configurations.

## Headline result

A U-Net regression network trained on 19 locally fabricated phantoms recovered the optical absorption coefficient (µₐ) on four independently fabricated test phantoms with **R² = 0.83** and Pearson correlation r = 0.93 across 84 (phantom, wavelength) samples spanning 700–900 nm.

## Repository structure

```
qpat-mtech-thesis/
├── README.md                         This file.
├── .gitignore                        Files excluded from version control.
│
├── data/                             Reference data (small CSVs and JSONs).
│   ├── materials.csv                 DIS-measured optical properties of all phantom materials.
│   ├── phantoms.csv                  Mapping of phantoms (P01–P20) to scan folders and materials.
│   ├── phantom_test_v2.xlsx          Test phantom records (T1–T4).
│   ├── material_test_v2.xlsx         Test material records (INC_21–INC_24).
│   ├── inclusion_centers.json        Click coordinates for training/validation phantoms.
│   ├── inclusion_centers_test.json   Click coordinates for test phantoms.
│   ├── norm_stats.json               Normalisation statistics for inference.
│   └── zero_shot_metrics.json        Configuration A (zero-shot) summary metrics.
│
├── src/                              Python source code.
│   ├── reconstruction/               MSOT image reconstruction (patato pipeline).
│   ├── dataset/                      Dataset construction and segmentation.
│   ├── training/                     U-Net training (Configuration C).
│   ├── inference/                    Zero-shot and rescaled inference (Configurations A, B).
│   ├── evaluation/                   Post-training evaluation and metric computation.
│   ├── plotting/                     Figure-generation scripts.
│   └── diagnostics/                  Exploratory and debugging scripts.
│
├── figures/                          Generated PNG figures used in the thesis.
│   ├── chapter_1/                    Introduction figures (1.1–1.5).
│   ├── chapter_2/                    Methods figures (2.1, 2.2, 2.5–2.7, 2.10).
│   └── chapter_3/                    Results figures (3.1–3.6) and exploratory plots.
│
└── results/                          CSV summaries of evaluation results.
    ├── path_c_summary.csv            Configuration C v1 (10 phantoms).
    ├── path_c_v2_summary.csv         Configuration C v2 (19 phantoms).
    ├── cnr_comparison.csv            CNR (contrast-to-noise ratio) comparison across configurations.
    ├── test_phantoms_per_wl.csv      Per-wavelength test predictions for T1–T4.
    └── zero_shot_summary.csv         Configuration A (zero-shot) per-phantom summary.
```

## Pipeline overview

The pipeline runs in seven stages, each implemented in the corresponding `src/` subfolder:

```
Raw .bin acoustic data (iThera MSOT inVision 256-TF)
            │
            ▼
   src/reconstruction/  (patato 0.6.1, DAS backprojection)
            │
            ▼
   src/dataset/         (manual click-based inclusion centring + geometric mask generation)
            │
            ▼
   src/training/        (5-fold cross-validation, U-Net regression, Adam, MSE on µₐ)
            │
            ├──► src/inference/   (Configurations A and B, no retraining)
            └──► src/evaluation/  (Configuration C, with metrics computation)
                       │
                       ▼
                src/plotting/     (figure generation)
```

## Software environment

- Python 3.10
- patato 0.6.1
- PyTorch 2.0 + CUDA 11.8
- numpy 1.26.4, pandas 2.1.4, matplotlib, openpyxl
- Hardware used: NVIDIA GeForce GTX 1650 (4 GB VRAM)

## Phantom system

| Component | Material | Vendor | Concentration in final phantom |
|---|---|---|---|
| Matrix | Bacteriological agar | HiMedia Laboratories (REF GRM026-500G) | 5% w/v |
| Scatterer | Intralipid 20% | Fresenius Kabi | 0.6% v/v |
| Absorber | Indocyanine green (ICG) | Tokyo Chemical Industry, lab grade | 0.8 µM (background); 0.5–6 µM (inclusion) |

Geometry: 2 cm diameter × 4 cm length cylindrical phantom with a 0.5 cm diameter centred (or off-centred) inclusion.

## Dataset

- 20 training/sanity-check phantoms (P01–P20), of which P20 is no-inclusion
- 4 independent test phantoms (T1–T4)
- 21 wavelengths spanning 700–900 nm at 10 nm increments
- DIS-measured ground-truth µₐ and µₛ′ per material via PerkinElmer Lambda 1050+ + IAD analysis (Prahl IAD v3-16-3)

**Raw MSOT data is not included** in this repository (~1.5 GB). The materials database (`data/materials.csv`) and click-coordinate JSONs (`data/inclusion_centers*.json`) are included.

**Trained model weights and prediction `.npz` files are not included** due to size (~1.8 GB combined). They can be regenerated by running the training and evaluation scripts.

## Reproducing the figures

The figures used in the thesis are pre-generated and live in `figures/`. To regenerate any of them:

```bash
cd src/plotting
python plot_fig_1_1_pa_effect.py        # Chapter 1 figures
python plot_fig_1_2_fluence_ambiguity.py
python plot_fig_1_3_nir_window.py
python plot_fig_1_4_method_taxonomy.py
python plot_fig_1_5_pipeline_overview.py
python plot_fig_2_1.py                  # Chapter 2 figures
python plot_fig_2_2.py
python plot_fig_2_5.py
python plot_fig_2_6.py
python plot_fig_icg_vs_mb.py
python plot_fig_loss_curves.py
python plot_fig_per_wavelength.py
```

Note that `plot_fig_loss_curves.py` requires the `path_c_weights_v2/fold_*/losses.csv` files (loss histories from training), and `plot_fig_per_wavelength.py` requires `predictions_path_c_v2.npz` and `predictions_test_phantoms.npz` (regenerable by running the evaluation scripts).

## Acknowledgements

This work builds on and adapts the published codebase of:

> Gröhl, J., Else, T. R., Hacker, L., et al. "Moving beyond simulation: data-driven quantitative photoacoustic imaging using tissue-mimicking phantoms." *Photoacoustics* vol. 43, 2024.

The original Bohndiek lab pipeline is available at https://github.com/BohndiekLab/end_to_end_phantom_QPAT and was used as the architectural and methodological starting point.

The patato library (T. R. Else et al.) was used for image reconstruction: https://github.com/BohndiekLab/patato.

The IAD program for inverse adding-doubling analysis (S. A. Prahl, Oregon Medical Laser Center) was used for DIS optical-property recovery: https://omlc.org/software/iad/.

## Status

Repository released following thesis submission, May 2026. For questions, please contact Mansi via the Department of Bioengineering, IISc Bengaluru.
