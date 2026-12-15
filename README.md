# Coupling a nonlinear PDE with unsupervised clustering — code and results

Code and per-image results for the paper

> A. Abou El Qassime, Y. El Ansari, A. Ennaji, M. Rafik,
> *Coupling a Nonlinear Partial Differential Equation with Unsupervised Clustering: Discrete Analysis and Evaluation on Dermoscopic Images*,
> Statistics, Optimization & Information Computing (SOIC), manuscript 3813, 2026.

The method alternates an explicit Perona–Malik diffusion step with a two-class K-means clustering
(Algorithm 1 of the paper). The current segmentation modulates the contrast parameter of the
conductance (weight `beta`) and adds a boundary-feedback term to the update (weight `alpha`).
The method is training-free: no parameter is fitted on a test set.

## Contents

| File | Role |
|---|---|
| `soic3813_pde.py` | Data download, preprocessing, Algorithm 1, the six compared methods, metrics, validation stage, test stage |
| `make_tables.py` | Tables 1, 3, 4, 5 and 6 of the paper, and `numbers.txt` (all numbers quoted in the text) |
| `make_figures.py` | Figures 1–8 of the paper (PNG 400 dpi and EPS) |
| `measure_range.py` | Range of the iterates `u^n` and of the feedback source (Lemma 3 and Remark 5) |
| `results/frozen_config.json` | Configuration fixed on the ISIC 2017 validation set before any test image was processed |
| `results/validation/` | Validation results (design choices, sweep of `alpha`) |
| `results/isic_test/`, `results/ph2/` | Per-image results of the six methods on the ISIC 2017 test set (600) and PH2 (200), and iteration traces of the complete model |
| `requirements.txt` | Library versions used for the paper |

Variant names in the result files:

| Name | Method in the paper |
|---|---|
| `OTSU` | Otsu thresholding |
| `KM` | K-means only |
| `PM` | Perona–Malik + K-means (`alpha = beta = 0`) |
| `NOFB` | Adaptive conductance, no feedback (`alpha = 0`) |
| `NOADAPT` | Feedback, fixed conductance (`beta = 0`) |
| `FULL` | Complete model (Algorithm 1) |

The suffix `_LCC` denotes the main-component step (+MC), which is the post-processing reported
in the paper unless stated otherwise. Names without the suffix are the raw output.

## Installation

Python 3.13 was used.

```bash
git clone https://github.com/alielqassime-sketch/soic3813-diffusion-clustering.git
cd soic3813-diffusion-clustering
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python soic3813_pde.py selftest --out /tmp/selftest     # synthetic image, checks that the pipeline runs
```

## Data

The images are not redistributed here. They are downloaded from their official sources:

- ISIC 2017 challenge (validation set, 150 images, and test set, 600 images): https://challenge.isic-archive.com/data/
- PH2 (200 images): https://www.fc.up.pt/addi/ph2%20database.html

```bash
python soic3813_pde.py download --data data
```

The script downloads the ISIC files from the challenge servers and a copy of PH2 deposited on Zenodo
(record 17498821); the checksums are written to `data/download_manifest.json`.

Expected layout after download: `data/isic_val_img`, `data/isic_val_gt`, `data/isic_test_img`,
`data/isic_test_gt`, `data/ph2`. Please respect the licence of each dataset.

## Reproducing the paper

**1. Tables and figures from the provided results (no images needed, a few seconds)**

```bash
python make_tables.py  --res results --out tables
python make_figures.py --res results --out figures
```

Figure 7 (qualitative examples) re-segments four PH2 images and needs the data:

```bash
python make_figures.py --res results --out figures --data data --code soic3813_pde.py
```

**2. Full recomputation from the images**

```bash
python soic3813_pde.py val  --data data --out results        # validation: 12 design choices, sweep of alpha, writes frozen_config.json
python soic3813_pde.py test --data data --out results        # six methods on ISIC 2017 test and PH2, with the frozen configuration
python measure_range.py --data data --cfg results/frozen_config.json --dataset isic_val --code soic3813_pde.py
python measure_range.py --data data --cfg results/frozen_config.json --dataset ph2      --code soic3813_pde.py
```

Then run step 1 again on the new `results` folder.

| Paper | Produced by |
|---|---|
| Table 1 | `make_tables.py` (`tab_validation.tex`) |
| Table 2 | `results/frozen_config.json` |
| Tables 3, 4, 5, 6 | `make_tables.py` (`tab_ablation.tex`, `tab_paired.tex`, `tab_stratified.tex`, `tab_runtime.tex`) |
| Figures 1–8 | `make_figures.py` |
| Lemma 3 (largest observed feedback), Remark 5 (range of `u^n`) | `measure_range.py` |
| Table 7 | not computed: values reported in the cited articles |

## Notes

- The configuration used in the paper is `results/frozen_config.json` (blue channel, no CLAHE,
  `beta = 0.30`, `alpha = 0.2`, `dt = 0.2`, `sigma = 1.5`, `sigma_w = 0.2`, `n_max = 150`,
  `eps_stop = 1e-4`). The dictionary `PUBLISHED` in `soic3813_pde.py` holds the specification of
  the initial submission and is used only with the option `--published`.
- The captions of the LaTeX tables written by `make_tables.py` were edited in the manuscript; the
  numbers are identical.
- Bootstrap confidence intervals use 2000 resamples with the fixed seed 381399.
- Run times (`time_s` in the per-image files, Table 6) depend on the hardware.

## Licence

Code: MIT (see `LICENSE`). Result files: CC BY 4.0. The ISIC 2017 and PH2 images remain under their own licences.

## Contact

Ali Abou El Qassime — ali.abou1-etu@etu.univh2c.ma
