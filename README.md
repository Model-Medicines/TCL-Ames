<div align="center">
  <img src="docs/assets/amesnet_hero.png" width="960"/>
</div>

<br>

<div align="center">
  <a href="https://modelmedicines.com/amesnet"><img src="docs/assets/qm9_banner.png" width="940"/></a>
</div>

<br>

<div align="center">
  <img src="docs/assets/amesnet_table.png" width="940"/>
</div>

# TCL-Ames

## Introduction

AmesNet is a task-conditioned deep learning model for Ames mutagenicity prediction. On held-out,
out-of-domain chemistry it reaches **0.72 sensitivity and 0.81 balanced accuracy** — the highest of any
model evaluated on this test set, including the FDA's DeepAmes, with non-overlapping 95% confidence
intervals against nearly all comparators on both metrics.

The Ames test is not one experiment. It is a battery across bacterial strains, each sensitive to a
different class of DNA damage, run with and without the S9 liver fraction. A compound can be
mutagenic in TA98 and silent in TA100, or mutagenic only once metabolized. Every prior model
collapses that into a single call. AmesNet uses a dual-branch design — one branch encodes the
molecule, the other encodes the assay context — and learns a separate decision boundary per
context.

To show the conditioning is what drives the gain, we injected the channel into ChemProp and GROVER.
TCL-ChemProp improved from 0.54 to 0.64 sensitivity and from 0.74 to 0.78 balanced accuracy, and
AmesNet still beat every encoder-swap variant.

Code and data for the paper:

> **AmesNet: A Task-Conditioned Deep Learning Model with Enhanced Sensitivity and Generalization in Ames Mutagenicity Prediction**
>
> Tyler Umansky, Virgil Woods, Sean M. Russell, Daniel Haders
>
> ACS CRT 2026. DOI: [10.1021/acs.chemrestox.6c00082](https://doi.org/10.1021/acs.chemrestox.6c00082) · selected for the journal cover
>
> Preprint: [bioRxiv 2025.03.20.644379](https://www.biorxiv.org/content/10.1101/2025.03.20.644379)

## Results

<div align="center">
  <img src="docs/assets/amesnet_benchmark.png" width="880"/>
  <br>
  <em>Out-of-domain sensitivity and balanced accuracy, Lui test set (n = 4,208).</em>
</div>

Sensitivity improvement ranges from 4% over the FDA's DeepAmes to 80% over a random-forest
baseline, with non-overlapping 95% confidence intervals against nearly all comparators on both metrics.

## QM9, screened free for non-commercial academic use

<div align="center">
  <img src="docs/assets/qm9_stats.png" width="820"/>
</div>

> [!NOTE]
> **New since publication.** The QM9 screen came after the paper and was not part of the peer-reviewed study.

Model Medicines screened the full QM9 benchmark set with AmesNet, scoring every compound under all
sixteen strain and S9 conditions. The results are free to download and free to use for non-commercial
academic research.

| | |
|---|---|
| Compounds | **129,408** |
| Predictions | **2,070,528** |
| Positive under all 16 conditions | **3,264** |

**[Download →](https://modelmedicines.com/amesnet)**

Model predictions, not measured assay outcomes. QM9 sits well outside the training distribution,
which makes it an honest stress test and a ready-made comparison set for anyone benchmarking another
model.

## Model Availability

**AmesNet model weights are not publicly available.** However, the trained weights for all benchmark models evaluated in the AmesNet publication, including their Task-Conditioned Learning (TCL) implementations, are publicly available through this repository


## Repository Structure

| Directory | Description |
|-----------|-------------|
| `STL_ChemProp/` | Single-Task Learning (STL) ChemProp models — training data, checkpoints, per-strain predictions, and combined outputs |
| `STL_DeepAmes/` | Single-Task Learning (STL) DeepAmes models |
| `STL_GROVER/` | Single-Task Learning (STL) GROVER models — per-strain training data, processed inputs, and predictions |
| `STL_RF/` | Single-Task Learning (STL) random forest models — per-strain `.joblib` models, Lui and foil test predictions |
| `STL_uMTL_gMTL_MLP/` | Single-Task Learning (STL), Ungrouped Multitask Learning (uMTL), and Grouped Multitask Learning (gMTL) MLP models |
| `TCL_ChemProp/` | Task-Conditioned Learning (TCL) ChemProp models |
| `TCL_GROVER/` | Task-Conditioned Learning (TCL) GROVER models |
| `TCL_RF/` | Task-Conditioned Learning (TCL) random forest models — training scripts, outputs, and test-set predictions |
| `Ames Bootstrap Analysis/` | Bootstrap statistical analysis across all model predictions |

### `STL_DeepAmes/`

| Subdirectory | Description |
|--------------|-------------|
| `DeepAmes_Featurize_E_to_E/` | End-to-end preprocessing and MOLD2 featurization pipeline for strain/S9-specific DeepAmes inputs |
| `DeepAmes_Full_STL_4_keep_weights/` | Full STL DeepAmes training and inference pipeline, including saved DeepAmes weights, inference results, and bootstrap reports |

See the README files inside each subdirectory for workflow details.

### `Ames Bootstrap Analysis/`

| Subdirectory / File | Description |
|---------------------|-------------|
| `Raw_Prediction_Data/Lui_Test_Preds/` | Per-model prediction CSVs for the Lui test set |
| `Raw_Prediction_Data/Foil_Test_Preds/` | Combined foil-set prediction CSVs |
| `Bootstrapped_Data_95_CI/` | Bootstrap confidence interval results |
| `composite_weighted_bootstrap_analysis.py` | Script to compute sample-size weighted, task-averaged metrics with bootstrap CIs |

## Model Weights

Most training data, code, and predictions are included directly in this repository. However, several large model weight files exceed GitHub's file size limits and are **not** included here:

| Excluded from GitHub | Location | Reason |
|----------------------|----------|--------|
| GROVER `.pt` checkpoints | `STL_GROVER/GROVER/pretrained_models/`, `TCL_GROVER/GROVER/pretrained_models/` | >100 MB per file |
| TCL RF combined model | `TCL_RF/models/rf_ecfp_strain_s9.joblib` | >100 MB |
| DeepAmes base model artifacts | `STL_DeepAmes/DeepAmes_Full_STL_4_keep_weights/Saved_Base_Model_Artifacts/` | ~51 GB total |
| MLP checkpoints | `STL_uMTL_gMTL_MLP/output/` | Hosted externally |

These files are hosted on Hugging Face:

**https://huggingface.co/Model-Medicines-Inc/TCL-Ames**

The Hugging Face repository mirrors the same directory structure as this repo. To use the pretrained weights, download them and place them in the corresponding directories.

**Included in this repo:** STL RF per-strain `.joblib` models (`STL_RF/models/`, 53–72 MB each) and DeepAmes model weights (`Saved_DeepAmes_Model_Weights/`).

## Installation

```bash
git clone https://github.com/Model-Medicines/TCL-Ames
cd TCL-Ames
```

Dependencies are per model, not repository-wide. Install the requirements for the model you intend
to run:

```bash
pip install -r STL_RF/requirements.txt
```

Requirements files ship with `STL_RF/`, `STL_uMTL_gMTL_MLP/`, `STL_ChemProp/ChemProp/` and
`TCL_ChemProp/ChemProp/`.

## Reproducing the benchmark

```bash
python "Ames Bootstrap Analysis/composite_weighted_bootstrap_analysis.py"
```

Sample-size-weighted, task-averaged metrics with bootstrap 95% CIs, from the prediction CSVs in
`Ames Bootstrap Analysis/Raw_Prediction_Data/`.

## Cite

```bibtex
@article{umansky2026amesnet,
  title   = {AmesNet: A Task-Conditioned Deep Learning Model with Enhanced
             Sensitivity and Generalization in Ames Mutagenicity Prediction},
  author  = {Umansky, Tyler J. and Woods, Virgil A. and Russell, Sean M.
             and Haders, Daniel J.},
  journal = {Chemical Research in Toxicology},
  volume  = {39},
  number  = {10},
  pages   = {1946--1956},
  year    = {2026},
  doi     = {10.1021/acs.chemrestox.6c00082}
}
```

<div align="center">
  <br>
  AmesNet is built on <strong>GALILEO</strong>, the platform behind Model Medicines' own pipeline.
  <br>
  <a href="https://modelmedicines.com">modelmedicines.com</a>
</div>
