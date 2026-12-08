# Brain Tumor Classification from Multimodal Medical Imaging (CT & MRI)

CSAI 496: Selected Topics in AI, Fall 2026

Team: Khadija Swailem (202301222) and Lama Nezar (202300869)

This repository contains a two-stage, leakage-safe deep learning pipeline for brain tumor classification on the Kaggle Brain Tumor Multimodal Image (CT & MRI) dataset. Stage 1 separates Tumor from Healthy scans using CT and MRI together, and Stage 2 classifies Glioma, Meningioma and Pituitary tumors using MRI only. Every experiment is tracked in MLflow, the best model of each stage is registered in the MLflow Model Registry with the alias `champion`, and the champions are explained with LIME.

## Results 
| Stage | Registered champion | Accuracy [95% CI] | Macro F1 [95% CI] | ROC-AUC |
|---|---|---|---|---|
| Stage 1: Tumor vs Healthy (n = 1,331) | ResNet-50 | 0.9925 [0.9872, 0.9962] | 0.9923 [0.9868, 0.9962] | 0.9995 |
| Stage 2: Glioma / Meningioma / Pituitary (n = 353) | GA-weighted ensemble | 0.9320 [0.9008, 0.9575] | 0.9295 [0.8976, 0.9544] | 0.9873 |

The baseline CNN trained from scratch reached a validation macro F1 of 0.8927 (Stage 1) and 0.8339 (Stage 2). Full results, the seed study and the error analysis are in the paper and in the notebook outputs.


## Dataset

Kaggle: `murtozalikhon/brain-tumor-multimodal-image-ct-and-mri` (9,618 images: 4,618 CT and 5,000 MRI). The data are not stored in this repository. On Kaggle, add the dataset to the notebook, and it will be mounted at:

```
/kaggle/input/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri
```

To run elsewhere, download the dataset and change `dataset_path` and `base` in the first configuration cells.

## Setup

The notebook was run on Kaggle with a CUDA GPU (torch 2.11.0 and torchvision 0.26.0, as recorded in the MLflow logs). The extra libraries are installed inside the notebook, or with:

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
torch
torchvision
numpy
pandas
matplotlib
seaborn
scikit-learn
scikit-image
scipy
Pillow
mlflow
optuna
deap
lime
grad-cam
```

## How to run

1. Open `notebooks/selected-final-insa.ipynb` on Kaggle with a GPU and the dataset attached.
2. Run all cells from top to bottom. The order matters: the split is made before any step that learns from the data, and the final test cell must run before the XAI section.
3. Outputs are written to `/kaggle/working`: `mlflow.db`, the `mlruns/` folder, the CSV and PNG evidence files, and the model checkpoints.

## Pipeline

1. **Data audit:** class counts per modality, corrupt files, missing or invalid labels, exact duplicates (MD5, 512 removed) and near-duplicate groups (dHash, Hamming distance of 2 or less, 910 groups).
2. **Split first:** a 70/15/15 split with seed 42, stratified by modality and label, made at near-duplicate group level. Stage 2 inherits the Stage 1 membership, and a cross-stage leakage check returns 0 overlapping files.
3. **Preprocess:** resize to 224 x 224, fixed ImageNet normalization, and augmentation on the training set only. Class weights come from the training labels only.
4. **Baseline:** a 4-block CNN trained from scratch, tuned with Optuna on an inner split of the training set.
5. **Main models:** ImageNet-pretrained EfficientNet-B3, ResNet-50 and EfficientNet-B0 with two-phase training, plus soft-voting ensembles. A DEAP genetic algorithm tunes the hyperparameters and the Stage 2 ensemble weights on validation macro F1.
6. **Register:** the best validation macro F1 per stage becomes `@champion` and the runner-up becomes `@challenger`.
7. **Test once:** the champions are loaded with `models:/<name>@champion` and scored once on the test set, with bootstrap confidence intervals, a seed study (mean ± std over 3 seeds) and an error analysis.
8. **XAI:** LIME on the champions with a global view, local correct and misclassified cases, shortcut checks (region attention, CT vs MRI, brain-removed test) and sanity checks (model randomization, perturbation, LIME seed and training seed stability).

## MLflow tracking and Model Registry

- Tracking store: `sqlite:///mlflow.db`, artifacts in `mlruns/`, experiment `brain-tumor-ct-mri`.
- Registered models: `brain_tumor_stage1_detector` (v1 ResNet-50 `@champion`, v2 Ensemble `@challenger`) and `brain_tumor_stage2_subtype` (v1 Ensemble `@champion`, v2 ResNet-50 `@challenger`).

To browse the runs locally, download `mlflow.db` and `mlruns/` from `/kaggle/working` into one folder and run:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The artifact paths were recorded as `/kaggle/working/mlruns`, so figures and model files only open in the UI if that path exists on your machine. On macOS or Linux you can create it with a link (from the folder that holds `mlruns/`):

```bash
sudo mkdir -p /kaggle && sudo ln -s "$(pwd)" /kaggle/working
```

## Leakage safeguards

- The split is made before transforms, class weights, tuning and training.
- Normalization uses fixed ImageNet constants, and augmentation is used for training only.
- Exact duplicates are removed and near-duplicate groups never cross splits.
- Optuna uses an inner split of the training set, and the GA, the ensemble weights and the champion choice use validation data only.
- The test set is scored once, for the registered champions and the seed checkpoints.


