# Tuberculosis detection on chest X-rays

This repository contains a Colab-oriented research project for binary tuberculosis triage using TBX11K. It includes classification, final held-out evaluation, Grad-CAM, optional YOLO lesion detection, and an educational Gradio demo.

This project is not a medical diagnosis. It must not replace clinical assessment or confirmatory tuberculosis testing.

## Study setup

- Primary binary target: active or latent TB versus healthy or sick-but-non-TB.
- Official TBX11K train split: tuning split plus training split.
- Official TBX11K val split: final held-out test split.
- The official test split is not included and has no public labels.
- Active and latent TB images from the official public splits are excluded before the binary experiment.
- Images containing both active and latent TB are excluded as specified by the documented dataset issue.
- Horizontal flips are not used because chest anatomy is not symmetric.

## Local validation

PyTorch and torchvision are not bundled in this repository. Install dependencies:

```text
python -m pip install -r requirements.txt
python scripts/make_fake_dataset.py
python -m pytest -q
```

The fake dataset is stored only under `.test-data/` and is ignored by Git.

## Google Colab

1. Open the notebooks in order from `notebooks/`.
2. In Colab, select a T4 GPU runtime.
3. Mount Google Drive when prompted.
4. Paste the HTTPS GitHub URL of this repository.
5. Run notebook 01 to download TBX11K into `MyDrive/tb_data` and verify README, lists, folder counts, annotation samples and documented counts.
6. Run notebook 02 for training. It trains ResNet-18 and EfficientNet-B0 under weighted loss and weighted sampling. It saves checkpoints and tuning predictions to Drive.
7. Run notebook 03 only once for the official val split.
8. Run notebook 04 for Grad-CAM.
9. Optionally set `yolo.enabled: true` and run notebook 05.

The archive and all model outputs remain in Google Drive. No dataset or model weights are committed.

## Configuration

Edit `configs/config.yaml` for paths, seeds, split fraction, models, image size, training settings and target sensitivity.

## Outputs

- `project_outputs/checkpoints/`
- `project_outputs/metrics/`
- `project_outputs/figures/`
- `project_outputs/gradcam/`
- `project_outputs/yolo/`
- `project_outputs/split_manifest.json`
- `project_outputs/training_summary.json`
- `project_outputs/official_val_metrics.json`

## Citation

- Liu, Yun, et al. "Rethinking Computer-Aided Tuberculosis Diagnosis." CVPR, 2020.
- Liu, Yun, et al. "Revisiting Computer-Aided Tuberculosis Diagnosis." IEEE TPAMI, 2023. DOI: 10.1109/TPAMI.2023.3330825.
- World Health Organization. "Consolidated Guidelines on Tuberculosis: Module 2: Screening." 2021.

## Report outline

### Introduction

Describe the clinical motivation, triage role, Kyrgyzstan context, research questions and scope.

### Related work

Use verified papers only. Candidate anchors:

- Lakhani and Sundaram, "Deep Learning at Chest Radiography: Automated Classification of Pulmonary Tuberculosis by Using Convolutional Neural Networks," Radiology, 2017, DOI 10.1148/radiol.2017162326.
- Liu et al., CVPR TBX11K paper, 2020.
- Liu et al., TPAMI TBX11K and SymFormer paper, 2023.
- World Health Organization 2021 TB screening guidelines.

Add only papers checked for the exact title and publication record before citation.

### Data

Document archive source, licensing, public split counts, missing annotation, excluded dual-category cases, and the final public val split used only at the end.

### Methods

Describe the binary label rule, tuning split, transfer learning, ResNet-18, EfficientNet-B0, augmentation, imbalance strategies, checkpoint selection, threshold selection and Grad-CAM.

### Results

Report each model and balancing strategy. Include tuning ROC-AUC, final ROC-AUC with bootstrap interval, sensitivity, specificity, confusion matrix, WHO threshold, pointing-game hit rate and optional YOLO mAP50.

### Discussion and limitations

Discuss single-source data, 512-pixel downsampling, no external validation, no Kyrgyzstan validation, retrospective public data, radiologist-box limitations and the fact that a TB-only model does not classify other lung diseases.

### Conclusion

Answer the three research questions exactly as supported by the results. Separate demonstrated performance from clinical usefulness.
