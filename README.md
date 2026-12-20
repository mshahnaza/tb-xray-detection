# Tuberculosis detection on chest X-rays

Final project for the course "AI and Deep Learning". The classifier separates TB from non-TB chest X-rays in the public TBX11K dataset. Grad-CAM shows where the model looks, and an optional YOLO detector draws lesion boxes.

Educational project, not a diagnosis. Confirmatory TB testing is always required.

## Questions

1. Does the classifier reach the WHO minimum for a TB triage test: sensitivity of at least 90% with specificity of at least 70%?
2. Do the Grad-CAM heatmaps point at the regions boxed by radiologists?
3. Optional: how well does YOLO find the lesions (mAP50), compared with the heatmaps?

## Data rules

- TB means active or latent TB. Non-TB means healthy or sick with something else.
- The official train split is divided into training (85%) and tuning (15%), stratified by label, seed 42.
- The official val split is the final test set. It is used once, after all choices are made.
- Excluded: `tb1199.png` (no annotation) and the 30 images that contain both active and latent TB. Images with only one TB type are kept.
- No horizontal flips, because the chest is not symmetric.

## Running in Google Colab

Open each notebook in Colab: File, Open notebook, GitHub, `mshahnaza/tb-xray-detection`. Then Runtime, Run all.

| Notebook | What it does | GPU |
| --- | --- | --- |
| 01_data_download_and_check | downloads the data to Drive and checks the counts | no |
| 02_classification | trains 4 models and picks the best on the tuning split | T4, longest step |
| 03_evaluation | final test: ROC, sensitivity, specificity, missed cases | T4 |
| 04_gradcam | heatmaps and the pointing game | T4 |
| 05_detection_yolo | optional lesion detector | T4, long |
| 06_demo | Gradio app | optional |
| 07_external_check | tests the finished model on images from other sources | optional |

Every notebook can be started in a new session. It mounts Drive, pulls the code and extracts the images again if needed. After a disconnect, run all cells again: training continues from the last finished epoch.

Results are written to `MyDrive/tb_data/project_outputs`, in the folders `checkpoints`, `metrics`, `figures`, `gradcam` and `yolo`.

## Code

- `configs/config.yaml`: all paths and settings
- `src/download.py`: download and extraction
- `src/dataset.py`: split lists, boxes, count check, exclusions, image loading
- `src/model.py`: ResNet-18 and EfficientNet-B0
- `src/train.py`: training, checkpoints, model choice
- `src/evaluate.py`: threshold, metrics, plots
- `src/external.py`: check on the Montgomery, Shenzhen, DA and DB images
- `src/gradcam.py`: heatmaps and the pointing game
- `src/detection.py`: YOLO training and evaluation
- `app/app.py`: the demo

`requirements.txt` pins the full environment, using the versions installed in Colab on 17 December 2026. `requirements-colab.txt` lists only the packages that the notebooks add, so that the libraries already in Colab stay as they are.

## Local test

```text
python -m pip install -r requirements.txt
python -m pytest
```

The test creates a small fake dataset in a temporary folder and runs every notebook except 06 and the demo app on it, on the CPU.

## Sources

- Liu et al. Rethinking Computer-Aided Tuberculosis Diagnosis. CVPR 2020.
- Liu et al. Revisiting Computer-Aided Tuberculosis Diagnosis. IEEE TPAMI. DOI 10.1109/TPAMI.2023.3330825.
- Dataset: https://github.com/yun-liu/Tuberculosis, license CC BY 4.0.
