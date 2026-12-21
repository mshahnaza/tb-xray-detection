# Tuberculosis detection on chest X-rays

Final project for the course "AI and Deep Learning". The classifier separates TB from non-TB chest X-rays in the public TBX11K dataset. Grad-CAM shows where the model looks, and an optional YOLO detector draws lesion boxes.

Educational project, not a diagnosis. Confirmatory TB testing is always required.

## Questions

1. Does the classifier reach the WHO minimum for a TB triage test: sensitivity of at least 90% with specificity of at least 70%?
2. Do the Grad-CAM heatmaps point at the regions boxed by radiologists?
3. Optional: how well does YOLO find the lesions (mAP50), compared with the heatmaps?

## Results of the first model

These numbers belong to the first version of the training. Its metrics, plots and executed notebooks are in `results/first_model`. The later versions are described below.

The selected model is EfficientNet-B0 with a weighted loss. The threshold (0.960) was chosen on the tuning split before the test.

| Test images | ROC-AUC | Sensitivity | Specificity |
| --- | --- | --- | --- |
| TBX11K final test, 1793 images | 0.9998 | 83.4% | 100% |
| Other sources, 576 images | 0.517 | 33.5% | 65.1% |

The WHO minimum was not reached. The model separates TB almost perfectly inside TBX11K and is close to guessing on images from Montgomery, Shenzhen, DA and DB. It must not be used on images from outside TBX11K. A second threshold rule, added after the final test, did not solve this: 85.3% sensitivity with 23.7% specificity on the other sources.

The Grad-CAM peak falls inside a radiologist box in 19.7% of the TB images, against 9.6% expected for a random point. For the YOLO detector, mAP50 is 0.636 and the center of its most confident box is inside a radiologist box in 79.3% of the TB images.

Notebook 08 looks for the reason behind the gap between the two tests. In TBX11K five simple numbers per image (brightness, contrast, sharpness, share of black pixels, file size) already separate TB from non-TB with an ROC-AUC of 0.853 on the tuning split, without any neural network. Covering the lesion lowers the median TB score of the first model about as much as covering another area of the same size.

## Second version of the training

- Shenzhen, DA and DB images are added to training and tuning. Their `val` folders are kept for testing.
- Montgomery is used only for testing, as a source the model has never seen.
- Brightness, contrast, sharpness, resolution and framing are varied at random during training.
- The checkpoint is chosen by the mean ROC-AUC over the sources in the tuning set.
- The threshold keeps at least 95% sensitivity on the tuning images, both for TBX11K and for the other sources.

These choices were made after the first test results were known, so the TBX11K test split is no longer a fresh test for the second model.

EfficientNet-B0 was selected again, with a threshold of 0.681. Both models were compared on the same images, which were not used for training or tuning of the second model. The executed notebooks are in `results/second_model`.

| Test images | First model, ROC-AUC | Second model, ROC-AUC | Sensitivity | Specificity | WHO minimum |
| --- | --- | --- | --- | --- | --- |
| Montgomery, 73 images | 0.595 | 0.890 (0.80 to 0.96) | 74.2% | 85.7% | no |
| Shenzhen, 163 images | 0.405 | 0.959 (0.92 to 0.99) | 93.6% | 82.4% | yes |
| DA and DB, 88 images | 0.622 | 0.912 (0.83 to 0.97) | 82.5% | 91.7% | no |

Sensitivity and specificity are those of the second model. The ranges are 95% intervals. Montgomery is the only source the second model had never seen.

## Third version

A ResNet-50 that was already trained on chest X-rays (TorchXRayVision weights) is trained next to the two earlier models. Averages of the models are also compared. The best choice on the tuning images is kept, and it may still be the second model.

The average of EfficientNet-B0 and the chest X-ray ResNet-50 was selected (tuning ROC-AUC 0.985), with a threshold of 0.515. The executed notebooks, metrics and plots are in `results/third_model`.

| Test images | ROC-AUC | Sensitivity | Specificity | WHO minimum |
| --- | --- | --- | --- | --- |
| Montgomery, 73 images | 0.909 (0.83 to 0.97) | 61.3% (19 of 31) | 95.2% (40 of 42) | no |
| Shenzhen, 163 images | 0.967 (0.93 to 0.99) | 94.9% | 83.5% | yes |
| DA and DB, 86 images | 0.918 (0.84 to 0.98) | 87.5% | 91.3% | no |
| TBX11K final test, 1755 images | 0.995 (0.992 to 0.998) | 93.3% (180 of 193) | 98.7% | yes |

The ROC-AUC is a little higher than for the second model on every source, but the intervals overlap, so the two models cannot be told apart on these images. On Montgomery the third model finds fewer TB cases at its threshold (19 against 23 of 31) and raises fewer false alarms (2 against 6 of 42). The TBX11K test was used before, so its numbers are the least reliable of these. The Grad-CAM peak falls inside a radiologist box in 85.5% of the TB images, against 9.6% for a random point and 19.7% for the first model.

Notebook 08 with the third model, on 84 TB images of the tuning split: covering the lesion lowers the median TB score from 4.66 to 1.12, while covering another area of the same size lowers it only to 4.31. For the first model both changes were about the same. With the lesion covered, 85.7% of these images are still called TB at a score of 0.5, so the lesion is not the only thing the model uses.

The same notebook shows how strong the hints in TBX11K are. A small ResNet-18 trained only on the outer frame of the image, with the lungs blacked out, separates TB on the tuning split with an ROC-AUC of 0.983. Trained on 16x16 pixel copies, where lesions cannot be seen, it reaches 0.978. High scores inside TBX11K therefore say little about whether a model has learned the disease.

Montgomery was seen twice before this version, so it is a slightly weaker test than it was for the second model.

## Data rules

- TB means active or latent TB. Non-TB means healthy or sick with something else.
- The official train split is divided into training (85%) and tuning (15%), stratified by label, seed 42.
- The official val split is the final test set. Each model is evaluated on it once, after its settings are fixed.
- Excluded: `tb1199.png` (no annotation) and the 30 images that contain both active and latent TB. Images with only one TB type are kept.
- No horizontal flips, because the chest is not symmetric.
- Some images appear in both the official train and val splits under different names: 38 identical files in the TBX11K sick group and 2 in DA and DB. Notebook 07 finds them, and they are left out of the tests of the third model. The first and second model were tested with them included. A few more pairs in the sick group look the same but are not identical files, and they were not removed.

## Running in Google Colab

Open each notebook in Colab: File, Open notebook, GitHub, `mshahnaza/tb-xray-detection`. Then Runtime, Run all.

| Notebook | What it does | GPU |
| --- | --- | --- |
| 01_data_download_and_check | downloads the data to Drive and checks the counts | no |
| 02_classification | trains ResNet-18, EfficientNet-B0 and a ResNet-50 that already knows chest X-rays, then picks the best model or average on the tuning images | T4, longest step |
| 03_evaluation | final test: ROC, sensitivity, specificity, missed cases | T4 |
| 04_gradcam | heatmaps and the pointing game | T4 |
| 05_detection_yolo | optional lesion detector | T4, long |
| 06_demo | Gradio app | optional |
| 07_external_check | looks for duplicates between training and test images, then compares the first and the new model on images from other sources | T4 |
| 08_shortcut_check | tests what the model really looks at | T4 |

Every notebook can be started in a new session. It mounts Drive, pulls the code and extracts the images again if needed. After a disconnect, run all cells again: training continues from the last finished epoch.

The `results` folder of this repository holds the metrics and plots of the real run. In Colab, results are written to `MyDrive/tb_data/project_outputs_v2`, in the folders `checkpoints`, `metrics`, `figures` and `gradcam`. The first model and YOLO stay in `project_outputs`.

## Code

- `configs/config.yaml`: all paths and settings
- `src/download.py`: download and extraction
- `src/dataset.py`: split lists, boxes, count check, exclusions, image loading
- `src/model.py`: ResNet-18, EfficientNet-B0, the chest X-ray ResNet-50 and model averaging
- `src/train.py`: training, checkpoints, model choice
- `src/evaluate.py`: threshold, metrics, plots
- `src/duplicates.py`: search for the same picture in training and test images
- `src/external.py`: check on the Montgomery, Shenzhen, DA and DB images
- `src/shortcuts.py`: covered lesions, image frames and simple image properties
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
- Dataset: https://github.com/yun-liu/Tuberculosis, CC BY 4.0 according to the project description. The annotation files inside the archive name CC BY-NC-SA 2.0, so treat the images as non-commercial.
- Cohen et al. TorchXRayVision: A library of chest X-ray datasets and models. arXiv 2111.00595. Pretrained ResNet-50: https://github.com/mlmed/torchxrayvision
- Zech et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. PLOS Medicine 2018. DOI 10.1371/journal.pmed.1002683.
- DeGrave et al. AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence 2021. DOI 10.1038/s42256-021-00338-7.
