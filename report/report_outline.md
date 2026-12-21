# Report outline

## Introduction

- Tuberculosis is an infectious disease requiring timely triage.
- WHO 2021 guidance includes chest radiography and computer-aided detection.
- Kyrgyzstan context, without unsupported country-specific claims.
- Triage aid, not diagnosis.
- Research questions 1, 2 and optional 3.

## Related work

Select 3 to 5 papers after title, author, venue and DOI verification.

Already verified sources:

- Liu et al., 2020 CVPR, TBX11K dataset and preliminary framework.
- Liu et al., 2023 TPAMI, SymFormer extension.
- Lakhani and Sundaram, 2017 Radiology, deep learning TB classification.
- WHO, 2021 screening guidelines.
- Cohen et al., 2021 arXiv, TorchXRayVision pretrained models.
- Zech et al., 2018 PLOS Medicine, pneumonia model tested across hospitals.
- DeGrave et al., 2021 Nature Machine Intelligence, shortcuts in COVID-19 models.

Do not repeat paper values as project results.

## Data

- TBX11K official README and license.
- 11,200 images in the complete dataset, 8,400 of them with public labels.
- Public train 6,600 and public val 1,800. Public val is used as the final test set.
- Binary labels.
- 30 images with both active and latent TB excluded.
- tb1199.png excluded because it has no annotation.
- No closed test labels are used.

## Methods

- Fixed 42 seed.
- Stratified 15 percent tuning split from official train.
- ResNet-18 and EfficientNet-B0.
- Third version: ResNet-50 pretrained on chest X-rays, and averages of models.
- Weighted cross-entropy and weighted sampler.
- First model: rotation, brightness and contrast, threshold for 90 percent sensitivity on the tuning split.
- Second model: added sources, stronger augmentation, threshold for 95 percent sensitivity in each tuning group.
- ROC-AUC checkpoint selection.
- Bootstrap confidence interval.
- Grad-CAM pointing game, compared with the hit rate of a random point.
- Optional YOLO, trained without horizontal flips.

## Results

Use tables and figures only after Colab results exist.

- Tuning table for four model/balance combinations.
- Final sensitivity and specificity table.
- ROC plot with WHO point.
- Confusion matrix.
- Specificity separately for healthy and for sick non-TB images.
- Missed TB gallery.
- First model on 576 images from other sources.
- Duplicate search between training and test images: identical images found in TBX11K train and val, left out of the third model's tests.
- First and second model on the same external test images, Montgomery as the main test.
- Shortcut tests from notebook 08.
- Grad-CAM good and bad examples.
- Pointing-game hit rate.
- Optional YOLO mAP50 and hit rate of the most confident box.

## Discussion and limitations

- Generalization from public data is unknown.
- The external test failed: discuss why the internal ROC-AUC is misleading.
- The second threshold rule was added after the final test and is reported separately.
- No Kyrgyzstan validation.
- 512-pixel input.
- Single data source.
- Radiologist boxes are used as localization references.
- Healthy and sick-but-non-TB groups may not represent clinical deployment.
- The model is binary and cannot classify other lung disease.
- Threshold selection tradeoff.
- Only about 190 TB images in the final test, so sensitivity has a wide margin of error.

## Conclusion

Answer only what the measured test results support.
