# Group08 – CSE475 Machine Learning Project (Fall 2026)
### Breast Tumour Classification (Benign vs Malignant) on BUSI-WHU Ultrasound Images – Track 3 (CNN + Attention)

| | |
|---|---|
| **Members** | Maharun Nesa Tanni (2023-1-60-190), Kh. Tania Akter Tamanna (2023-2-60-070) |
| **Dataset** | BUSI-WHU Breast Cancer Ultrasound Image Dataset (Mendeley Data, DOI 10.17632/k6cpmwybk3.3, CC BY 4.0) |
| **Data** | 927 ultrasound images, 816 patients: 560 benign (60.4%), 367 malignant (39.6%) |
| **Task** | Binary image classification; patient-wise splits (no patient appears in train and test) |
| **Repository** | https://github.com/2023-1-60-190-netizen/Group08_BUSI_WHU_CSE475 |

---

## Final model

**DenseNet121 + channel attention** (ImageNet-pretrained DenseNet121 with a squeeze-and-excitation style channel-attention block after each of the four dense blocks).

- Weights: `models/Group08_BUSIWHU_best.pth` (about 30 MB), settings in `models/best_config.json`, labels in `models/label_map.json` (0 = benign, 1 = malignant).
- Training: learning rate 3e-4 (new layers 1.5e-3), dropout 0.5, AdamW, class-weighted loss, augmentation, early stopping, test-time augmentation (average of image and mirror image).
- Chosen because it has the best mean score of all variants in 5-fold patient-wise cross-validation.

### Final model performance (real, leakage-free)

**5-fold patient-wise cross-validation** (mean ± standard deviation over 5 folds, all 927 images)

| Metric | Final model | Plain DenseNet121 (best baseline) |
|---|---|---|
| **Accuracy** | **79.8% ± 3.1** | 78.5% ± 3.0 |
| **Macro-F1** | **78.4% ± 3.4** | 77.1% ± 2.5 |
| **ROC-AUC** | **86.0% ± 2.7** | 85.1% ± 2.0 |
| PR-AUC | 83.5% ± 3.9 | 82.1% ± 4.2 |
| Malignant recall (sensitivity) | 69.4% ± 7.6 | 69.4% ± 7.5 |
| Benign recall (specificity) | 86.8% ± 4.0 | 84.0% ± 8.6 |

**Separate hold-out test set** (149 images, 3 seeds, mean ± sd)

| Model | Accuracy | Macro-F1 | ROC-AUC | Malignant recall |
|---|---|---|---|---|
| **Final: DenseNet121 + channel attention** | 78.5% ± 1.8 | 75.8% ± 2.4 | 79.4% ± 2.1 | 69.4% ± 8.9 |
| Best baseline: DenseNet121 (plain) | 79.2% ± 2.9 | 76.7% ± 3.8 | 82.9% ± 1.8 | 71.4% ± 10.2 |
| First model (Task 2): CBAM-ResNet50 | 74.3% ± 1.5 | 72.5% ± 1.1 | 80.8% ± 2.5 | 74.8% ± 8.5 |

**Honest reading of the result**
- About **8 in 10 images are classified correctly** (79.8% accuracy in cross-validation). The model finds about 7 in 10 malignant cases.
- The final model is clearly better than our first model of Task 2 (McNemar test, p = 0.024).
- Compared with plain DenseNet121 the gain is small and **not statistically significant** (paired t-test p = 0.123, Wilcoxon p = 0.0625, McNemar p = 0.327). On the hold-out test set the two are equal within noise.
- Scores are kept honest on purpose: patient-wise splits, no test data in tuning, no image statistics fitted on test data. A score near 99% would indicate patient leakage, not a better model.

---

## Results of every task (all numbers are real outputs of the notebooks)

### Task 1 – Data analysis
- 927 grayscale images with tumour masks; 38 patients have 2–9 images, so every split is by patient.
- Class balance 60.4% benign / 39.6% malignant (ratio 1.53 : 1) → macro-F1 and per-class recall are used.
- Image sizes vary (243–2400 px wide) and pixel scale varies (57–480 pixel/cm) → images are resized with padding.
- Malignant tumours are larger (median area 1.25 cm² vs 0.56 cm²) and slightly less convex.

### Task 2 – Baselines and first attention model (split 629 / 149 / 149, 3 seeds)

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| SimpleCNN (from scratch) | 66.2% ± 3.9 | 58.8% ± 3.4 | 64.0% ± 5.0 |
| ResNet50 | 80.5% ± 2.9 | 77.6% ± 3.6 | 81.1% ± 6.0 |
| DenseNet121 (best baseline) | 80.5% ± 1.8 | 78.6% ± 2.0 | 83.7% ± 0.4 |
| EfficientNet-B0 | 77.9% ± 2.9 | 75.7% ± 2.5 | 82.0% ± 0.7 |
| CBAM-ResNet50 (first model) | 76.3% ± 0.8 | 72.8% ± 2.4 | 81.0% ± 2.9 |

The first attention model matched plain ResNet50 (macro-F1 72.8% vs 72.7%) and stayed below DenseNet121.

### Task 3 – Improvement, 5-fold cross-validation, significance test, explainability

Ablation (5-fold patient-wise CV, mean ± sd):

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| **DenseNet121 + channel attention (final)** | **79.8% ± 3.1** | **78.4% ± 3.4** | **86.0% ± 2.7** |
| DenseNet121 (plain) | 78.5% ± 3.0 | 77.1% ± 2.5 | 85.1% ± 2.0 |
| DenseNet121 + spatial attention | 78.3% ± 5.7 | 76.9% ± 5.3 | 85.4% ± 3.9 |
| DenseNet121 + CBAM (channel + spatial) | 76.7% ± 4.4 | 75.1% ± 3.9 | 83.5% ± 3.8 |
| DenseNet121 (plain, no augmentation) | 77.4% ± 2.2 | 75.9% ± 2.1 | 83.9% ± 2.7 |
| ResNet50 (plain) | 76.3% ± 3.7 | 75.2% ± 4.0 | 83.2% ± 3.9 |
| CBAM-ResNet50 (Task 2 model) | 76.4% ± 1.5 | 75.3% ± 1.5 | 83.2% ± 3.4 |

- **Tuning:** learning rate 3e-4 and dropout 0.5 were best on inner validation (macro-F1 81.6% vs 78.8% for the default).
- **Significance tests:** final model vs plain DenseNet121: not significant. Final model vs Task 2 first model: significant (McNemar p = 0.024).
- **Related work:** no cited paper reports benign-vs-malignant classification on BUSI-WHU, so published numbers (on other data) are not directly comparable. We compare with the same model families re-implemented on the same folds.
- **Explainability (Grad-CAM and LIME):** Grad-CAM puts about 2.1 times more heat on the tumour than a random map; the model also uses surrounding tissue and misses small malignant lesions.

---

## Repository layout
```
Group08_BUSI_WHU_CSE475/
  README.md
  report/
    task1/Group08_BUSIWHU_task1_report.pdf
    task2/Group08_BUSIWHU_task2_report.pdf
    task3/Group08_BUSIWHU_task3_report.pdf          (final report)
  code/
    task1/Group08_BUSIWHU_task1_eda.ipynb            + eda_outputs/
    task2/Group08_BUSIWHU_task2_baselines.ipynb
    task2/Group08_BUSIWHU_task2_proposed_model.ipynb  + task2_outputs/
    task3/Group08_BUSIWHU_task3_improvement_ablation.ipynb
    task3/Group08_BUSIWHU_task3_explainability.ipynb  + task3_outputs/
  related_work/
    Group08_BUSIWHU_related_work_table.pdf (+ .csv)
    papers/                                          (5 paper PDFs)
  models/
    Group08_BUSIWHU_best.pth                         (FINAL MODEL: DenseNet121 + channel attention)
    best_config.json, label_map.json
    Group08_BUSIWHU_xai_densenet121_plain.pth        (plain DenseNet121 used only for Grad-CAM / LIME)
```

## How to run (Kaggle notebook, GPU on, Internet on, dataset attached)
1. `code/task1/...task1_eda.ipynb` – Run All.
2. `code/task2/...task2_baselines.ipynb`, then `...task2_proposed_model.ipynb`.
3. `code/task3/...task3_improvement_ablation.ipynb` (about 1 hour; results are saved after every run, so it resumes if stopped), then `...task3_explainability.ipynb` (add the first notebook's output as an input to load the final model).
4. Everything needed (`torch`, `torchvision`, `scikit-learn`, `scikit-image`, `scipy`, `pandas`, `seaborn`) is preinstalled on Kaggle. Grad-CAM and LIME are implemented inside the notebook.

## Load the final model
```python
import torch
ck = torch.load('models/Group08_BUSIWHU_best.pth', map_location='cpu')
cfg = ck['config']          # {'attention': 'channel', 'dropout': 0.5, ...}
# build_densenet(...) is defined in code/task3/Group08_BUSIWHU_task3_improvement_ablation.ipynb
model, _ = build_densenet(cfg['attention'], cfg['dropout'])
model.load_state_dict(ck['state_dict']); model.eval()
# input: grayscale image, letterboxed to 224x224, 3 channels, ImageNet mean/std; output: [benign, malignant]
```
