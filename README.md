# Group08 – CSE475 Machine Learning Project (Fall 2026)

**Repository:** Group08_BUSI_WHU_CSE475  
**Dataset:** BUSI-WHU Breast Cancer Ultrasound Image Dataset  
Source: Mendeley Data, V3, DOI 10.17632/k6cpmwybk3.3 (CC BY 4.0), Renmin Hospital of Wuhan University  
**Track:** Track 3 – CNN + Attention  
**Members:** Maharun Nesa Tanni (2023-1-60-190), Kh. Tania Akter Tamanna (2023-2-60-070)  
**Problem type:** Binary image classification (benign vs malignant) with tumour masks (927 images: 560 benign, 367 malignant; 816 patients)

## Repository layout
```
Group08_BUSI_WHU_CSE475/
  README.md
  report/
    task1/Group08_BUSIWHU_task1_report.pdf
    task2/Group08_BUSIWHU_task2_report.pdf
    task3/Group08_BUSIWHU_task3_report.pdf     (final report; .docx also included)
  code/
    task1/Group08_BUSIWHU_task1_eda.ipynb            + eda_outputs/
    task2/Group08_BUSIWHU_task2_baselines.ipynb
    task2/Group08_BUSIWHU_task2_proposed_model.ipynb  + task2_outputs/
    task3/Group08_BUSIWHU_task3_improvement_ablation.ipynb
    task3/Group08_BUSIWHU_task3_explainability.ipynb  + task3_outputs/
  related_work/
    Group08_BUSIWHU_related_work_table.pdf (+ .csv)
    papers/                                   (5 paper PDFs)
  models/
    Group08_BUSIWHU_best.pth                  (DenseNet121 + channel attention, 30 MB)
    Group08_BUSIWHU_xai_densenet121_plain.pth (plain DenseNet121 used for Grad-CAM / LIME)
    best_config.json, label_map.json
```

## How to run (Kaggle notebook, GPU on, Internet on, dataset attached)
1. Task 1: `code/task1/Group08_BUSIWHU_task1_eda.ipynb` (Run All).
2. Task 2: run `..._task2_baselines.ipynb`, then `..._task2_proposed_model.ipynb` (add the baseline notebook output as an input to compare with all baselines).
3. Task 3: run `..._task3_improvement_ablation.ipynb` (about 1 hour; results are saved after every run and it resumes if stopped), then `..._task3_explainability.ipynb` (add the first notebook's output as an input so it loads `Group08_BUSIWHU_best.pth`).
4. Everything needed (`torch`, `torchvision`, `scikit-learn`, `scikit-image`, `scipy`, `pandas`, `seaborn`) is preinstalled on Kaggle. Grad-CAM and LIME are implemented inside the notebook.

## Key results
**Task 1 (EDA).** 927 grayscale images with masks; benign 60.4% / malignant 39.6%; 38 patients have 2–9 images, so all splits are patient-wise.

**Task 2.** Patient-wise split 629 / 149 / 149, 3 seeds. Macro-F1: SimpleCNN 0.588, ResNet50 0.776, DenseNet121 0.786 (best baseline), EfficientNet-B0 0.757. First model CBAM-ResNet50: 0.728 (no gain from attention).

**Task 3.** 5-fold patient-wise cross-validation (mean ± sd):

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| DenseNet121 (plain) | 0.785 ± 0.030 | 0.771 ± 0.025 | 0.851 ± 0.020 |
| **DenseNet121 + channel attention (final)** | **0.798 ± 0.031** | **0.784 ± 0.034** | **0.860 ± 0.027** |
| DenseNet121 + spatial attention | 0.783 ± 0.057 | 0.769 ± 0.053 | 0.854 ± 0.039 |
| DenseNet121 + CBAM | 0.767 ± 0.044 | 0.751 ± 0.039 | 0.835 ± 0.038 |
| ResNet50 (plain) | 0.763 ± 0.037 | 0.752 ± 0.040 | 0.832 ± 0.039 |
| CBAM-ResNet50 (Task 2 model) | 0.764 ± 0.015 | 0.753 ± 0.015 | 0.832 ± 0.034 |

- Channel attention beats plain DenseNet121 in 5 of 5 folds but the difference is not significant (paired t-test p = 0.123, Wilcoxon p = 0.0625, McNemar p = 0.327). Spatial attention and CBAM do not help.
- The final model is significantly better than the first model of Task 2 (McNemar p = 0.024).
- Related work: no cited paper reports benign-vs-malignant classification on BUSI-WHU, so published numbers are not directly comparable; the fair comparison uses re-implemented model families on the same folds.
- Explainability (Grad-CAM, LIME): Grad-CAM heat on the tumour is 2.07 times the chance level; the model also uses surrounding tissue and misses small malignant lesions.
