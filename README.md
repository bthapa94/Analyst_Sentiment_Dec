# Earnings Call Sentiment & Financial Predictors of Class-Action Lawsuits
### Sentiments of analyst questions and the likelihood of class-action lawsuits: A machine learning approach

---

## Overview

This project classifies whether a firm is subject to a securities class-action (CA) lawsuit using:

- **Sentiment scores** extracted from earnings call transcripts (analyst and executive speech) with the Loughran and McDonald (LM) dictionary and FinBERT
- **Firm-level financial variables** (size, leverage, accruals, returns, etc.)

One notebook produces all tables, figures and appendices of the paper and saves them to one Excel workbook.

Run in Google Colab: https://colab.research.google.com/github/bthapa94/Analyst_Sentiment_Class_Actions/blob/main/earnings_call_analysis.ipynb

---

## Repository Structure

```
.
├── earnings_call_analysis.ipynb        # Main notebook (all tables, figures and appendices)
├── README.md                           # This file
├── Financials.csv                      # Financial variables
├── finalca_master_sentiments.xlsx      # Class-action firms
├── finalnonca_master_sentiments.xlsx   # Matched non-class-action firms
└── outputs/                            # Created on run
    ├── Results.xlsx                    # One sheet per table / appendix
    └── *.png                           # Figures 2 and 3, Appendix II and VII figures
```

---

## Input Data Requirements

| File | Required Sheets | Key Columns |
|------|----------------|-------------|
| `finalca_master_sentiments.xlsx` | `Executives`, `Analysts` | `companyid`, sentiment scores |
| `finalnonca_master_sentiments.xlsx` | `Executives`, `Analysts` | `companyid`, sentiment scores |
| `Financials.csv` | — | `companyid`, `DROP`, financial variables |

**Sentiment variables** (Appendix I):

```
positivewordcount_lm, negativewordcount_lm, lm_sentimentscore
positive_score_fin, negative_score_fin, neutral_score_fin
```

**Financial variables** (Appendix III):

```
FPS, log_at, ret, ret_skew, std_ret, sales_growth, BIGN, vol_tot,
accrual_at, NONDISCTONSV, lev, LNMAKTCAP, ROA
```

The same variables are used in every model. Tables report them under the names used in the paper (for example `vol_tot` is `Vol`, `NONDISCTONSV` is `Cons_Accruals`, `accrual_at` is `Disc_Accruals`).

The data files are read from the repository folder. In **Google Colab** the notebook clones the repository automatically.

---

## Panel Descriptions

| Panel | Feature Set | CV Strategy |
|-------|------------|-------------|
| **A** | Financial only (13 features) | StratifiedKFold (K=5) |
| **B** | Executive sentiment + financials (19 features) | StratifiedKFold (K=5) |
| **C** | Analyst sentiment + financials (19 features) | StratifiedKFold (K=5) |
| **D** | Executive and analyst sentiment + financials (25 features) | **StratifiedGroupKFold** (K=5, grouped by `companyid`) |

### Why StratifiedGroupKFold in Panel D?

Panel D combines analyst and executive observations for the same company. Without company-level grouping, the same firm's data could appear in both training and test folds (data leakage). `StratifiedGroupKFold` keeps all rows for a given `companyid` in the same fold while maintaining class balance.

---

## Methodology

### Classifier Benchmarking

All scikit-learn classifiers are evaluated via 5-fold cross-validation. An *overfit filter* retains only models with a train–test accuracy gap ≤ 0.15. AdaBoost results are reported in Table 5 and all compliant classifiers in Appendix V.

**Pipeline per model:**
```
SimpleImputer(mean) → StandardScaler → Classifier
```

### Feature Importance

Permutation importance (20 repeats) of the AdaBoost model in each panel. The top 5 features are reported in Table 6.

### Fine Tuning

AdaBoost is trained and evaluated repeatedly, adding at each step the feature that most improves mean test accuracy, until no feature improves it. This is done for the analyst sentiment + financials model (Table 7) and the financials only model.

### Statistical Significance

Table 8 compares the fold-level test accuracy of the two fine-tuned models on the same five folds with a **paired t-test** (α = 0.10).

### Robustness to Class Imbalance

The matched sample has a CA rate of 50%. Within each fold, only the training data are resampled to 50%, 15%, 10% and 5% positive rates (undersampling of negatives, or oversampling of positives where necessary). The test fold is not resampled. The same folds are used in every scenario. Results are reported with **Balanced Accuracy**, weighted precision, recall and F1, and lawsuit-class precision and recall (Table 9, Appendix VI), and PR-AUC (Appendix VII).

---

## Outputs

`outputs/Results.xlsx` contains one sheet per table:

| Sheet | Contents |
|-------|----------|
| `Table1_PanelA`, `Table1_PanelB` | Sample by year and by industry |
| `Table2_PanelA`, `Table2_PanelB` | Sentiment descriptive statistics |
| `Table3_PanelA`, `Table3_PanelB` | LM and FinBERT classification performance |
| `Table4_PanelA`, `Table4_PanelB` | Welch t-tests |
| `Table5` | AdaBoost, Panels A to D |
| `Table6` | Top 5 features per panel |
| `Table7` | Fine-tuned AdaBoost |
| `Table8` | Paired t-test, fine-tuned models |
| `Table9` | AdaBoost across imbalance scenarios |
| `AppendixII_AUC` | AUC of LM and FinBERT scores |
| `AppendixIII` | Control variable statistics |
| `AppendixIV` | Covariate balance before and after matching |
| `AppendixV` | All compliant classifiers by panel |
| `AppendixVI` | All classifiers across imbalance scenarios |
| `AppendixVII_PR_AUC` | PR-AUC by imbalance scenario |
| `Figures2_3_AUC` | AUC of the Table 5 models |

---

## Dependencies

```
pandas >= 1.5
numpy >= 1.23
scikit-learn == 1.7.2
scipy >= 1.9
matplotlib >= 3.6
xlsxwriter >= 3.0
openpyxl >= 3.0
```

Install with:

```bash
pip install pandas numpy scikit-learn==1.7.2 scipy matplotlib xlsxwriter openpyxl
```

The first cell of the notebook installs these in Colab. Newer scikit-learn versions assign the Panel D folds differently, so Panel D results can differ slightly.

---

## Configuration

Key parameters in **Section 1** of the notebook:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `K` | 5 | Number of CV folds |
| `SEED` | 42 | Global random seed |
| `OVERFIT_THRESHOLD` | 0.15 | Max train–test gap to be "compliant" |

---

## Notebook Sections

| # | Section | Description |
|---|---------|-------------|
| 0 | Setup | Package installs |
| 1 | Data | Load sentiment sheets and financials, drop flagged companies |
| 2 | Table 1, Table 2, Appendix III and IV | Sample, descriptive statistics, covariate balance |
| 3 | Table 3, Table 4, Appendix II | LM and FinBERT performance, t-tests, ROC curves |
| 4 | Table 5 and Appendix V | AdaBoost and all classifiers, Panels A to D |
| 5 | Table 6 | Feature importance |
| 6 | Figures 2 and 3 | ROC curves and AUC |
| 7 | Table 7 and Table 8 | Fine tuning and paired t-test |
| 8 | Table 9, Appendix VI and VII | Class-imbalance scenarios |
| 9 | Save results | Write `Results.xlsx` |

