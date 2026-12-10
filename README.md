# Customer Satisfaction ML: Train Passengers

> Predicts whether a train passenger is satisfied from their service ratings and trip details, comparing logistic regression, a decision tree and a random forest.

![Python](https://img.shields.io/badge/python-3.13-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange)

## TL;DR
- **Problem:** a train company wants to know which passengers are satisfied without asking them directly, to target promotions and improve retention. Binary classification on 129,880 passengers.
- **Approach:** EDA, stratified train/test split first, then imputation, correlation-based feature selection and outlier removal fitted on the training set only; three models tuned with randomized search followed by grid search, both with 5-fold cross-validation.
- **Result:** the random forest reaches **0.960 accuracy** and **0.994 ROC AUC** on 32,470 held-out passengers, against 0.566 for a majority-class baseline.
- **Stack:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter.

<img src="Images/ROC_Curves.png" alt="ROC curves of the three tuned models on the test set" width="700">

## Data
`trains.csv`: 129,880 passengers x 25 columns, provided by the Artificial Intelligence and Machine Learning course at LUISS Guido Carli (2023-2024). It is **not redistributed** in this repository; to run the notebook, place the file at `data/raw/trains.csv`.

- **Target:** `Satisfied` (Y/N), 43.4% satisfied.
- **Features:** 14 service ratings on a 0-5 scale (boarding, WiFi, seat comfort, cleanliness...), age, distance, departure and arrival delay, ticket class (Economy, Smart, Premium), loyalty, gender, travel purpose (work or leisure), plus a ticket ID and a timestamp that are dropped.
- **Missing values:** 393 in `Arrival Delay in Minutes` only.

## Approach
Everything is in [`notebooks/customer_satisfaction.ipynb`](notebooks/customer_satisfaction.ipynb), which is stored with its outputs.

1. **EDA** on the full dataset (distributions, boxplots, correlation matrix). It is exploratory only: nothing computed here is used by the models.
2. **Split first:** 75% train (97,410 rows), 25% test (32,470 rows), stratified on the target, `random_state=42`. Every step below that learns from data is fitted on the training set and applied to the test set.
3. **Preprocessing:**
   - mode imputation (train modes);
   - encoding: binary maps for loyalty, gender, travel purpose and the target; ordinal encoding for ticket class;
   - feature selection: features with an absolute correlation with the target below 0.15 on the training set are dropped (age, gender, both delays, departure/arrival time rating, track location rating), leaving 16 features;
   - outliers: IQR bounds on `Distance` computed on the training set; 2,137 training rows are removed, the test set keeps all its rows;
   - standardisation for logistic regression only, as the first step of a `Pipeline(StandardScaler, LogisticRegression)`, so the scaler is fitted on the training folds only inside cross-validation (trees use unscaled features).
4. **Models:** majority-class baseline, logistic regression, decision tree, random forest. Default models are first compared on a stratified validation split of the training set (validation accuracy: baseline 0.573, LR 0.870, DT 0.941, RF 0.958).
5. **Tuning:** `RandomizedSearchCV` over a wide space (10 iterations), then `GridSearchCV` on a symmetric neighbourhood (best value ±2) of the best random-search parameters, both with 5-fold CV. The number of trees and the number of leaves are kept at the random-search value, since ±2 has no real effect.
6. **Evaluation** on the test set, used once: classification report, confusion matrices, ROC curves, learning curves and feature importance.

## Results
Test set (32,470 passengers, never used for fitting or tuning). Precision, recall and F1 are weighted averages over the two classes, as in the notebook.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Majority class (always "not satisfied") | 0.566 | - | - | - | - |
| Logistic regression | 0.872 | 0.872 | 0.872 | 0.871 | 0.926 |
| Decision tree | 0.956 | 0.956 | 0.956 | 0.956 | 0.991 |
| **Random forest** | **0.960** | **0.960** | **0.960** | **0.960** | **0.994** |

<img src="Images/Confusion_Matrices.png" alt="Confusion matrices of the three models on the test set" width="900">

- The two tree models are far ahead of logistic regression, which suggests non-linear effects and interactions between ratings.
- The random forest is only slightly better than the tuned decision tree, at a much higher training cost: it has fewer false negatives (898 vs 1,036) and almost the same number of false positives (402 vs 398).
- Learning curves: the tuned decision tree has a small train/CV gap (about 0.003); the random forest has a larger one (0.990 vs 0.961) and its CV score is still rising slowly, so it may benefit from more data.

**What drives satisfaction.** Boarding rating, onboard WiFi rating and travel purpose are the three most important features for both tree models; for logistic regression (absolute coefficients on standardised features) the top three are travel purpose, boarding rating and loyalty. The travel-purpose effect is large in the raw data: 58% of work travellers are satisfied against 10% of leisure travellers.

<img src="Images/Features_random_forests.png" alt="Feature importance for the decision tree and the random forest" width="700">

More figures (histograms, boxplots, correlation matrix, learning curves, LR coefficients) are in [`Images/`](Images/) and in the notebook.

## How to run
Tested with Python 3.13.2 on Windows.

```bash
git clone https://github.com/Mturco3/customer-satisfaction-ml.git
cd customer-satisfaction-ml
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
mkdir data\raw                    # macOS/Linux: mkdir -p data/raw; then copy trains.csv into it
cd notebooks
jupyter notebook customer_satisfaction.ipynb
```

Run the notebook from the `notebooks/` folder with the virtual environment activated (the kernel uses the `python` on your PATH). A full run takes about 35 minutes on a laptop with 8 GB of RAM and 4 parallel workers, mostly the random forest searches, and rewrites the 15 figures in `Images/`. On a machine with little free memory, limit the parallel workers before starting (`set LOKY_MAX_CPU_COUNT=4`, macOS/Linux: `export LOKY_MAX_CPU_COUNT=4`). To run it headless instead:

```bash
python -m nbconvert --to notebook --execute customer_satisfaction.ipynb --output customer_satisfaction_run.ipynb
```

## Project structure
```
customer-satisfaction-ml/
├── notebooks/
│   └── customer_satisfaction.ipynb   # full analysis, stored with outputs
├── Images/                           # 15 figures written by the notebook
├── data/raw/trains.csv               # not in the repo (see Data)
├── requirements.txt                  # pinned versions used for the results
└── README.md
```

## Limitations and next steps
- **Tuning:** 10 random-search iterations per model, and the grid searches explore a narrow neighbourhood of the random-search result, so the parameters are a local optimum.
- **Feature selection** uses univariate Pearson correlation with a fixed 0.15 threshold. It ignores non-linear and interaction effects, and the threshold was not tuned.
- **Single split:** one stratified 75/25 split and no confidence intervals on the test metrics.
- **Feature importance** is impurity-based for the trees (biased towards features with many values) and coefficient-based for LR; both describe associations, not causes.
- **Class imbalance** (57% / 43%) is moderate and not corrected.
- **Reproducibility** depends on the course dataset, which is not public here. Results come from the pinned `requirements.txt`; a run on the latest packages (October 2026) gave the same numbers, with deprecation warnings (`penalty=` in `LogisticRegression` is removed in scikit-learn 1.10).
- **Next steps:** a gradient boosting model, permutation importance, and choosing a decision threshold based on the cost of false positives vs false negatives.

## Authors
Group project for the Artificial Intelligence and Machine Learning course, LUISS Guido Carli, 2023-2024:
- Simone Filosofi
- Simone Angelo Meli
- Michele Turco

The 2026 revision (leakage fixes, reproducibility, this README) is by Michele Turco.

## License
No license has been chosen yet.
