# 🏏 PSL Cricket ML

**Machine Learning for T20 match analysis: chase-win prediction and first-innings score estimation.**

This project applies supervised machine learning to Pakistan Super League (PSL) ball-by-ball data. It compares five classification algorithms for estimating whether a team chasing a target will win, and three regression algorithms for estimating a first-innings total. A Streamlit dashboard lets users try match situations, replay test-season chases, and compare model performance.

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.9.1-orange?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Models-8-success" alt="Eight models">
</p>

---

## 1. Project objectives

- Predict the chasing team's chance of winning from the current match situation.
- Estimate the final first-innings total from an over-end match snapshot.
- Compare multiple classification and regression algorithms using a season-based test set.
- Tune model hyperparameters with cross-validation grouped by match.
- Save fitted preprocessing and model pipelines so predictions do not require retraining.
- Present predictions, match replays, metrics, and visualizations in an interactive dashboard.

## 2. Technology stack

| Technology | Purpose |
|---|---|
| Python | Project language |
| pandas, NumPy | Data loading, cleaning, and feature preparation |
| scikit-learn | Preprocessing, model training, tuning, and evaluation |
| Matplotlib | Evaluation graphs |
| Joblib | Saving and loading fitted model pipelines |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Step-by-step experiment and analysis notebook |
| Cricsheet | Source of PSL ball-by-ball JSON data |

## 3. Project structure

```text
PSL-Cricket-ML/
├── app.py                         # Streamlit dashboard
├── train.py                       # Train and evaluate all eight models
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
│
├── data/
│   ├── raw/
│   │   └── psl_json.zip            # Original PSL JSON archive
│   ├── chase.csv                   # Over-end chase snapshots
│   └── innings1.csv                # First-innings snapshots
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, feature lists, and settings
│   ├── data.py                     # JSON processing and season split
│   ├── pipeline.py                 # Preprocessing and GridSearchCV
│   ├── evaluate.py                 # Metrics and graph generation
│   ├── predict.py                  # Load models and make predictions
│   ├── classifiers/
│   │   ├── __init__.py
│   │   ├── logistic_regression.py
│   │   ├── knn.py
│   │   ├── decision_tree.py
│   │   ├── random_forest.py
│   │   └── gradient_boosting.py
│   └── regression/
│       ├── __init__.py
│       ├── linear_regression.py
│       ├── decision_tree.py
│       └── random_forest.py
│
├── models/
│   ├── classification/             # Five trained .joblib pipelines
│   └── regression/                 # Three trained .joblib pipelines
│
├── results/
│   ├── cls_results.csv             # Classification metrics
│   ├── reg_results.csv             # Regression metrics
│   ├── importance.csv              # Grouped feature importance
│   └── figures/                    # Saved evaluation graphs
│
└── notebooks/
    └── PSL_T20_ML_Notebook.ipynb   # Jupyter notebook
```

### What the main files do

- **`train.py`** runs the complete training and evaluation workflow for all eight algorithms. It saves fitted pipelines, metric tables, and graphs.
- **`app.py`** loads the saved pipelines and runs the Streamlit dashboard. It does not train the models every time it starts.
- **`src/data.py`** reads the prepared CSV files and can rebuild them from `data/raw/psl_json.zip` if either prepared CSV is missing.
- **`src/pipeline.py`** creates the numeric/categorical preprocessing pipeline and performs grouped cross-validation and hyperparameter search.
- **`src/predict.py`** loads saved pipelines and prepares the input rows used by the dashboard.
- **`src/classifiers/` and `src/regression/`** keep each algorithm in its own Python file.

## 4. Dataset

### Source

The raw match data is supplied as a Cricsheet PSL JSON archive:

- [Cricsheet PSL JSON download](https://cricsheet.org/downloads/psl_json.zip)
- [Cricsheet website](https://cricsheet.org/)

The project converts ball-by-ball deliveries into over-end snapshots. The prepared CSVs are included, so the project can be trained without downloading or rebuilding the raw data first.

### Included data

| Dataset | Rows | Matches represented | Prediction target |
|---|---:|---:|---|
| `data/chase.csv` | 6,130 | 350 | `chase_win` — whether the chasing team won |
| `data/innings1.csv` | 3,490 | 350 | `final_total` — completed first-innings score |

The data contains 12 season identifiers. The configured evaluation split uses seasons 1–11 for training and season 12 as the held-out test season. In the supplied dataset, season 12 is the 2026 test season.

### Snapshot construction

- A chase snapshot is recorded at completed-over boundaries while the chase is still in progress.
- First-innings snapshots are recorded at completed-over boundaries up to the configured early-innings limit.
- Wides and no-balls do not count as legal balls in the ball counter.
- Matches without a winner, matches without two innings, and super-over matches are excluded from snapshot creation.

## 5. Features and targets

### Classification — chase-win prediction

**Target:** `chase_win` (1 = chasing team won, 0 = chasing team lost).

| Feature group | Features |
|---|---|
| Match situation | `target`, `current_score`, `wickets_lost`, `overs_completed`, `balls_remaining` |
| Run rates | `current_run_rate`, `required_run_rate` |
| Match context | `season`, `batting_team`, `bowling_team`, `venue`, `toss_winner`, `toss_decision` |

### Regression — first-innings total prediction

**Target:** `final_total` (the completed first-innings score).

| Feature group | Features |
|---|---|
| Match situation | `current_score`, `wickets_lost`, `overs_completed`, `balls_remaining` |
| Run rate | `current_run_rate` |
| Match context | `season`, `batting_team`, `bowling_team`, `venue`, `toss_winner`, `toss_decision` |

## 6. Machine learning models

### Classification models

| Model | Python module | Main evaluation focus |
|---|---|---|
| Logistic Regression | `src/classifiers/logistic_regression.py` | Linear classification baseline |
| K-Nearest Neighbours (KNN) | `src/classifiers/knn.py` | Neighbour-based classification |
| Decision Tree | `src/classifiers/decision_tree.py` | Rule-based tree classification |
| Random Forest | `src/classifiers/random_forest.py` | Ensemble of decision trees |
| Gradient Boosting | `src/classifiers/gradient_boosting.py` | Sequential boosting ensemble |

### Regression models

| Model | Python module | Prediction task |
|---|---|---|
| Linear Regression | `src/regression/linear_regression.py` | Estimate first-innings total |
| Decision Tree | `src/regression/decision_tree.py` | Estimate first-innings total |
| Random Forest | `src/regression/random_forest.py` | Estimate first-innings total |

## 7. Training and evaluation workflow

1. Load the prepared chase and first-innings snapshot datasets. If either is missing, rebuild both from the raw JSON archive.
2. Split chronologically by season: seasons 1–11 are the training data and season 12 is the held-out test data.
3. Standardize numeric features with `StandardScaler`.
4. Encode categorical features with `OneHotEncoder(handle_unknown="ignore")`.
5. Tune each model using `GridSearchCV` with five-fold `GroupKFold`, grouping rows by `match_id` so snapshots from one match stay together within a fold.
6. Select classification hyperparameters using F1 and regression hyperparameters using negative mean squared error.
7. Evaluate the selected models on the held-out season and save the complete fitted pipelines with Joblib.
8. Write metric CSV files and evaluation graphs to `results/`.

```mermaid
flowchart TD
    A[Cricsheet PSL JSON] --> B[Build over-end snapshots]
    B --> C[chase.csv and innings1.csv]
    C --> D[Season-based train/test split]
    D --> E[Numeric scaling and categorical encoding]
    E --> F[GridSearchCV with GroupKFold]
    F --> G[Train five classifiers and three regressors]
    G --> H[Evaluate on season 12]
    H --> I[Save Joblib pipelines]
    H --> J[Save metrics and graphs]
    I --> K[Streamlit dashboard]
    J --> K
```

## 8. Model results

The following results are from the included `results/cls_results.csv` and `results/reg_results.csv`, evaluated on the held-out season 12 test set.

### Classification results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7910 | 0.9182 | 0.7389 | 0.8188 | 0.8998 |
| KNN | 0.7775 | 0.9050 | 0.7282 | 0.8071 | 0.8900 |
| Decision Tree | 0.8019 | 0.9032 | 0.7728 | 0.8330 | 0.8958 |
| Random Forest | 0.7558 | **0.9619** | 0.6433 | 0.7710 | 0.9074 |
| **Gradient Boosting** | **0.8046** | 0.9098 | 0.7707 | **0.8345** | **0.9081** |

Gradient Boosting has the highest accuracy and F1 score in the supplied classification results. Random Forest has the highest precision and ROC-AUC is slightly higher for Gradient Boosting than the other classifiers.

### Regression results

| Model | MAE (runs) | RMSE (runs) | R² |
|---|---:|---:|---:|
| **Linear Regression** | **22.771** | **29.727** | **0.3623** |
| Decision Tree | 24.992 | 32.783 | 0.2244 |
| Random Forest | 25.539 | 33.516 | 0.1894 |

Linear Regression has the lowest MAE and RMSE and the highest R² among the included regression models.

### Evaluation graphs

**Classification ROC curves**

![Classification ROC curves](results/figures/roc.png)

**Classification confusion matrices**

![Classification confusion matrices](results/figures/confusion.png)

**Random Forest grouped feature importance**

![Feature importance](results/figures/importance.png)

**Regression model comparisons**

| Linear Regression | Decision Tree | Random Forest |
|---|---|---|
| ![Linear Regression evaluation](results/figures/reg_linear_regression.png) | ![Decision Tree evaluation](results/figures/reg_decision_tree.png) | ![Random Forest evaluation](results/figures/reg_random_forest.png) |

## 9. Streamlit dashboard

Run the dashboard after the trained model files are available. It includes four tabs:

1. **Chase win probability** — choose a classifier and enter the target, current score, wickets, overs, teams, venue, and toss details.
2. **First-innings total** — choose a regression model and enter the current innings situation and match context.
3. **Replay a 2026 match** — view the selected model's estimated chase-win score after each completed over of a test-season match, alongside the actual result.
4. **Model results** — inspect the classification and regression result tables and selected comparison graphs.

The dashboard labels outputs as model estimates. They should not be interpreted as calibrated real-world probabilities or guarantees of match outcomes.

## 10. Installation and execution

### Requirements

- Python 3.11 or a compatible Python version supported by the pinned dependencies.
- Internet access for the initial package installation.
- VS Code is optional; the project can also be run from Command Prompt or PowerShell.

### Step 1 — Open the project folder

Extract the ZIP and open the inner `PSL-Cricket-ML` folder in VS Code. Open a terminal in that folder — the folder containing `train.py` and `requirements.txt`.

### Step 2 — Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 3 — Train all models

```bash
python train.py
```

This runs the eight model searches and saves the trained pipelines under `models/`, metrics under `results/`, and graphs under `results/figures/`. Training may take some time, particularly for the ensemble models.

### Step 4 — Start the dashboard

```bash
python -m streamlit run app.py
```

Streamlit prints a local URL in the terminal (normally `http://localhost:8501`). Open that address in your browser.

### Step 5 — Open the notebook (optional)

Open `notebooks/PSL_T20_ML_Notebook.ipynb` in VS Code with the Jupyter extension or in Jupyter Notebook. The notebook is for exploration and academic demonstration; it is not required to run the training script or dashboard.

## 11. Saved models and generated results

- `models/classification/` contains five fitted classification pipelines.
- `models/regression/` contains three fitted regression pipelines.
- Each `.joblib` file includes both preprocessing and the fitted estimator, so the dashboard applies the same transformations used during training.
- `results/cls_results.csv` and `results/reg_results.csv` contain evaluation metrics and selected hyperparameters.
- `results/importance.csv` contains the grouped Random Forest feature importance values.
- `results/figures/` contains the saved comparison and per-model graphs.

Graph saving uses a save-once rule: if a graph already exists, a later training run does not overwrite it. Delete a graph file manually if you want training to create it again. Set `SHOW_PLOTS = True` in `src/config.py` to also display Matplotlib windows during training.

## 12. Important notes and limitations

- The reported scores describe performance on the included held-out season; they do not guarantee the same performance on future seasons.
- The app's chase calculator uses a 20-over match assumption for its manually entered scenario.
- The model outputs are estimates, not calibrated probabilities.
- Joblib files use Python pickle-based serialization. Only load model files from sources you trust.
- The raw JSON archive and prepared CSVs are both included. The prepared CSVs are used by default to make setup faster.

---

## Academic context

**Course:** Machine Learning Fundamentals (BS Artificial Intelligence)   
**Submitted to:** Ma'am Sania Umer  
**Developed by:** Muhammad Abdullah, Tehseen Akhter, Muhammad Hassan, Usman Nawaz  
**Institution:** Department of Artificial Intelligence, Semester 5
