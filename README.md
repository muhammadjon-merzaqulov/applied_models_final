# Applied Models: Gen Z Social Media Analysis

Supervised regression and unsupervised clustering notebooks exploring social-media usage, a mental-health-score target, and behavioral patterns. This is an educational analysis; its model scores do not establish causation or clinical validity.

## Explore the work

- [Supervised notebook](GenZ_health_score%28Supervised%29.ipynb): feature preparation, regression models, hyperparameter searches, and model comparison.
- [Unsupervised notebook](GenZ_beahaviour%28Unsupervised%29.ipynb): scaling, PCA, t-SNE, K-Means, DBSCAN, and hierarchical clustering.
- [Project report](Applied_Muhammadjon_Merzaqulov.pdf): the recorded project write-up.

## Setup

Use Python 3.10 or newer and a virtual environment:

```bash
git clone https://github.com/muhammadjon-merzaqulov/applied_models_final.git
cd applied_models_final
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

On Windows, activate with `.venv\\Scripts\\activate`. Select the environment's Python kernel when opening a notebook.

## Dataset prerequisite

The source workbook, `genz_social_media_usage.xlsx`, is not included in this repository. Both notebooks currently load it from an author-specific Google Drive/Colab path. Obtain the authorized source workbook and edit each notebook's `pd.read_excel(...)` path to your local file before running its cells. Installing dependencies alone will not make the notebooks fully reproducible.

The supervised target is `mental_health_score`. Preserve the original schema and review preprocessing assumptions before substituting another dataset. A new data source can change the validity of the analysis and its results.

## Execution and compatibility

Run cells in order from a fresh kernel. The unsupervised notebook currently samples 10,000 rows; some original captions mention larger samples. The workbook must contain enough rows for its sampling steps, and clustering and model searches may take substantial time and memory.

The core requirements use scikit-learn 1.5 or newer. The t-SNE call uses `max_iter`, and the histogram gradient boosting fallback only searches parameters supported by that estimator. LightGBM and XGBoost are optional imports; they are not installed by the core requirements. Optional packages change which model branches run.

Notebook outputs and the PDF are preserved historical results, not newly reproduced results for the installed environment. The source dataset is absent, so compatibility smoke tests do not validate the complete analysis, its evaluation design, or reported metrics. Re-run and review the analysis before relying on those metrics.

## Focused compatibility checks

```bash
python -m unittest discover -s tests -v
```

These tests extract the actual notebook estimator calls and search-space definitions, then fit tiny synthetic datasets. They catch incompatible parameters without loading the absent workbook or retraining the recorded analysis.
