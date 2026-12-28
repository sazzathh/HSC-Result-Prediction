# Student HSC Result Prediction

Predicts a student's HSC GPA from their SSC result and background information, using a scikit-learn pipeline and a Gradio web interface.

## Dataset

`bangladesh_student_performance.csv` has 2,018 student records.

- **Features (14):** gender, age, address, family size, parents' cohabitation status, mother's and father's education and jobs, relationship status, smoking, tuition fee, time with friends, SSC result
- **Target:** `hsc_result`
- The `date` column is dropped before training.

## Method

1. Numeric features: median imputation and standard scaling
2. Categorical features: most-frequent imputation and one-hot encoding
3. Model: `RandomForestRegressor` (200 trees, maximum depth 10)
4. Evaluation: 80/20 train-test split with `random_state=42`

## Results (test set)

| Model | R² | RMSE | MAE |
| --- | --- | --- | --- |
| Random Forest | 0.95 | 0.14 | 0.11 |
| Linear Regression (baseline) | 0.95 | 0.14 | 0.11 |

SSC result has a 0.95 correlation with HSC result, so it drives most of the prediction. The Random Forest is only slightly better than the linear baseline (R² 0.951 vs 0.946).

## Run it

Requires Python 3.13 or newer.

```bash
git clone https://github.com/sazzathh/repo.git
cd repo
pip install -r requirements.txt
python rf_train.py   # trains and saves student_rf_pipeline.pkl
python app.py        # starts the Gradio app
```

`app.py` uses `share=True`, so Gradio also creates a temporary public link.

## Files

| File | Purpose |
| --- | --- |
| `rf_train.py` | Training and evaluation |
| `app.py` | Gradio interface |
| `student_rf_pipeline.pkl` | Saved pipeline |
| `bangladesh_student_performance.csv` | Dataset |

## Limitations

This is a learning project. The predictions should not be used for decisions about real students.
