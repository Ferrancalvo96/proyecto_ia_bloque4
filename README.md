# Titanic Survival Prediction

Academic machine learning exercise comparing a decision tree and a random forest on historical Titanic passenger data.

## Method
The script downloads the Titanic CSV from the [Data Science Dojo dataset repository](https://github.com/datasciencedojo/datasets), drops rows with missing age, encodes sex as a binary feature and uses passenger class, sex, age and fare. It uses an 80/20 train/test split with random seed 42. The random forest uses 100 trees.

## Reproduce
```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install pandas scikit-learn
python arbol_random_forest_titanic.py
```
Internet access is required for the CSV. The script prints test accuracy for each model.

## Limitations and next steps
This is an educational baseline, not a deployable predictor. Dropping missing ages can introduce selection bias. Accuracy alone does not characterize model errors; add stratified cross-validation, confusion matrices, preprocessing pipelines and fairness analysis. No fresh performance figures are claimed here.

Part of the AI academic portfolio. Original implementation preserved.
