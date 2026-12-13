# AI-Based Diabetes Risk Prediction System

An Explainable Machine Learning-based Diabetes Risk Prediction System that estimates diabetes risk using health indicators and lifestyle-related features.

## Project Overview

This project uses machine learning techniques to predict the likelihood of diabetes based on health-related indicators. It compares multiple classification algorithms and uses CatBoost as the final selected model.

The application is built using Streamlit and provides prediction results along with explainability through SHAP.

## Features

- Diabetes risk prediction through an interactive interface.
- CatBoost-based prediction model.
- SHAP-based model explainability.
- Model comparison dashboard.
- Confusion matrix visualization.
- Risk categories based on the prediction probability.

## Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- CatBoost
- XGBoost
- LightGBM
- SHAP
- Streamlit
- Matplotlib & Seaborn

## Machine Learning Workflow

1. Dataset inspection and preprocessing.
2. Duplicate and data leakage analysis.
3. Binary target creation.
4. Leakage-free group-based train-test splitting.
5. SMOTENC-based class balancing on training data.
6. Training and comparison of six machine learning models.
7. Hyperparameter tuning and threshold optimization.
8. Final model selection and evaluation.
9. SHAP-based model explainability.

## Final Model Performance

**Selected Model:** CatBoost

**Classification Threshold:** 0.635

| Metric | Score |
|---|---:|
| Accuracy | 80.12% |
| Precision | 38.80% |
| Recall | 62.46% |
| F1-Score | 47.86% |
| ROC-AUC | 82.54% |
| PR-AUC | 44.12% |

These results are from the held-out test dataset.

## Project Structure

```text
AI-Based-Diabetes-Risk-Prediction/
│
├── app.py
├── diabetes (1).ipynb
├── final_diabetes_model.pkl
├── best_threshold.pkl
├── model_comparison_results.csv
├── shap_background.csv
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd AI-Based-Diabetes-Risk-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Dataset

The project uses the BRFSS 2021 Diabetes Health Indicators dataset.

The original dataset is not included in this repository.

## Disclaimer

This project is developed for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.

## Author

**Sri Vathsun T**

Computer Science and Engineering Student