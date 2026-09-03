# 🩺 Lung Cancer Risk Prediction & Analysis Pipeline

An end-to-end machine learning project designed to process complex clinical datasets, handle class imbalances, train high-performance gradient boosting models, and deploy an interactive web application for patient risk assessment.

---

## 🌟 Key Features

* **Robust Data Preprocessing (`utils.py`):** Automatically locates, cleans, and standardizes medical records, handling missing categorical values and filtering out potential target data leakage columns (such as `Mortality_Risk` and `5_Year_Survival_Probability`).
* **Optimized Model Training (`train.py`):** Leverages **CatBoost Classifier** configured with automated class balancing (`auto_class_weights='Balanced'`), deep decision trees, L2 leaf regularization, and early stopping to prevent overfitting on tabular data.
* **Interactive Web Application (`app.py`):** Deploys a dynamic, user-friendly graphical interface using **Gradio**, auto-generating form controls based on clinical dataset features for real-time risk probability estimation.
* **Modular Codebase:** Cleanly decoupled architecture separating data loading, pipeline execution, model optimization, and frontend deployment.

---

## 🛠️ Project Structure

```text
├── utils.py          # Data ingestion, cleaning, and feature engineering pipelines
├── train.py          # CatBoost model training, hyperparameter configuration, and validation
├── app.py            # Gradio-powered web interface for real-time inference
├── requirements.txt  # Project software dependencies
└── README.md         # Project documentation