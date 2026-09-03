import pandas as pd
import gradio as gr
from train import train_catboost_model

# Train and load the optimized model instance
model, X, cat_cols, df = train_catboost_model()

def predict_cancer(**inputs):
    data = pd.DataFrame([inputs])
    for col in cat_cols:
        data[col] = data[col].astype(str)
    pred_prob = model.predict_proba(data)[0, 1]
    pred_class = int(pred_prob > 0.5)
    return {
        "Cancer Prediction (1=Yes, 0=No)": pred_class,
        "Prediction Probability": round(pred_prob, 3)
    }

# Build dynamic Gradio form inputs
inputs = []
for col in X.columns:
    if col in cat_cols:
        options = sorted(df[col].dropna().astype(str).unique())
        inputs.append(gr.Dropdown(choices=options, label=col))
    else:
        inputs.append(gr.Number(label=col))

app = gr.Interface(
    fn=predict_cancer,
    inputs=inputs,
    outputs=[
        gr.Label(label="Cancer Prediction"),
        gr.Label(label="Probability")
    ],
    title="🩺 Lung Cancer Risk Prediction",
    description="Enter patient information to predict lung cancer risk using an optimized CatBoost model."
)

if __name__ == "__main__":
    app.launch(share=True)