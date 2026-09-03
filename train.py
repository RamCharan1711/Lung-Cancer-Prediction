import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from utils import load_and_preprocess_data

def train_catboost_model():
    X, y, cat_cols, df = load_and_preprocess_data()
    
    # Split train/validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # CatBoost Pool objects
    train_pool = Pool(X_train, y_train, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, cat_features=cat_cols)
    
    # Define model with anti-overfitting + balancing
    model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=10,
        bagging_temperature=0.8,
        random_strength=1.5,
        border_count=128,
        auto_class_weights='Balanced',
        eval_metric='AUC',
        loss_function='Logloss',
        early_stopping_rounds=100,
        cat_features=cat_cols,
        verbose=200
    )
    
    print("Starting CatBoost model training...")
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    
    # Evaluate model
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]
    acc = accuracy_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_prob)
    
    print(f"\n📊 Validation Accuracy: {acc:.4f}")
    print(f"📈 Validation AUC: {auc:.4f}")
    
    return model, X, cat_cols, df

if __name__ == "__main__":
    train_catboost_model()