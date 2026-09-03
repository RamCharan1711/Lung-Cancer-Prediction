import pandas as pd
import glob
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(file_pattern="*.csv"):
    """Locates, loads, and cleans the lung cancer dataset."""
    csv_files = glob.glob(file_pattern)
    if not csv_files:
        raise FileNotFoundError("No CSV dataset found in the working directory.")
    
    file_name = csv_files[0]
    df = pd.read_csv(file_name)
    print(f"✅ Dataset loaded from {file_name}: {df.shape}")
    
    # Define target and features
    target_col = 'Final_Prediction'
    X = df.drop(columns=[target_col])
    y = df[target_col].map({'Yes': 1, 'No': 0})
    
    # Drop potential leakage columns
    leak_cols = ['Mortality_Risk', '5_Year_Survival_Probability', 'Delay_in_Diagnosis']
    for col in leak_cols:
        if col in X.columns:
            X = X.drop(columns=[col])
            
    # Identify categorical columns and fill missing values
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        X[col] = X[col].fillna('Missing')
        
    return X, y, cat_cols, df