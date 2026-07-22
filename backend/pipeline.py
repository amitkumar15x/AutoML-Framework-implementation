import os
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectPercentile, f_classif, f_regression

# Import your customized modules
from data_processor import DataProcessor
from optimizer import AutoMLOptimizer

class UnifiedAutoMLModel:
    def __init__(self, data_processor, selector, model, target_col):
        self.data_processor = data_processor
        self.selector = selector          
        self.model = model
        self.target_col = target_col

    def predict(self, raw_df):
        # 1. Clean & Scale using your DataProcessor transform
        X_processed = self.data_processor.transform(raw_df)
        
        # 2. Filter features automatically
        X_selected = self.selector.transform(X_processed)
        
        # 3. Predict using the winning machine learning model
        predictions = self.model.predict(X_selected)
        
        # 4. Auto-decode target labels if classification task
        if self.data_processor.task_type == "classification" and self.data_processor.label_encoder:
            predictions = self.data_processor.label_encoder.inverse_transform(predictions)
            
        return predictions

def generate_synthetic_data(task_type: str = "classification") -> pd.DataFrame:
    
    from sklearn.datasets import make_classification, make_regression
    if task_type == "classification":
        X, y = make_classification(n_samples=200, n_features=8, n_informative=6, random_state=42)
        df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(8)])
        df["diagnosis"] = y
    else:
        X, y = make_regression(n_samples=200, n_features=8, noise=0.1, random_state=42)
        df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(8)])
        df["target"] = y
    return df

def run_automl_pipeline(df: pd.DataFrame, target_col: str = None, n_trials: int = 10, save_dir: str = "models"):
    
    if not target_col or str(target_col).strip() == "" or target_col == "None":
        common_target_names = ["target", "diagnosis", "class", "label", "outcome", "status"]
        detected_target = None
        
        for col in df.columns:
            if col.lower() in common_target_names:
                detected_target = col
                break
        
        if not detected_target:
            detected_target = df.columns[-1]
            
        target_col = detected_target
        print(f"🤖 AutoML Engine auto-detected target column: '{target_col}'")
    # =====================================================================

    # 1. Instantiate DataProcessor
    processor = DataProcessor(target_column=target_col)
    
    # 2. Split and process data partitions
    X_train_proc, X_val_proc, y_train, y_val = processor.prepare_data(df)

    # 3. DYNAMIC COLUMN FILTERING: Check task type to select proper score function
    score_func = f_classif if processor.task_type == "classification" else f_regression
    selector = SelectPercentile(score_func=score_func, percentile=80)
    
    X_train_selected = selector.fit_transform(X_train_proc, y_train)
    X_val_selected = selector.transform(X_val_proc)

    # 4. Run Optuna Optimizer
    optimizer = AutoMLOptimizer(task_type=processor.task_type, n_trials=n_trials)
    scores = optimizer.optimize_all(X_train_selected, y_train, X_val_selected, y_val)

    # 5. Extract Winning Architecture
    best_model_name = max(scores, key=scores.get)
    best_model_instance = optimizer.best_models[best_model_name]

    # 6. Build the Unified Container
    unified_model = UnifiedAutoMLModel(
        data_processor=processor,
        selector=selector,
        model=best_model_instance,
        target_col=target_col
    )

    # 7. Save model artifact
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, "best_model.pkl")
    joblib.dump(unified_model, model_path)
    
    print(f"🏆 Unified model successfully compiled and saved to {model_path}!")

    return model_path, scores