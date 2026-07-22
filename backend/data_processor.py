import pandas as pd
import numpy as np
import logging
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class DataProcessor:
    def __init__(self, target_column: str, test_size: float = 0.2, random_state: int = 42):
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.task_type = None
        self.preprocessor = None
        self.label_encoder = None
        self.num_features = []
        self.cat_features = []

    def _sanitize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Translates pandas modern nullable/extension dtypes (StringDtype, Int64, Float64, boolean)
        into classic numpy-compatible dtypes. This prevents scikit-learn and numpy 2.0+ 
        from crashing with 'Cannot interpret <StringDtype(na_value=nan)> as a data type'.
        """
        df_clean = df.copy()
        for col in df_clean.columns:
            # 1. Safely handle modern pandas Nullable NA values (convert to traditional np.nan)
            if df_clean[col].isnull().any():
                df_clean[col] = df_clean[col].replace({pd.NA: np.nan})
            
            # 2. Force conversion of modern dtypes to traditional numpy types
            dtype_str = str(df_clean[col].dtype)
            if "string" in dtype_str or isinstance(df_clean[col].dtype, pd.StringDtype):
                df_clean[col] = df_clean[col].astype(object)
            elif "boolean" in dtype_str:
                df_clean[col] = df_clean[col].astype(bool)
            elif "Int" in dtype_str or "Float" in dtype_str:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        return df_clean

    def detect_task_type(self, y: pd.Series) -> str:
        """
        Dynamically infers whether the task is Classification or Regression.
        Uses pandas native type APIs to safely support newer StringDtypes.
        """
        # 1. Safe check for any text, object, category, or boolean columns
        if (pd.api.types.is_string_dtype(y) or 
            pd.api.types.is_object_dtype(y) or 
            pd.api.types.is_categorical_dtype(y) or 
            pd.api.types.is_bool_dtype(y)):
            return "classification"
            
        # 2. Safe check for integer classifications (e.g., target encoded as 0, 1, 2)
        if pd.api.types.is_integer_dtype(y) and y.nunique() <= 10:
            return "classification"
            
        return "regression"

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Runs the full engineering lifecycle: checks for targets, creates individual 
        feature flows, builds downstream transformers, and outputs processed splits.
        """
        # Clean the dataframe first to bypass StringDtype / compatibility errors
        df = self._sanitize_dataframe(df)

        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in the dataset.")
        
        df = df.copy()
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]
        
        self.task_type = self.detect_task_type(y)
        logging.info(f"Detected Machine Learning Task Type: {self.task_type.upper()}")
        
        if self.task_type == "classification":
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y.astype(str)) # Safe cast to string
        else:
            y = y.values
            
        self.num_features = X.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        logging.info(f"Features - Numerical: {len(self.num_features)}, Categorical: {len(self.cat_features)}")

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=y if self.task_type == "classification" else None
        )
        
        num_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, self.num_features),
                ('cat', cat_transformer, self.cat_features)
            ],
            remainder='drop'
        )
        
        X_train_proc = self.preprocessor.fit_transform(X_train)
        X_val_proc = self.preprocessor.transform(X_val)
        
        return X_train_proc, X_val_proc, y_train, y_val
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transforms raw features (without target column) using the already fitted preprocessor.
        """
        if self.preprocessor is None:
            raise ValueError("The preprocessor has not been fitted yet. Please run 'prepare_data' first.")
            
        # Clean test/inference features too to prevent downstream deployment crashes
        X_aligned = self._sanitize_dataframe(X)
        
        # Safely align features to ensure columns match the original state
        for col in self.num_features:
            if col not in X_aligned.columns:
                X_aligned[col] = np.nan
        for col in self.cat_features:
            if col not in X_aligned.columns:
                X_aligned[col] = np.nan
                
        # Arrange columns in the exact order they were originally fitted
        X_aligned = X_aligned[self.num_features + self.cat_features]
        return self.preprocessor.transform(X_aligned)