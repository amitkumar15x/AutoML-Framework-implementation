import optuna
import logging
from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import f1_score, r2_score

# Silence default Optuna noise to keep console output clean
optuna.logging.set_verbosity(optuna.logging.WARNING)

class AutoMLOptimizer:
    """
    Manages search spaces, runs tuning trials via Optuna, and keeps track 
    of the best-performing models and parameters.
    """
    def __init__(self, task_type: str, n_trials: int = 15, random_state: int = 42):
        self.task_type = task_type
        self.n_trials = n_trials
        self.random_state = random_state
        self.best_models = {}
        self.best_scores = {}
        self.best_params = {}

    def _instantiate_model(self, model_name: str, params: Dict[str, Any]):
        """
        Dynamically initializes the selected estimator using custom search configurations.
        """
        if self.task_type == "classification":
            if model_name == "random_forest":
                return RandomForestClassifier(**params, random_state=self.random_state, n_jobs=-1)
            elif model_name == "xgboost":
                return XGBClassifier(**params, random_state=self.random_state, n_jobs=-1, eval_metric='logloss')
            elif model_name == "baseline":
                return LogisticRegression(**params, solver='liblinear', random_state=self.random_state)
        else:
            if model_name == "random_forest":
                return RandomForestRegressor(**params, random_state=self.random_state, n_jobs=-1)
            elif model_name == "xgboost":
                return XGBRegressor(**params, random_state=self.random_state, n_jobs=-1)
            elif model_name == "baseline":
                return Ridge(**params, random_state=self.random_state)
        raise ValueError(f"Unsupported model or task configuration.")

    def _objective(self, trial: optuna.Trial, model_name: str, X_train, y_train, X_val, y_val) -> float:
        """
        Internal objective function optimized by Optuna.
        """
        params = {}
        if model_name == "random_forest":
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                'max_depth': trial.suggest_int('max_depth', 3, 15),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            }
        elif model_name == "xgboost":
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 1e-3, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            }
        elif model_name == "baseline":
            if self.task_type == "classification":
                params = {'C': trial.suggest_float('C', 1e-3, 10.0, log=True)}
            else:
                params = {'alpha': trial.suggest_float('alpha', 1e-3, 10.0, log=True)}

        # Instantiate, train, and evaluate
        model = self._instantiate_model(model_name, params)
        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        # Use robust, generic optimization targets
        if self.task_type == "classification":
            return f1_score(y_val, predictions, average='weighted')
        else:
            return r2_score(y_val, predictions)

    def optimize_all(self, X_train, y_train, X_val, y_val) -> Dict[str, float]:
        """
        Runs parallelized search spaces over baseline, random forests, and gradient boosting.
        """
        model_candidates = ["baseline", "random_forest", "xgboost"]
        
        for name in model_candidates:
            logging.info(f"Tuning {name.upper()} ({self.n_trials} trials)...")
            study = optuna.create_study(direction="maximize")
            study.optimize(
                lambda trial: self._objective(trial, name, X_train, y_train, X_val, y_val),
                n_trials=self.n_trials
            )
            
            # Persist tracking metrics
            self.best_params[name] = study.best_params
            self.best_scores[name] = study.best_value
            
            # Fit and hold the optimized variant
            best_fitted = self._instantiate_model(name, study.best_params)
            best_fitted.fit(X_train, y_train)
            self.best_models[name] = best_fitted
            
            logging.info(f"Completed {name.upper()}. Best metric value: {study.best_value:.4f}")
            
        return self.best_scores