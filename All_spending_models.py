import os
import warnings
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import (
    train_test_split, KFold, GridSearchCV, RandomizedSearchCV, cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")



# Raw columns that must exist in the CSV before any engineering
BASIC_FEATURES = [
    "Income",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebPurchases",
    "NumWebVisitsMonth",
    "Children",
    "Education",
]

# Squared terms created from centered variables
SQUARED_TERMS = [
    "NumCatalogPurchases_sq",
    "NumWebPurchases_sq",
    "NumWebVisitsMonth_sq",
]

# Interaction terms created from centered variables
INTERACTION_TERMS = [
    "Income_x_Children",
    "Income_x_NumCatalogPurchases",
    "Income_x_NumStorePurchases",
]

# All 13 engineered features — order is fixed and used everywhere
MODEL_FEATURES = [
    "Income_c",
    "NumCatalogPurchases_c",
    "NumStorePurchases_c",
    "NumWebPurchases_c",
    "NumWebVisitsMonth_c",
    "Children_c",
    "Education_enc",
    *SQUARED_TERMS,
    *INTERACTION_TERMS,
]

# Ordinal encoding for Education — same order as Assump_check_fix.py
EDUCATION_ORDER = {"Basic": 0, "Graduation": 1, "Master": 2, "PhD": 3}



# Custom scorers — original TotalSpending scale

# The model predicts log1p(y). Every scorer here back-transforms predictions
# with expm1 before computing the metric so that:
#   - hyperparameter search (GridSearchCV / RandomizedSearchCV) picks alpha that minimise original-scale RMSE, not log-scale RMSE
#   - cross_validate reports metrics on the same scale as the test evaluation

# This eliminates the log-scale vs original-scale mismatch that caused
# LASSO and Ridge to choose suboptimal regularisation strengths.

def _orig_rmse(estimator, X, y_log):
    """RMSE on original TotalSpending scale (used as CV and tuning scorer)."""
    y_pred_orig = np.maximum(np.expm1(estimator.predict(X)), 0)
    y_true_orig = np.expm1(y_log)
    return -float(np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)))

def _orig_mse(estimator, X, y_log):
    y_pred_orig = np.maximum(np.expm1(estimator.predict(X)), 0)
    y_true_orig = np.expm1(y_log)
    return -float(mean_squared_error(y_true_orig, y_pred_orig))

def _orig_mae(estimator, X, y_log):
    y_pred_orig = np.maximum(np.expm1(estimator.predict(X)), 0)
    y_true_orig = np.expm1(y_log)
    return -float(mean_absolute_error(y_true_orig, y_pred_orig))

def _orig_r2(estimator, X, y_log):
    y_pred_orig = np.maximum(np.expm1(estimator.predict(X)), 0)
    y_true_orig = np.expm1(y_log)
    return float(r2_score(y_true_orig, y_pred_orig))

# Dict passed to cross_validate and GridSearchCV/RandomizedSearchCV
ORIG_SCALE_SCORING = {
    "r2": _orig_r2,
    "mse": _orig_mse,
    "rmse": _orig_rmse,
    "mae": _orig_mae,
}


# 2. Helper functions

def adjusted_r2_score(r2, n_obs, n_features):
    """Adjusted R² penalises models for extra features."""
    if n_obs <= n_features + 1:
        return np.nan
    return 1 - (1 - r2) * (n_obs - 1) / (n_obs - n_features - 1)


def regression_metrics(y_true, y_pred, n_features):
    """Compute the full set of regression metrics on the original scale."""
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    relative_error = mae / np.mean(np.abs(y_true)) * 100
    return {
        "R2": r2,
        "Adj_R2": adjusted_r2_score(r2, len(y_true), n_features),
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "Relative_Error_Pct": relative_error,
    }


def print_section(title):
    print(f"\n{'─' * 60}")
    print(f" {title}")
    print(f"{'─' * 60}")


# 3.  Feature engineering transformer

class TotalSpendingFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Produces the 13 engineered features from raw EDA columns.

    Steps:
      1. Center numeric variables using training-set means (no leakage)
      2. Ordinal-encode Education  (Basic=0, Graduation=1, Master=2, PhD=3)
      3. Create three squared terms from centered variables
      4. Create three interaction terms from centered variables

    fit() learns centering means from training data only.
    transform() applies those means to any split (train / val / test).
    """

    _center_cols = [
        "Income", "NumCatalogPurchases", "NumStorePurchases",
        "NumWebPurchases", "NumWebVisitsMonth", "Children",
    ]

    def fit(self, X, y=None):
        self._check_columns(X)
        # Learn centering means from training data only — prevents data leakage
        self.center_means_ = X[self._center_cols].mean()
        self.feature_names_out_ = np.array(MODEL_FEATURES, dtype=object)
        return self

    def transform(self, X):
        self._check_fitted()
        self._check_columns(X)
        X = X.copy()
        out = pd.DataFrame(index=X.index)

        # Step 1: center
        for col in self._center_cols:
            out[f"{col}_c"] = X[col] - self.center_means_[col]

        # Step 2: ordinal-encode Education
        out["Education_enc"] = X["Education"].map(EDUCATION_ORDER)
        if out["Education_enc"].isna().any():
            unknown = X.loc[out["Education_enc"].isna(), "Education"].unique()
            raise ValueError(f"Unknown Education values: {unknown.tolist()}")

        # Step 3: squared terms (built from centered variables)
        out["NumCatalogPurchases_sq"] = out["NumCatalogPurchases_c"] ** 2
        out["NumWebPurchases_sq"] = out["NumWebPurchases_c"]     ** 2
        out["NumWebVisitsMonth_sq"] = out["NumWebVisitsMonth_c"]   ** 2

        # Step 4: interaction terms (built from centered variables)
        out["Income_x_Children"] = out["Income_c"] * out["Children_c"]
        out["Income_x_NumCatalogPurchases"] = out["Income_c"] * out["NumCatalogPurchases_c"]
        out["Income_x_NumStorePurchases"] = out["Income_c"] * out["NumStorePurchases_c"]

        # Return in fixed column order
        return out[MODEL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        self._check_fitted()
        return self.feature_names_out_

    def _check_columns(self, X):
        missing = [c for c in BASIC_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    def _check_fitted(self):
        if not hasattr(self, "center_means_"):
            raise RuntimeError("Call fit() before transform().")


# 4.  PyTorch neural network

class SpendingMLP(nn.Module):
    """
    Fully-connected MLP for TotalSpending regression.
    Architecture: Linear → ReLU → BatchNorm → Dropout  (repeated per layer)
                  Final Linear → scalar output
    """

    def __init__(self, input_dim, hidden_layer_sizes=(128, 64), dropout=0.10):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_layer_sizes:
            layers += [
                nn.Linear(in_dim, h),
                nn.ReLU(),
                nn.BatchNorm1d(h),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_one_neural_network(X_train_np, y_train_np, X_val_np, y_val_np,
                              config, random_state=42):
    """
    Train one MLP config with early stopping on validation RMSE.

    y is standardised internally so the network trains on a zero-mean
    unit-variance target; predictions are rescaled back before computing RMSE.

    Returns a dict with the trained model, best val RMSE, and training history.
    """
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standardise y using training statistics only
    y_mean = float(y_train_np.mean())
    y_std  = float(y_train_np.std()) or 1.0

    y_tr_sc = (y_train_np - y_mean) / y_std
    y_va_sc = (y_val_np - y_mean) / y_std

    X_tr_t = torch.tensor(X_train_np, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr_sc.reshape(-1, 1), dtype=torch.float32).to(device)
    X_va_t = torch.tensor(X_val_np, dtype=torch.float32).to(device)

    loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=config["batch_size"], shuffle=True
    )

    model = SpendingMLP(
        input_dim=X_train_np.shape[1],
        hidden_layer_sizes=config["hidden_layer_sizes"],
        dropout=config["dropout"],
    ).to(device)

    loss_fn   = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    best_val_rmse = np.inf
    best_state = None
    epochs_no_improve = 0
    history = []

    for epoch in range(config["max_epochs"]):

        model.train()
        train_losses = []
        for bX, by in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(bX), by)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_pred_sc = model(X_va_t).cpu().numpy().ravel()

        val_pred_log = val_pred_sc * y_std + y_mean      # back to log1p scale

        # Early stopping uses original TotalSpending scale, matching all
        # sklearn CV/tuning metrics and the final held-out test evaluation.
        y_val_orig = np.expm1(y_val_np)
        val_pred_orig = np.maximum(np.expm1(val_pred_log), 0)

        val_rmse = float(np.sqrt(mean_squared_error(y_val_orig, val_pred_orig)))
        val_mae = float(mean_absolute_error(y_val_orig, val_pred_orig))

        history.append({
            "epoch": epoch + 1,
            "train_loss_scaled": float(np.mean(train_losses)),
            "val_rmse": val_rmse,
            "val_mae": val_mae,
        })


        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config["patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "device": device,
        "y_mean": y_mean,
        "y_std": y_std,
        "best_val_rmse": best_val_rmse,
        "n_epochs": epoch + 1,
        "history": pd.DataFrame(history),
        "config": config,
    }


def predict_neural_network(nn_result, X_np):
    """
    Predict from a trained NN result dict.
    Returns predictions on the log1p(TotalSpending) scale.
    """
    model = nn_result["model"]
    device = nn_result["device"]
    model.eval()
    with torch.no_grad():
        pred_sc = model(
            torch.tensor(X_np, dtype=torch.float32).to(device)
        ).cpu().numpy().ravel()
    return pred_sc * nn_result["y_std"] + nn_result["y_mean"]


# 5.  Experiment class

class TotalSpendingModelExperiment:
    """
    Runs the full five-model comparison.

    Models
    1. Linear Regression — no regularisation; fine-tuned by comparing
       CV RMSE with and without the squared + interaction terms (the
       transformer always builds all 13 features, so "fine-tuning" here
       means GridSearchCV over a feature-subset selector).
    2. Ridge — GridSearchCV over wide alpha range
    3. LASSO — GridSearchCV over corrected alpha range
    4. XGBoost — RandomizedSearchCV
    5. Neural Network — manual config grid + early stopping (PyTorch)

    All sklearn models share the same KFold CV object and train/test split.
    The neural network uses an internal 85/15 train/val split for early stopping.
    Metrics are always reported on the ORIGINAL TotalSpending scale (expm1).
    """

    def __init__(
        self,
        data_path,
        output_dir,
        target="TotalSpending",
        test_size=0.10,
        cv_folds=5,
        random_state=42,
        xgb_n_iter=60,
        skip_xgboost=False,
        skip_neural_network=False,
        n_jobs=1,
    ):
        self.data_path = data_path
        self.output_dir = output_dir
        self.target = target
        self.test_size = test_size
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.xgb_n_iter = xgb_n_iter
        self.skip_xgboost = skip_xgboost
        self.skip_neural_network = skip_neural_network
        self.n_jobs = n_jobs

        os.makedirs(self.output_dir, exist_ok=True)

        self.cv = KFold(
            n_splits=self.cv_folds,
            shuffle=True,
            random_state=self.random_state,
        )

        # All CV and tuning scoring is on the ORIGINAL TotalSpending scale.
        # See ORIG_SCALE_SCORING defined at module level.
        self.scoring = ORIG_SCALE_SCORING


    def run(self, only_model=None):
        """Run the full experiment and return a ranked summary DataFrame."""
        df = self._load_data()
        X_train, X_test, y_train, y_test = self._train_test_split(df)
        model_specs = self._build_model_specs()

        if only_model is not None:
            if only_model == "Neural Network":
                model_specs = {}
            else:
                model_specs = {only_model: model_specs[only_model]}

        summary_rows = []
        fitted_models = {}
        pred_table = pd.DataFrame({
            "row_index": list(y_test.index),
            "Actual_TotalSpending": np.expm1(y_test.values).tolist(),
        })

        print_section("Experiment Setup")
        print(f" Data : {self.data_path}")
        print(f" Total rows : {len(df)}")
        print(f" Train rows : {len(X_train)}")
        print(f" Test rows : {len(X_test)}")
        print(f" Candidate feats : {len(MODEL_FEATURES)}")
        print(f" CV folds : {self.cv_folds}")

        # sklearn
        for model_name, spec in model_specs.items():
            print_section(f"Running  {model_name}")

            fitted, best_params, tuning_rmse = self._tune_and_fit(
                model_name, spec, X_train, y_train
            )
            cv_summary = self._cross_validate(fitted, X_train, y_train)
            test_summary = self._evaluate_test(fitted, X_test, y_test)
            details = self._model_details(fitted)

            y_pred_log = fitted.predict(X_test)
            pred_table[f"{model_name}_Predicted"] = np.maximum(np.expm1(y_pred_log), 0)
            fitted_models[model_name] = fitted

            row = {
                "Model": model_name,
                "n_candidate_features": len(MODEL_FEATURES),
                "n_selected_features": details["n_selected_features"],
                "Best_Params": best_params,
                "Tuning_CV_RMSE": tuning_rmse,
                **cv_summary,
                **test_summary,
            }
            summary_rows.append(row)
            self._save_model_details(model_name, details)
            self._print_model_report(model_name, row, details)

        # NN
        if not self.skip_neural_network and only_model in (None, "Neural Network"):
            nn_summary, nn_preds, best_nn = self._run_neural_network(
                X_train, X_test, y_train, y_test
            )
            summary_rows.append(nn_summary)
            pred_table["Neural Network_Predicted"] = nn_preds["Neural Network_Predicted"].values
            fitted_models["Neural Network"] = best_nn


        summary = pd.DataFrame(summary_rows).sort_values("Test_RMSE")

        display_cols = [
            "Model", "n_candidate_features", "n_selected_features",
            "CV_R2_mean", "CV_RMSE_mean", "CV_MAE_mean",
            "Test_R2", "Test_Adj_R2", "Test_RMSE", "Test_MAE",
            "Test_Relative_Error_Pct", "Best_Params",
        ]
        summary_out = summary[[c for c in display_cols if c in summary.columns]]

        summary_out.to_csv(
            os.path.join(self.output_dir, "model_comparison_summary.csv"), index=False
        )
        pred_table.to_csv(
            os.path.join(self.output_dir, "test_set_predictions.csv"), index=False
        )

        print_section("Final Ranking by Test RMSE")
        rank_cols = [
            "Model", "n_selected_features",
            "CV_RMSE_mean", "Test_RMSE", "Test_R2", "Test_MAE",
            "Test_Relative_Error_Pct",
        ]
        print(summary[[c for c in rank_cols if c in summary.columns]]
              .round(4).to_string(index=False))
        print(f"\nSaved: {self.output_dir}/model_comparison_summary.csv")
        print(f"Saved: {self.output_dir}/test_set_predictions.csv")

        self.fitted_models_ = fitted_models
        self.summary_ = summary
        return summary

  
    def _load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Cannot find: {self.data_path}")
        df = pd.read_csv(self.data_path)
        if self.target not in df.columns:
            raise ValueError(f"Target column '{self.target}' missing from CSV.")
        return df

    def _train_test_split(self, df):
        """
        One shared train/test split for all models.
        y is log-transformed here; sklearn models train on log scale.
        """
        X = df.drop(columns=[self.target])
        y = np.log1p(df[self.target])
        return train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
        )


    def _build_model_specs(self):
        """
        Define pipelines and hyperparameter grids for all sklearn models.

        All five models start from the same 13 engineered features.

        Pipeline structure for linear models:
            TotalSpendingFeatureTransformer → StandardScaler → model

        XGBoost omits StandardScaler (tree models are scale-invariant).

        Linear Regression fine-tuning:
            GridSearchCV over fit_intercept=True/False — the only hyperparameter
            available for unregularised linear regression. All 13 features are
            always used; no subset selection.
        """

        
        # All 13 features. Fine-tuned via GridSearchCV on fit_intercept.
        linear_pipeline = Pipeline([
            ("features", TotalSpendingFeatureTransformer()),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ])

   
        ridge_pipeline = Pipeline([
            ("features", TotalSpendingFeatureTransformer()),
            ("scaler", StandardScaler()),
            ("model", Ridge()),
        ])


        lasso_pipeline = Pipeline([
            ("features", TotalSpendingFeatureTransformer()),
            ("scaler", StandardScaler()),
            ("model", Lasso(max_iter=50000)),
        ])

        # XGBoost
        xgb_pipeline = Pipeline([
            ("features", TotalSpendingFeatureTransformer()),
            ("model", XGBRegressor(
                objective="reg:squarederror",
                eval_metric="rmse",
                tree_method="hist",
                random_state=self.random_state,
                n_jobs=1,
                verbosity=0,
            )),
        ])

        specs = {
            "Linear Regression": {
                "estimator": linear_pipeline,
                "search_type": "grid",
                "param_grid": {
                    "model__fit_intercept": [True, False],
                },
            },

            "Ridge": {
                "estimator": ridge_pipeline,
                "search_type": "grid",
                "param_grid": {
                    "model__alpha": np.logspace(-3, 5, 250),   # 0.001 -> 100000
                },
            },

            "LASSO": {
                "estimator": lasso_pipeline,
                "search_type": "grid",
                "param_grid": {
                    "model__alpha": np.logspace(-4, 0, 200),   # 0.0001 -> 1.0
                },
            },
        }

        if not self.skip_xgboost:
            specs["XGBoost"] = {
                "estimator": xgb_pipeline,
                "search_type": "random",
                "n_iter": self.xgb_n_iter,
                "param_grid": {
                    "model__n_estimators": [150, 300, 500, 800],
                    "model__max_depth": [2, 3, 4, 5],
                    "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.10],
                    "model__subsample": [0.70, 0.85, 1.00],
                    "model__colsample_bytree":[0.70, 0.85, 1.00],
                    "model__min_child_weight":[1, 3, 5, 8],
                    "model__gamma": [0, 0.01, 0.10],
                    "model__reg_alpha": [0, 0.01, 0.10, 1.00],
                    "model__reg_lambda": [0.50, 1.00, 2.00, 5.00, 10.00],
                },
            }

        return specs


    def _tune_and_fit(self, model_name, spec, X_train, y_train):
        """Hyperparameter search then refit on full training set."""
        search_type = spec["search_type"]
        estimator = spec["estimator"]

        if search_type == "none":
            fitted = clone(estimator)
            fitted.fit(X_train, y_train)
            return fitted, "{}", np.nan

        if search_type == "grid":
            search = GridSearchCV(
                estimator=estimator,
                param_grid=spec["param_grid"],
                cv=self.cv,
                scoring=_orig_rmse,   # original-scale RMSE — same unit as test eval
                refit=True,
                n_jobs=self.n_jobs,
            )
        elif search_type == "random":
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=spec["param_grid"],
                n_iter=spec["n_iter"],
                cv=self.cv,
                scoring=_orig_rmse,   # original-scale RMSE — same unit as test eval
                refit=True,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        else:
            raise ValueError(f"Unknown search_type: {search_type}")

        search.fit(X_train, y_train)
        return search.best_estimator_, str(search.best_params_), -search.best_score_

    def _cross_validate(self, fitted_model, X_train, y_train):
        """5-fold CV on training set; all metrics on ORIGINAL TotalSpending scale.

        Uses ORIG_SCALE_SCORING so the reported CV_RMSE_mean is directly
        comparable to Test_RMSE — both are in dollars, not log-dollars.
        """
        cv_res = cross_validate(
            estimator=clone(fitted_model),
            X=X_train,
            y=y_train,
            cv=self.cv,
            scoring=self.scoring,
            return_train_score=True,
            n_jobs=self.n_jobs,
        )
        return {
            "CV_R2_mean": cv_res["test_r2"].mean(),
            "CV_R2_std": cv_res["test_r2"].std(),
            "CV_MSE_mean": -cv_res["test_mse"].mean(),
            "CV_MSE_std": (-cv_res["test_mse"]).std(),
            "CV_RMSE_mean": -cv_res["test_rmse"].mean(),
            "CV_RMSE_std": (-cv_res["test_rmse"]).std(),
            "CV_MAE_mean": -cv_res["test_mae"].mean(),
            "CV_MAE_std": (-cv_res["test_mae"]).std(),
            "Train_CV_RMSE_mean": -cv_res["train_rmse"].mean(),
        }

    def _evaluate_test(self, fitted_model, X_test, y_test):
        """Evaluate on held-out test set; metrics on ORIGINAL spending scale."""
        y_pred_log  = fitted_model.predict(X_test)
        y_test_orig = np.expm1(y_test)
        y_pred_orig = np.maximum(np.expm1(y_pred_log), 0)
        m = regression_metrics(y_test_orig, y_pred_orig, len(MODEL_FEATURES))
        return {
            "Test_R2": m["R2"],
            "Test_Adj_R2": m["Adj_R2"],
            "Test_MSE": m["MSE"],
            "Test_RMSE": m["RMSE"],
            "Test_MAE": m["MAE"],
            "Test_Relative_Error_Pct":m["Relative_Error_Pct"],
        }



    def _run_neural_network(self, X_train, X_test, y_train, y_test):
        """
        Train four MLP configurations; pick the one with the lowest validation RMSE.
        Feature engineering and scaling are applied manually here (no sklearn Pipeline).
        y is in log1p scale throughout; metrics reported on original scale.
        """
        print_section("Running  Neural Network")

        # Internal 85/15 train/val split (separate from the 10% test set)
        X_nn_tr, X_nn_val, y_nn_tr, y_nn_val = train_test_split(
            X_train, y_train,
            test_size=0.15,
            random_state=self.random_state,
        )

        # Feature engineering + scaling (fit only on nn-train portion)
        transformer = TotalSpendingFeatureTransformer()
        scaler = StandardScaler()

        X_nn_tr_f = transformer.fit_transform(X_nn_tr)
        X_nn_val_f = transformer.transform(X_nn_val)
        X_test_f = transformer.transform(X_test)

        X_nn_tr_s = scaler.fit_transform(X_nn_tr_f)
        X_nn_val_s = scaler.transform(X_nn_val_f)
        X_test_s = scaler.transform(X_test_f)

        y_nn_tr_np = y_nn_tr.to_numpy(dtype=np.float32)
        y_nn_val_np = y_nn_val.to_numpy(dtype=np.float32)

        # Four configurations to search over
        nn_configs = [
            {
                "name": "small_64_32",
                "hidden_layer_sizes": (64, 32),
                "dropout": 0.05,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "batch_size": 64,
                "max_epochs": 300,
                "patience": 30,
            },
            {
                "name": "medium_128_64",
                "hidden_layer_sizes": (128, 64),
                "dropout": 0.10,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
                "batch_size": 64,
                "max_epochs": 300,
                "patience": 30,
            },
            {
                "name": "deep_128_64_32",
                "hidden_layer_sizes": (128, 64, 32),
                "dropout": 0.10,
                "learning_rate": 5e-4,
                "weight_decay": 1e-4,
                "batch_size": 64,
                "max_epochs": 400,
                "patience": 40,
            },
            {
                "name": "regularised_256_128_64",
                "hidden_layer_sizes": (256, 128, 64),
                "dropout": 0.20,
                "learning_rate": 5e-4,
                "weight_decay": 1e-3,
                "batch_size": 64,
                "max_epochs": 400,
                "patience": 40,
            },
        ]

        results = []
        for cfg in nn_configs:
            print(f"\n  Training config: {cfg['name']}")
            res = train_one_neural_network(
                X_nn_tr_s, y_nn_tr_np,
                X_nn_val_s, y_nn_val_np,
                config=cfg,
                random_state=self.random_state,
            )
            results.append(res)
            print(f" Best val RMSE : {res['best_val_rmse']:.4f}")
            print(f" Epochs trained: {res['n_epochs']}")

        best = min(results, key=lambda r: r["best_val_rmse"])
        print(f"\n  Best config : {best['config']['name']}")
        print(f"  Val RMSE : {best['best_val_rmse']:.4f}")

        # Evaluate best config on the held-out test set (original scale)
        y_pred_log  = predict_neural_network(best, X_test_s)
        y_test_orig = np.expm1(y_test)
        y_pred_orig = np.maximum(np.expm1(y_pred_log), 0)

        m = regression_metrics(
            y_true=y_test_orig,
            y_pred=y_pred_orig,
            n_features=len(MODEL_FEATURES),
        )

        nn_summary = {
            "Model": "Neural Network",
            "n_candidate_features": len(MODEL_FEATURES),
            "n_selected_features": len(MODEL_FEATURES),
            "Best_Params": str(best["config"]),
            "Tuning_CV_RMSE": np.nan,
            "CV_R2_mean": np.nan,
            "CV_R2_std": np.nan,
            "CV_MSE_mean": np.nan,
            "CV_MSE_std": np.nan,
            "CV_RMSE_mean": best["best_val_rmse"],
            "CV_RMSE_std": np.nan,
            "CV_MAE_mean": np.nan,
            "CV_MAE_std": np.nan,
            "Train_CV_RMSE_mean": np.nan,
            "Test_R2": m["R2"],
            "Test_Adj_R2": m["Adj_R2"],
            "Test_MSE": m["MSE"],
            "Test_RMSE": m["RMSE"],
            "Test_MAE": m["MAE"],
            "Test_Relative_Error_Pct":m["Relative_Error_Pct"],
        }

        # Prediction table for test set
        nn_pred_table = pd.DataFrame({
            "row_index":                list(y_test.index),
            "Actual_TotalSpending":     np.expm1(y_test.values).tolist(),
            "Neural Network_Predicted": y_pred_orig.tolist(),
        })

        # Config comparison table
        config_df = pd.DataFrame([
            {
                "Config": r["config"]["name"],
                "Best_Val_RMSE": r["best_val_rmse"],
                "Epochs": r["n_epochs"],
                "Hidden_Layers": str(r["config"]["hidden_layer_sizes"]),
                "Dropout": r["config"]["dropout"],
                "LR": r["config"]["learning_rate"],
                "Weight_Decay": r["config"]["weight_decay"],
            }
            for r in results
        ]).sort_values("Best_Val_RMSE")

        # Save outputs
        config_df.to_csv(
            os.path.join(self.output_dir, "nn_config_results.csv"), index=False
        )
        best["history"].to_csv(
            os.path.join(self.output_dir, "nn_training_history.csv"), index=False
        )
        nn_pred_table.to_csv(
            os.path.join(self.output_dir, "nn_test_predictions.csv"), index=False
        )

        print(f"\n  Test RMSE : {m['RMSE']:.4f}")
        print(f" Test R² : {m['R2']:.4f}")
        print(f" Test MAE  : {m['MAE']:.4f}")
        print(f" Rel error : {m['Relative_Error_Pct']:.2f}%")

        return nn_summary, nn_pred_table, best


    def _model_details(self, fitted_model):
        """Extract coefficients (linear models) or feature importance (XGBoost).

        All models use all 13 features, so feature names always come from the
        TotalSpendingFeatureTransformer step.
        """
        steps = fitted_model.named_steps
        feat_names = list(steps["features"].get_feature_names_out())

        final_model = steps["model"]

        if hasattr(final_model, "coef_"):
            coefs = np.asarray(final_model.coef_).ravel().tolist()
            abs_coef = [abs(c) for c in coefs]
            selected = [abs(c) > 1e-8 for c in coefs]
            df = pd.DataFrame({
                "Feature": feat_names,
                "Coefficient_scaled_feature": coefs,
                "Abs_Coefficient": abs_coef,
                "Selected": selected,
            }).sort_values("Abs_Coefficient", ascending=False)
            return {
                "kind": "coefficients",
                "table": df,
                "n_selected_features":int(df["Selected"].sum()),
            }

        if hasattr(final_model, "feature_importances_"):
            importances = final_model.feature_importances_.tolist()
            df = pd.DataFrame({
                "Feature": feat_names,
                "Importance": importances,
            }).sort_values("Importance", ascending=False)
            return {
                "kind": "importance",
                "table": df,
                "n_selected_features":len(feat_names),
            }

        return {
            "kind": "none",
            "table": pd.DataFrame({"Feature": feat_names}),
            "n_selected_features":len(feat_names),
        }

    def _save_model_details(self, model_name, details):
        safe = model_name.lower().replace(" ", "_")
        details["table"].to_csv(
            os.path.join(self.output_dir, f"{safe}_{details['kind']}.csv"),
            index=False,
        )

    def _print_model_report(self, model_name, row, details):
        print(f" Best params : {row['Best_Params']}")
        if not np.isnan(row["Tuning_CV_RMSE"]):
            print(f"  Tuning RMSE   : {row['Tuning_CV_RMSE']:.4f}")
        print(f"CV RMSE : {row['CV_RMSE_mean']:.4f} ± {row['CV_RMSE_std']:.4f}")
        print(f"CV R² : {row['CV_R2_mean']:.4f}")
        print(f"Test RMSE: {row['Test_RMSE']:.4f}")
        print(f"Test R² : {row['Test_R2']:.4f}")
        print(f"Test MAE : {row['Test_MAE']:.4f}")
        print(f"Relative err : {row['Test_Relative_Error_Pct']:.2f}%")

        if details["kind"] == "coefficients":
            print("\n  Top 10 coefficients (by absolute value):")
            print(details["table"].head(10).round(4).to_string(index=False))
            if model_name == "LASSO":
                sel = details["table"].loc[details["table"]["Selected"], "Feature"].tolist()
                zer = details["table"].loc[~details["table"]["Selected"], "Feature"].tolist()
                print(f"\n  LASSO selected {len(sel)} / {len(MODEL_FEATURES)} features")
                print(f"  Selected : {sel}")
                print(f"  Zeroed   : {zer}")
        elif details["kind"] == "importance":
            print("\n  Top 10 feature importances:")
            print(details["table"].head(10).round(4).to_string(index=False))

def run_repeated_experiments(
    data_path,
    output_dir,
    target="TotalSpending",
    n_repeats=20,
    base_seed=None,
    test_size=0.10,
    cv_folds=5,
    xgb_n_iter=60,
    skip_xgboost=False,
    skip_neural_network=False,
    n_jobs=1,
):
    """
    Run the full model comparison multiple times with different random seeds.

    Each repeat gets a different:
      - train/test split
      - shuffled KFold split
      - XGBoost randomized-search seed
      - neural-network train/validation split and torch seed
    Use base_seed=None when you do not want the repeated seeds themselves to be fixed. Set base_seed to an integer only when you need exact reproducibility of the 20-repeat experiment.
    """
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.default_rng(base_seed)
    seeds = rng.integers(1, 2_147_483_647, size=n_repeats)

    seed_df = pd.DataFrame({
        "Repeat": np.arange(1, n_repeats + 1),
        "Seed": seeds,
    })
    seed_df.to_csv(os.path.join(output_dir, "repeated_run_seeds.csv"), index=False)

    all_summaries = []

    for i, seed in enumerate(seeds, start=1):
        print(f"REPEAT {i}/{n_repeats} | seed = {int(seed)}")


        repeat_output_dir = os.path.join(
            output_dir,
            "repeated_runs",
            f"repeat_{i:02d}_seed_{int(seed)}",
        )

        experiment = TotalSpendingModelExperiment(
            data_path=data_path,
            output_dir=repeat_output_dir,
            target=target,
            test_size=test_size,
            cv_folds=cv_folds,
            random_state=int(seed),
            xgb_n_iter=xgb_n_iter,
            skip_xgboost=skip_xgboost,
            skip_neural_network=skip_neural_network,
            n_jobs=n_jobs,
        )

        summary = experiment.run().copy()
        summary["Repeat"] = i
        summary["Seed"] = int(seed)
        summary["Rank_Test_RMSE"] = summary["Test_RMSE"].rank(method="min", ascending=True)
        summary["Is_Best_Test_RMSE"] = summary["Rank_Test_RMSE"] == 1

        all_summaries.append(summary)

    all_runs = pd.concat(all_summaries, ignore_index=True)
    all_runs.to_csv(
        os.path.join(output_dir, "model_comparison_all_repeats.csv"),
        index=False,
    )

    metric_cols = [
        "CV_R2_mean",
        "CV_RMSE_mean",
        "CV_MAE_mean",
        "Test_R2",
        "Test_Adj_R2",
        "Test_RMSE",
        "Test_MAE",
        "Test_Relative_Error_Pct",
        "Rank_Test_RMSE",
    ]
    metric_cols = [c for c in metric_cols if c in all_runs.columns]

    agg_kwargs = {
        "n_repeats": ("Repeat", "nunique"),
        "win_rate": ("Is_Best_Test_RMSE", "mean"),
    }
    for col in metric_cols:
        agg_kwargs[f"{col}_mean"] = (col, "mean")
        agg_kwargs[f"{col}_std"] = (col, "std")

    repeated_summary = (
        all_runs
        .groupby("Model")
        .agg(**agg_kwargs)
        .reset_index()
    )

    repeated_summary["win_rate"] = repeated_summary["win_rate"] * 100
    repeated_summary = repeated_summary.sort_values("Test_RMSE_mean")

    repeated_summary.to_csv(
        os.path.join(output_dir, "model_comparison_repeated_summary.csv"),
        index=False,
    )


    print("REPEATED MODEL COMPARISON SUMMARY")


    show_cols = [
        "Model",
        "n_repeats",
        "Test_RMSE_mean",
        "Test_RMSE_std",
        "Test_R2_mean",
        "Test_R2_std",
        "Test_MAE_mean",
        "Test_MAE_std",
        "Test_Relative_Error_Pct_mean",
        "Test_Relative_Error_Pct_std",
        "Rank_Test_RMSE_mean",
        "win_rate",
    ]
    show_cols = [c for c in show_cols if c in repeated_summary.columns]
    print(repeated_summary[show_cols].round(4).to_string(index=False))

    print("\nSaved:")
    print(f"  {output_dir}/repeated_run_seeds.csv")
    print(f"  {output_dir}/model_comparison_all_repeats.csv")
    print(f"  {output_dir}/model_comparison_repeated_summary.csv")

    return repeated_summary, all_runs


if __name__ == "__main__":
    repeated_summary, all_runs = run_repeated_experiments(
        data_path="marketing_campaign_cleaned.csv",
        output_dir="all_model_results",
        target="TotalSpending",
        n_repeats=20,
        base_seed=None,
        test_size=0.10,
        cv_folds=5,
        xgb_n_iter=60,
        skip_xgboost=False,
        skip_neural_network=False,
        n_jobs=1,
    )
