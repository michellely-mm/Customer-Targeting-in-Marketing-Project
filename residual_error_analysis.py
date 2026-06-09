"""
Residual error analysis for TotalSpending prediction.

After fitting all models via TotalSpendingModelExperiment, this module extracts the XGBoost pipeline and analyzes its test-set prediction errors to understand TotalSpending is hard to predict
"""

import os
import numpy as np
import pandas as pd

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from All_spending_models import (
    TotalSpendingModelExperiment,
    BASIC_FEATURES,
)


class ResidualErrorAnalysis:
    """
    Runs residual error analysis for one fitted model from a completed
    TotalSpendingModelExperiment.

    The experiment must have already called .run() so that
    experiment.fitted_models_ and the internal train/test split are available.

    Parameters
    experiment : TotalSpendingModelExperiment
        A completed experiment instance (after .run() has been called).
    model_name : str
        Which fitted model to analyse. Must be a key in experiment.fitted_models_.
        Default is "XGBoost".
    """

    def __init__(
        self,
        experiment: TotalSpendingModelExperiment,
        model_name: str = "XGBoost",
        output_dir: str = None,
    ):
        if not hasattr(experiment, "fitted_models_"):
            raise RuntimeError(
                "experiment.run() must be called before ResidualErrorAnalysis."
            )

        if model_name not in experiment.fitted_models_:
            raise KeyError(
                f"'{model_name}' not found in fitted models. "
                f"Available: {list(experiment.fitted_models_.keys())}"
            )

        self.experiment = experiment
        self.model_name = model_name
        self.model = experiment.fitted_models_[model_name]
        self.output_dir = output_dir or experiment.output_dir

        os.makedirs(self.output_dir, exist_ok=True)

        # Re-create the same train/test split used during the experiment.
        df = experiment.load_data()
        self.X_train, self.X_test, self.y_train, self.y_test = (
            experiment.create_train_test_split(df)
        )

        # Keep the raw columns for human-readable error tables.
        raw_cols = [c for c in BASIC_FEATURES if c in df.columns]
        self._raw_df = df[raw_cols]


    def run(self):
        """
        Run the full residual analysis pipeline and save all outputs.

        Steps
        1. Generate predictions and build the residual table.
        2. Report overall model performance.
        3. Show the top-20 largest absolute errors.
        4. Break down errors by actual-spending quartile.
        5. Compare overprediction vs underprediction.
        6. Rank features by correlation with absolute residual.
        7. Save all tables to CSV.

        Returns
        error_table : pd.DataFrame
            Full test-set prediction and residual table.
        """
        error_table = self._build_error_table()

        self._print_performance(error_table)
        self._print_largest_errors(error_table)

        quartile_summary    = self._error_by_quartile(error_table)
        direction_summary   = self._error_direction(error_table)
        residual_corr       = self._residual_correlation(error_table)

        self._save_outputs(
            error_table,
            quartile_summary,
            direction_summary,
            residual_corr,
        )

        return error_table

   # Private helpers

    def _build_error_table(self):
        """
        Predict on the test set and assemble the residual table.

        Raw feature values (Income, Children, Education, etc.) are joined back so that large-error rows can be interpreted directly.

        Columns
        Actual: true TotalSpending
        Predicted: model prediction (clipped at 0)
        Residual: Actual - Predicted  (positive = underprediction)
        AbsResidual:|Residual|
        RelativeError:AbsResidual / Actual  (fraction)
        <raw features>:original un-centered column values
        """
        y_pred_raw = self.model.predict(self.X_test)
        y_pred = np.maximum(y_pred_raw, 0)  # spending cannot be negative

        table = self.X_test.copy()
        table["Actual"] = self.y_test.values
        table["Predicted"] = y_pred
        table["Residual"] = table["Actual"] - table["Predicted"]
        table["AbsResidual"] = table["Residual"].abs()
        table["RelativeError"] = table["AbsResidual"] / (table["Actual"].abs() + 1e-8)

        # Attach original (un-centered) feature values for readability.
        for col in self._raw_df.columns:
            table[col] = self._raw_df.loc[self.X_test.index, col].values

        return table

    def _print_performance(self, table):
        """
        Print overall test-set metrics and compare against the mean baseline.
        """
        y_true = table["Actual"].values
        y_pred = table["Predicted"].values
        baseline = np.full(len(y_true), self.y_train.mean())

        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        b_rmse = np.sqrt(mean_squared_error(y_true, baseline))
        improvement = (1 - rmse / b_rmse) * 100

        print(f"\n{self.model_name} Test Performance")
        print(f" R2: {r2:.4f}")
        print(f" RMSE: {rmse:.4f}")
        print(f" MAE: {mae:.4f}")
        print(f" Baseline RMSE (mean pred): {b_rmse:.4f}")
        print(f" RMSE improvement: {improvement:.2f}%")

    def _print_largest_errors(self, table, n=20):
        """
        Print the n rows with the largest absolute prediction error.
        """
        display_cols = list(self._raw_df.columns) + [
            "Actual", "Predicted", "Residual", "AbsResidual", "RelativeError"
        ]
        top = (
            table.sort_values("AbsResidual", ascending=False)
            .head(n)[display_cols]
            .round(4)
        )
        print(f"\nTop {n} Largest Absolute Errors")
        print(top.to_string(index=False))

    def _error_by_quartile(self, table):
        """
        Aggregate error statistics by actual-spending quartile.

        This directly answers whether prediction errors are concentrated
        among high-spending customers. If Q4 has a much larger mean
        absolute error than Q1, the model is systematically struggling
        with the highest spenders — a common pattern when the training
        distribution is skewed.
        """
        table = table.copy()
        table["ActualQuartile"] = pd.qcut(
            table["Actual"],
            q=4,
            labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"],
        )

        summary = table.groupby("ActualQuartile", observed=False).agg(
            n = ("Actual", "count"),
            mean_actual = ("Actual", "mean"),
            median_actual = ("Actual", "median"),
            mean_predicted = ("Predicted", "mean"),
            median_predicted = ("Predicted", "median"),
            mean_abs_error = ("AbsResidual", "mean"),
            median_abs_error = ("AbsResidual", "median"),
            mean_relative_err = ("RelativeError","mean"),
        )

        print("\nError by Actual Spending Quartile")
        print(summary.round(4).to_string())
        return summary

    def _error_direction(self, table):
        """
        Split errors into overprediction and underprediction.

        Residual = Actual - Predicted.
          Positive residual: model underpredicted (actual was higher).
          Negative residual: model overpredicted (actual was lower).
        """
        table = table.copy()
        table["ErrorDirection"] = np.where(
            table["Residual"] > 0, "Underprediction", "Overprediction"
        )

        summary = table.groupby("ErrorDirection").agg(
            n = ("Actual", "count"),
            mean_actual = ("Actual", "mean"),
            mean_predicted = ("Predicted", "mean"),
            mean_abs_error = ("AbsResidual", "mean"),
            median_abs_error = ("AbsResidual", "median"),
            mean_relative_err = ("RelativeError", "mean"),
        )

        print("\nError Direction Summary")
        print(summary.round(4).to_string())
        return summary

    def _residual_correlation(self, table):
        """
        Rank all numeric columns by their Pearson correlation with AbsResidual.
        """
        numeric_cols = table.select_dtypes(include=[np.number]).columns
        corr = (
            table[numeric_cols]
            .corr()["AbsResidual"]
            .drop("AbsResidual")
            .sort_values(key=np.abs, ascending=False)
        )

        print("\nCorrelation with Absolute Residual (sorted by magnitude)")
        print(corr.round(4).to_string())
        return corr

    def _save_outputs(
        self,
        error_table,
        quartile_summary,
        direction_summary,
        residual_corr,
    ):
        """
        Save all analysis tables to the output directory.
        """
        prefix = os.path.join(self.output_dir, "xgboost_residual")

        error_table.to_csv(f"{prefix}_error_table.csv", index=False)

        (
            error_table.sort_values("AbsResidual", ascending=False)
            .to_csv(f"{prefix}_largest_errors.csv", index=False)
        )

        quartile_summary.to_csv(f"{prefix}_error_by_quartile.csv")
        direction_summary.to_csv(f"{prefix}_error_direction.csv")
        residual_corr.to_csv(f"{prefix}_abs_residual_correlation.csv",
                             header=["correlation"])

