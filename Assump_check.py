import pandas as pd
import numpy as np
import statsmodels.api as sm
import os
import importlib

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import assumption_checker
importlib.reload(assumption_checker)

from assumption_checker import LinearRegressionChecker

df = pd.read_csv("marketing_campaign_cleaned.csv")

target_col = "TotalSpending"

# features selected by EDA
basic_features = [
    "Income",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebPurchases",
    "NumWebVisitsMonth",
    "Children",
    "Education"
]

# features selected by EDA
squared_terms = [
    "NumCatalogPurchases_sq",
    "NumWebPurchases_sq",
    "NumWebVisitsMonth_sq",
]

#features selected by screening
interaction_terms = [
    "Income_x_Children",
    "Income_x_NumCatalogPurchases",
    "Income_x_NumStorePurchases"
]

os.makedirs("sl_results", exist_ok=True)

# Education one-hot encoding
df["Education"] = pd.Categorical(
    df["Education"],
    categories=["Basic", "Graduation", "Master", "PhD"],
    ordered=False
)
education_dummies = pd.get_dummies(
    df["Education"],
    prefix="Education",
    drop_first=True,
    dtype=float
)

# center variables before squared and interaction terms (avoid multicolinearity)
center_cols = [
    "Income",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebPurchases",
    "NumWebVisitsMonth",
    "Children"
]

for col in center_cols:
    df[col + "_c"] = df[col] - df[col].mean()

# Squared terms
df["NumCatalogPurchases_sq"] = df["NumCatalogPurchases_c"] ** 2
df["NumWebPurchases_sq"] = df["NumWebPurchases_c"] ** 2
df["NumWebVisitsMonth_sq"] = df["NumWebVisitsMonth_c"] ** 2

#selected interaction terms
df["Income_x_Children"] = df["Income_c"] * df["Children_c"]
df["Income_x_NumCatalogPurchases"] = df["Income_c"] * df["NumCatalogPurchases_c"]
df["Income_x_NumStorePurchases"] = df["Income_c"] * df["NumStorePurchases_c"]

# Build X and y for statsmodels OLS
basic_numeric_features = [
    "Income",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebPurchases",
    "NumWebVisitsMonth",
    "Children"
]

X_numeric = df[
    basic_numeric_features
    + squared_terms
    + interaction_terms
].copy()

X_for_assumption = pd.concat(
    [X_numeric, education_dummies],
    axis=1
)
y_true_for_assumption = df[target_col].copy()

# add constant for statsmodels OLS
X_for_ols = sm.add_constant(X_for_assumption, has_constant="add")

print("X_for_assumption shape:", X_for_assumption.shape)
print("X_for_ols shape:", X_for_ols.shape)
print("y shape:", y_true_for_assumption.shape)

X_for_assumption.head()

# Fit statsmodels OLS
ols_model_assumption = sm.OLS(
    y_true_for_assumption,
    X_for_ols
).fit()

print(ols_model_assumption.summary())

y_pred_for_assumption = ols_model_assumption.predict(X_for_ols)
residuals_for_assumption = y_true_for_assumption - y_pred_for_assumption

ols_metrics_assumption = pd.DataFrame([{
    "Model": "Statsmodels OLS - Basic + Squared + Selected Interactions",
    "n_features": X_for_assumption.shape[1],
    "R2": r2_score(y_true_for_assumption, y_pred_for_assumption),
    "Adjusted_R2": ols_model_assumption.rsquared_adj,
    "RMSE": np.sqrt(mean_squared_error(y_true_for_assumption, y_pred_for_assumption)),
    "MAE": mean_absolute_error(y_true_for_assumption, y_pred_for_assumption),
    "AIC": ols_model_assumption.aic,
    "BIC": ols_model_assumption.bic
}])

coef_table_assumption = pd.DataFrame({
    "Feature": ols_model_assumption.params.index,
    "Coefficient": ols_model_assumption.params.values,
    "Std_Error": ols_model_assumption.bse.values,
    "t_value": ols_model_assumption.tvalues.values,
    "p_value": ols_model_assumption.pvalues.values,
    "CI_lower": ols_model_assumption.conf_int()[0].values,
    "CI_upper": ols_model_assumption.conf_int()[1].values
})

coef_table_assumption["Significant_0.05"] = coef_table_assumption["p_value"] < 0.05

display(ols_metrics_assumption.round(4))
display(coef_table_assumption.round(4))

# save output to files
ols_metrics_assumption.to_csv(
    "sl_results/ols_assumption_model_metrics.csv",
    index=False
)

coef_table_assumption.to_csv(
    "sl_results/ols_assumption_model_coefficients.csv",
    index=False
)

# Run assumption checker
checker = LinearRegressionChecker(
    X=X_for_assumption,
    y_true=y_true_for_assumption,
    y_pred=y_pred_for_assumption,
    model_name="Statsmodels OLS - Basic + Squared + Selected Interactions",
    output_dir="sl_results",
    independence_note=(
        "The dataset contains individual-level customer records with no repeated "
        "measures or time-series structure."
    )
)

# Run method (run_all_checks) in checker
assumption_summary = checker.run_all_checks(
    ordered=False,  #independence is assessed based on data design
    alpha=0.05,
    show_corr=True,
    save_csv=True,
    csv_filename="ols_assumption_checking_summary.csv"
)

assumption_summary

