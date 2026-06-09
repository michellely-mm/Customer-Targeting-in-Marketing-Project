import pandas as pd
import numpy as np
import statsmodels.api as sm
import os
import importlib

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import assumption_checker
importlib.reload(assumption_checker)
from assumption_checker import LinearRegressionChecker

# Load data 

df = pd.read_csv("marketing_campaign_cleaned.csv")
TARGET = "TotalSpending"          # column we are modeling
os.makedirs("sl_results", exist_ok=True)  # create output folder if not exists

#  1. Feature engineering 

# Ordinal encode Education
# Use one ordered variable instead of dummies to reduce multicollinearity
# Basic=0, Graduation=1, Master=2, PhD=3
edu_order = {"Basic": 0, "Graduation": 1, "Master": 2, "PhD": 3}
df["Education_enc"] = df["Education"].map(edu_order)

# For each variable, subtract its mean so the centered variable has mean = 0
# This is necessary before creating squared and interaction terms:
    #without centering, x and x^2 are highly correlated, inflating VIF
center_cols = [
    "Income", "NumCatalogPurchases", "NumStorePurchases",
    "NumWebPurchases", "NumWebVisitsMonth", "Children"
]
for col in center_cols:
    df[col + "_c"] = df[col] - df[col].mean()

# Squared terms (from centered variables)
# Built from centered variables to capture nonlinear relationships found in EDA
# NumCatalogPurchases_sq was dropped because p = 0.823 after WLS fitting
df["NumWebPurchases_sq"]   = df["NumWebPurchases_c"]   ** 2
df["NumWebVisitsMonth_sq"] = df["NumWebVisitsMonth_c"] ** 2

# Interaction term (from centered variables)
# Captures whether the effect of NumStorePurchases on spending depends on Income
# Income_x_Children (p=0.741) and Income_x_NumCatalogPurchases (p=0.777) dropped
# This term was retained: p = 0.0002
df["Income_x_NumStorePurchases"] = df["Income_c"] * df["NumStorePurchases_c"]

# 2. Final feature set 

X = df[[
    "Income_c",
    "NumCatalogPurchases_c",
    "NumStorePurchases_c",
    "NumWebPurchases_c",
    "NumWebVisitsMonth_c",
    "Children_c",
    "NumWebPurchases_sq",
    "NumWebVisitsMonth_sq",
    "Income_x_NumStorePurchases",
    "Education_enc",
]].copy()

# Safety check: raise a clear error if any feature column is missing
missing = [col for col in X.columns if col not in df.columns]
if missing:
    raise ValueError(f"Missing features in df: {missing}")


# Log-transform the target variable
# log1p(x) = log(1 + x), safe when x = 0
# Reduces right skew of TotalSpending and stabilizes residual variance
y = np.log1p(df[TARGET])

# Add intercept column (constant) required by statsmodels
X_with_const = sm.add_constant(X, has_constant="add")

print("Features:", X.columns.tolist())
print("X shape:", X.shape)
print("y shape:", y.shape)


# 3. First-stage OLS to estimate residual variance
# Fit OLS on log(TotalSpending) with HC3 robust standard errors
# This is only used to get initial residuals for building WLS weights
# HC3 (heteroscedasticity-consistent covariance type 3) gives valid SE

ols_first = sm.OLS(y, X_with_const).fit(cov_type="HC3")

# Get predicted values and residuals from the first-stage OLS
y_pred_first  = ols_first.predict(X_with_const)
resid_first   = y - y_pred_first   # raw residuals: actual - predicted

# 4. Estimate per-observation variance for WLS weights
# We want to know: for each observation, how large is the residual variance?
# Approach: regress log(residual^2) on predictors
# This models how variance changes across the feature space

eps = 1e-8  # small constant to avoid log(0) when residual is exactly 0
 
# Take log of squared residuals (our proxy for variance at each observation)
log_resid_sq = np.log(resid_first ** 2 + eps)
 
# Fit auxiliary OLS: log(e^2) ~ X
# This estimates how variance depends on the predictors
variance_model = sm.OLS(log_resid_sq, X_with_const).fit()
 
# Predicted log-variance for each observation
pred_log_var = variance_model.predict(X_with_const)
 
# Convert back from log scale to variance scale: exp(log(var)) = var
pred_var = np.exp(pred_log_var)

# WLS weight = 1 / variance
# Observations with higher predicted variance get lower weight, so they influence the coefficients less
weights = 1 / pred_var
 
# Clip weights at 1st and 99th percentile to prevent extreme values from causing numerical instability in the WLS fitting
weights = np.clip(
    weights,
    np.percentile(weights, 1),
    np.percentile(weights, 99)
)

# 5. Final WLS model
# Fit WLS with the computed weights and HC3 robust standard errors
# WLS minimizes: sum( weights[i] * (y[i] - y_hat[i])^2 )
# HC3 ensures p-values and confidence intervals are valid under heteroscedasticity
wls_model = sm.WLS(y, X_with_const, weights=weights).fit(cov_type="HC3")
 
print(wls_model.summary())  # full statsmodels output with p-values, AIC, BIC
 
# Predicted values and residuals from the final WLS model
y_pred = wls_model.predict(X_with_const)
residuals = y - y_pred

# Collect key performance metrics into a single-row DataFrame
metrics = pd.DataFrame([{
    "Model": "WLS - log(TotalSpending) + HC3 Robust SE",
    "n_features": X.shape[1],
    "R2": r2_score(y, y_pred), # proportion of variance explained
    "Adjusted_R2": wls_model.rsquared_adj,  # R2 penalized for number of features
    "RMSE": np.sqrt(mean_squared_error(y, y_pred)), # root mean squared error (log scale)
    "MAE": mean_absolute_error(y, y_pred),  # mean absolute error (log scale)
    "AIC": wls_model.aic,   # lower is better; penalizes complexity
    "BIC": wls_model.bic    # stricter penalty than AIC
}])
 
# Coefficient table with significance flags
coef_table = pd.DataFrame({
    "Feature": wls_model.params.index,
    "Coefficient": wls_model.params.values, # estimated effect on log(TotalSpending)
    "Std_Error": wls_model.bse.values,  # HC3 robust standard error
    "t_value": wls_model.tvalues.values,    # coefficient / std_error
    "p_value": wls_model.pvalues.values,    # probability of observing this t if coef = 0
    "CI_lower": wls_model.conf_int()[0].values,  # 95% confidence interval lower bound
    "CI_upper": wls_model.conf_int()[1].values   # 95% confidence interval upper bound
})
# Mark which features are statistically significant at the 5% level
coef_table["Significant_0.05"] = coef_table["p_value"] < 0.05
 
print("\nModel Metrics:")
print(metrics.round(4).to_string(index=False))
print("\nCoefficient Table:")
print(coef_table.round(4).to_string(index=False))
 
# Save to CSV
metrics.round(4).to_csv("sl_results/final_wls_metrics.csv", index=False)
coef_table.round(6).to_csv("sl_results/final_wls_coefficients.csv", index=False)


# 7. Assumption checking
# WLS minimizes weighted squared errors, so the proper residuals to inspect are the weighted residuals: sqrt(w) * (y - y_hat)
# Passing raw residuals to the checker would give misleading diagnostics
 
sqrt_weights = np.sqrt(weights)
y_weighted = sqrt_weights * y   # weighted actual values
y_pred_weighted = sqrt_weights * y_pred # weighted predicted values
 
checker = LinearRegressionChecker(
    X=X, # feature matrix without constant
    y_true=y_weighted,
    y_pred=y_pred_weighted,
    model_name="Statsmodels WLS - Weighted Residual Diagnostics + Reduced Features",
    output_dir="sl_results",
    independence_note=(
        "The dataset contains individual-level customer records with no repeated measures or time-series structure."
    )
)
 
assumption_summary = checker.run_all_checks(
    ordered=False, # observations have no meaningful order (not time series)
    alpha=0.05, # significance level for BP test and Shapiro-Wilk
    show_corr=True, # show predictor correlation heatmap for multicollinearity
    save_csv=True,
    csv_filename="wls_weighted_residual_reduced_features_assumption_checking_summary.csv"
)
 
print(assumption_summary)
