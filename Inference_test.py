import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")


# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH  = os.path.join(SCRIPT_DIR, "marketing_campaign_cleaned.csv")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "sl_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RNG = np.random.default_rng(42)


TARGET = "TotalSpending"

edu_order = {"Basic": 0, "Graduation": 1, "Master": 2, "PhD": 3}
center_cols = [
    "Income", "NumCatalogPurchases", "NumStorePurchases",
    "NumWebPurchases", "NumWebVisitsMonth", "Children",
]

feature_cols = [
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
]

FEAT_LABELS = {
    "Income_c": "Income",
    "NumCatalogPurchases_c": "Catalog purchases",
    "NumStorePurchases_c": "Store purchases",
    "NumWebPurchases_c": "Web purchases",
    "NumWebVisitsMonth_c": "Web visits / month",
    "Children_c": "Children",
    "NumWebPurchases_sq": "Web purchases^2",
    "NumWebVisitsMonth_sq": "Web visits^2",
    "Income_x_NumStorePurchases": "Income x Store purchases",
    "Education_enc": "Education level",
}


def build_design(data):
    """Create the exact final 10-feature design used in Assump_check_fix.py."""
    out = data.copy()
    out["Education_enc"] = out["Education"].map(edu_order)
    if out["Education_enc"].isna().any():
        unknown = out.loc[out["Education_enc"].isna(), "Education"].unique()
        raise ValueError(f"Unknown Education values: {unknown.tolist()}")

    for col in center_cols:
        out[col + "_c"] = out[col] - out[col].mean()

    out["NumWebPurchases_sq"] = out["NumWebPurchases_c"] ** 2
    out["NumWebVisitsMonth_sq"] = out["NumWebVisitsMonth_c"] ** 2
    out["Income_x_NumStorePurchases"] = (
        out["Income_c"] * out["NumStorePurchases_c"]
    )

    X_local = out[feature_cols].copy()
    y_local = np.log1p(out[TARGET])
    X_const_local = sm.add_constant(X_local, has_constant="add")
    return X_local, y_local, X_const_local


def fit_final_wls(data):
    """Fit the same final WLS pipeline as Assump_check_fix.py."""
    X_local, y_local, X_const_local = build_design(data)

    ols_first = sm.OLS(y_local, X_const_local).fit(cov_type="HC3")
    resid_first = y_local - ols_first.predict(X_const_local)
    log_resid_sq = np.log(resid_first ** 2 + 1e-8)
    var_model_local = sm.OLS(log_resid_sq, X_const_local).fit()

    pred_var_local = np.exp(var_model_local.predict(X_const_local))
    weights_local = 1.0 / pred_var_local
    weights_local = np.clip(
        weights_local,
        np.percentile(weights_local, 1),
        np.percentile(weights_local, 99),
    )

    wls_model_local = sm.WLS(
        y_local, X_const_local, weights=weights_local
    ).fit(cov_type="HC3")

    return X_local, y_local, X_const_local, var_model_local, pred_var_local, weights_local, wls_model_local


df = pd.read_csv(DATA_PATH)
X, y, X_with_const, var_model, pred_var, weights, wls_model = fit_final_wls(df)

y_pred_wls = wls_model.predict(X_with_const)
residuals_wls = y - y_pred_wls
weighted_residuals_wls = np.sqrt(weights) * residuals_wls

n_obs = len(y)
n_feat = len(feature_cols)
n_param = n_feat + 1

y_orig = df[TARGET].to_numpy(dtype=float)
y_pred_orig = np.expm1(np.asarray(y_pred_wls, dtype=float))
unweighted_log_r2 = 1 - np.sum((y - y_pred_wls) ** 2) / np.sum((y - y.mean()) ** 2)
original_scale_r2 = 1 - np.sum((y_orig - y_pred_orig) ** 2) / np.sum((y_orig - y_orig.mean()) ** 2)


print("WLS model ready. All coefficient inference uses WLS + HC3 robust SEs.")
print(f"  Observations : {n_obs}")
print(f"  Predictors : {n_feat} (+ intercept)")
print(f"  Weighted R2, log scale (WLS) : {wls_model.rsquared:.4f}")
print(f"  Adj weighted R2, log scale : {wls_model.rsquared_adj:.4f}")
print(f"  Unweighted R2, log scale : {unweighted_log_r2:.4f}")
print(f"  Apparent R2, original scale : {original_scale_r2:.4f}")



# SECTION 1 - Model fit summary

fit_summary = pd.DataFrame([{
    "n_obs": n_obs,
    "n_predictors": n_feat,
    "Weighted_R2_log_scale": wls_model.rsquared,
    "Weighted_Adj_R2_log_scale": wls_model.rsquared_adj,
    "Unweighted_R2_log_scale": unweighted_log_r2,
    "Apparent_R2_original_scale": original_scale_r2,
    "AIC": wls_model.aic,
    "BIC": wls_model.bic,
    "Log_Likelihood": wls_model.llf,
    "F_stat": wls_model.fvalue,
    "F_pvalue": wls_model.f_pvalue,
    "df_model": wls_model.df_model,
    "df_resid": wls_model.df_resid,
    "MSE_resid_weighted": wls_model.mse_resid,
    "RMSE_resid_weighted": np.sqrt(wls_model.mse_resid),
}])

print(fit_summary.T.to_string(header=False))
fit_summary.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_fit_summary.csv"), index=False)
print("\nSaved: sl_results/inference_fit_summary.csv")


# SECTION 2 - Coefficient t-tests with 95% and 99% CIs
ci_95 = wls_model.conf_int(alpha=0.05)
ci_99 = wls_model.conf_int(alpha=0.01)

coef_table = pd.DataFrame({
    "Coef": wls_model.params,
    "RobustSE": wls_model.bse,
    "t_stat": wls_model.tvalues,
    "p_value": wls_model.pvalues,
    "CI95_lower": ci_95[0],
    "CI95_upper": ci_95[1],
    "CI99_lower": ci_99[0],
    "CI99_upper": ci_99[1],
})

coef_table["Sig_0.10"] = coef_table["p_value"] < 0.10
coef_table["Sig_0.05"] = coef_table["p_value"] < 0.05
coef_table["Sig_0.01"] = coef_table["p_value"] < 0.01


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


coef_table["Stars"] = coef_table["p_value"].apply(stars)

print(coef_table.round(5).to_string())
print("\nSignif. codes: *** p<0.001  ** p<0.01  * p<0.05  . p<0.10")

coef_table.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_coef_ttest.csv"))
print("Saved: sl_results/inference_coef_ttest.csv")


# SECTION 3 - Percent-change interpretation

direct_pct_terms = [
    "Income_c",
    "NumCatalogPurchases_c",
    "NumStorePurchases_c",
    "NumWebPurchases_c",
    "NumWebVisitsMonth_c",
    "Children_c",
    "Education_enc",
]
nonlinear_terms = [
    "NumWebPurchases_sq",
    "NumWebVisitsMonth_sq",
    "Income_x_NumStorePurchases",
]

pct_df = coef_table.drop("const", errors="ignore")[
    ["Coef", "CI95_lower", "CI95_upper", "CI99_lower", "CI99_upper", "p_value", "Stars"]
].copy()

pct_df["Direct_pct_interpretation"] = pct_df.index.isin(direct_pct_terms)
pct_df["Term_type"] = np.where(
    pct_df.index.isin(nonlinear_terms), "nonlinear_or_interaction", "linear_main_effect"
)
pct_df["Interpretation_note"] = np.where(
    pct_df["Direct_pct_interpretation"],
    "Direct exp(beta)-1 interpretation is usable for this coefficient.",
    "Do not interpret exp(beta)-1 directly; use marginal effects.",
)

for col in ["Coef", "CI95_lower", "CI95_upper", "CI99_lower", "CI99_upper"]:
    pct_df[f"PctChg_{col}"] = np.where(
        pct_df["Direct_pct_interpretation"],
        (np.exp(pct_df[col]) - 1) * 100,
        np.nan,
    )

cols_show = [
    "Term_type",
    "PctChg_Coef",
    "PctChg_CI95_lower",
    "PctChg_CI95_upper",
    "p_value",
    "Stars",
    "Interpretation_note",
]
print(pct_df[cols_show].round(4).to_string())
print("\nNote: squared and interaction terms are interpreted in Sections 9-10 via marginal effects.")

pct_df.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_pct_change.csv"))
print("Saved: sl_results/inference_pct_change.csv")


# SECTION 4 - Overall model F-test

f_stat = wls_model.fvalue
f_pvalue = wls_model.f_pvalue
df_model = wls_model.df_model
df_resid = wls_model.df_resid

slope_names = [c for c in wls_model.params.index if c != "const"]
R_all = np.zeros((len(slope_names), n_param))
param_names = list(wls_model.params.index)
for i, name in enumerate(slope_names):
    R_all[i, param_names.index(name)] = 1.0

wald_all = wls_model.wald_test(R_all, scalar=True, use_f=True)

print(f"F-statistic       : {f_stat:.4f}")
print(f"p-value           : {f_pvalue:.6f}")
print(f"HC3 Robust Wald F : {float(wald_all.statistic):.4f}")
print(f"HC3 Robust Wald p : {float(wald_all.pvalue):.6f}")
print("H0                : all slope coefficients = 0")
print("Conclusion        : " + ("Reject H0" if float(wald_all.pvalue) < 0.05 else "Fail to reject H0"))

overall_f_df = pd.DataFrame([{
    "F_stat": f_stat,
    "df_model": int(df_model),
    "df_resid": int(df_resid),
    "p_value": f_pvalue,
    "HC3_Wald_F": float(wald_all.statistic),
    "HC3_Wald_p": float(wald_all.pvalue),
    "Conclusion": "Reject H0" if float(wald_all.pvalue) < 0.05 else "Fail to reject H0",
}])
overall_f_df.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_overall_ftest.csv"), index=False)
print("Saved: sl_results/inference_overall_ftest.csv")


# SECTION 5 - Partial F-tests (Wald) for feature groups

feature_groups = {
    "Purchase channels": [
        "NumCatalogPurchases_c", "NumStorePurchases_c", "NumWebPurchases_c"],
    "Nonlinear (squared) terms": [
        "NumWebPurchases_sq", "NumWebVisitsMonth_sq"],
    "Interaction term": [
        "Income_x_NumStorePurchases"],
    "Customer-level controls": [
        "Income_c", "Children_c", "NumWebVisitsMonth_c", "Education_enc"],
}

partial_rows = []

for group_name, group_feats in feature_groups.items():
    R_g = np.zeros((len(group_feats), n_param))
    for i, feat in enumerate(group_feats):
        R_g[i, param_names.index(feat)] = 1.0
    wald = wls_model.wald_test(R_g, scalar=True, use_f=True)
    f_val = float(wald.statistic)
    p_val = float(wald.pvalue)
    sig = p_val < 0.05

    print(f"Group : {group_name}")
    print(f"Features : {group_feats}")
    print(f"Wald F : {f_val:.4f}  |  p-value : {p_val:.6f}  |  "
          + ("Jointly significant" if sig else "NOT jointly significant"))
    print()

    partial_rows.append({
        "Group": group_name,
        "Features": str(group_feats),
        "Wald_F": f_val,
        "p_value": p_val,
        "Jointly_sig": sig,
    })

partial_df = pd.DataFrame(partial_rows)
partial_df.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_partial_ftests.csv"), index=False)
print("Saved: sl_results/inference_partial_ftests.csv")


# SECTION 6 - Multiple comparison correction

slopes_ct = coef_table.drop("const", errors="ignore").copy()
raw_pvals = slopes_ct["p_value"].values

bonf_rej, bonf_p, _, _ = multipletests(raw_pvals, alpha=0.05, method="bonferroni")
bh_rej, bh_p, _, _ = multipletests(raw_pvals, alpha=0.05, method="fdr_bh")

mc_df = slopes_ct[["p_value"]].copy()
mc_df["p_bonferroni"] = bonf_p
mc_df["sig_bonferroni"] = bonf_rej
mc_df["p_BH_FDR"] = bh_p
mc_df["sig_BH_FDR"] = bh_rej

print(mc_df.round(5).to_string())
mc_df.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_multiple_comparison.csv"))
print("\nSaved: sl_results/inference_multiple_comparison.csv")


# SECTION 7 - Bootstrap CIs

print("\n[ 7. Bootstrap CIs - full WLS pipeline, percentile method ]\n")

N_BOOT = 10_000
p_names = list(wls_model.params.index)
boot_mat = np.empty((N_BOOT, len(p_names)))
boot_failures = 0

for b in range(N_BOOT):
    idx = RNG.integers(0, n_obs, size=n_obs)
    df_b = df.iloc[idx].copy()
    try:
        X_b, y_b, Xc_b = build_design(df_b)
        Xb_np = Xc_b.to_numpy(dtype=float)
        yb_np = y_b.to_numpy(dtype=float)

        ols_beta_b = np.linalg.lstsq(Xb_np, yb_np, rcond=None)[0]
        resid_b = yb_np - Xb_np @ ols_beta_b
        log_resid_sq_b = np.log(resid_b ** 2 + 1e-8)
        var_beta_b = np.linalg.lstsq(Xb_np, log_resid_sq_b, rcond=None)[0]

        pred_var_b = np.exp(Xb_np @ var_beta_b)
        wb = 1.0 / pred_var_b
        wb = np.clip(wb, np.percentile(wb, 1), np.percentile(wb, 99))

        sqrt_wb = np.sqrt(wb)
        boot_mat[b] = np.linalg.lstsq(
            Xb_np * sqrt_wb[:, None],
            yb_np * sqrt_wb,
            rcond=None,
        )[0]
    except Exception:
        boot_failures += 1
        boot_mat[b] = np.nan

if boot_failures:
    print(f"Bootstrap warning: {boot_failures} failed replicates were ignored.")

boot_ci = pd.DataFrame({
    "Coef": wls_model.params.values,
    "Boot_CI95_low": np.nanpercentile(boot_mat, 2.5, axis=0),
    "Boot_CI95_high": np.nanpercentile(boot_mat, 97.5, axis=0),
    "Boot_CI99_low": np.nanpercentile(boot_mat, 0.5, axis=0),
    "Boot_CI99_high": np.nanpercentile(boot_mat, 99.5, axis=0),
    "Boot_SE": np.nanstd(boot_mat, axis=0),
    "Boot_Bias": np.nanmean(boot_mat, axis=0) - wls_model.params.values,
    "Bootstrap_failures": boot_failures,
}, index=p_names)

print(boot_ci.round(5).to_string())
print("\nInterpretation: bootstrap CIs recompute feature centering, WLS weights, and WLS coefficients.")

boot_ci.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_bootstrap_ci.csv"))
print("Saved: sl_results/inference_bootstrap_ci.csv")


# SECTION 8 - Prediction intervals for representative profiles

profiles = {
    "All-mean": X.mean().copy(),
    "High income + high store": X.mean().copy(),
    "Low income + low store": X.mean().copy(),
    "High web + low catalog": X.mean().copy(),
    "High children": X.mean().copy(),
}
profiles["High income + high store"][["Income_c", "NumStorePurchases_c"]] = [
    X["Income_c"].quantile(0.90), X["NumStorePurchases_c"].quantile(0.90)]
profiles["Low income + low store"][["Income_c", "NumStorePurchases_c"]] = [
    X["Income_c"].quantile(0.10), X["NumStorePurchases_c"].quantile(0.10)]
profiles["High web + low catalog"][["NumWebPurchases_c", "NumCatalogPurchases_c"]] = [
    X["NumWebPurchases_c"].quantile(0.90), X["NumCatalogPurchases_c"].quantile(0.10)]
profiles["High children"]["Children_c"] = X["Children_c"].quantile(0.90)

for _, prof in profiles.items():
    prof["NumWebPurchases_sq"] = prof["NumWebPurchases_c"] ** 2
    prof["NumWebVisitsMonth_sq"] = prof["NumWebVisitsMonth_c"] ** 2
    prof["Income_x_NumStorePurchases"] = prof["Income_c"] * prof["NumStorePurchases_c"]

pred_rows = []
weight_clip_low = np.percentile(weights, 1)
weight_clip_high = np.percentile(weights, 99)

for name, prof in profiles.items():
    xp = sm.add_constant(pd.DataFrame([prof]), has_constant="add")
    xp = xp[p_names]

    raw_profile_weight = 1.0 / float(np.exp(var_model.predict(xp)).iloc[0])
    profile_weight = float(np.clip(raw_profile_weight, weight_clip_low, weight_clip_high))

    pred_res = wls_model.get_prediction(xp, weights=np.array([profile_weight]))
    frame = pred_res.summary_frame(alpha=0.05)

    lm = frame["mean"].iloc[0]
    lcl = frame["mean_ci_lower"].iloc[0]
    lcu = frame["mean_ci_upper"].iloc[0]
    lpl = frame["obs_ci_lower"].iloc[0]
    lpu = frame["obs_ci_upper"].iloc[0]

    pred_rows.append({
        "Profile": name,
        "Profile_weight": round(profile_weight, 6),
        "LogY_pred": round(lm, 4),
        "TotalSpend_pred": round(np.expm1(lm), 2),
        "TotalSpend_CI95_low": round(np.expm1(lcl), 2),
        "TotalSpend_CI95_high": round(np.expm1(lcu), 2),
        "TotalSpend_PI95_low": round(np.expm1(lpl), 2),
        "TotalSpend_PI95_high": round(np.expm1(lpu), 2),
    })

    print(f"Profile : {name}")
    print(f"  WLS profile weight : {profile_weight:.6f}")
    print(f"  Predicted TotalSpending : {np.expm1(lm):.2f}")
    print(f"  95% Confidence Interval : [{np.expm1(lcl):.2f}, {np.expm1(lcu):.2f}]")
    print(f"  95% Prediction Interval y y y y: [{np.expm1(lpl):.2f}, {np.expm1(lpu):.2f}]")
    print()

pred_df = pd.DataFrame(pred_rows)
pred_df.to_csv(os.path.join(OUTPUT_DIR, "inference_prediction_intervals.csv"), index=False)
print("Saved: sl_results/inference_prediction_intervals.csv")


# SECTION 9 - Marginal effects at the mean
X_mean_s = X.mean()
X_mean_df = pd.DataFrame([X_mean_s])
X_mean_c = sm.add_constant(X_mean_df, has_constant="add")[p_names]
log_y_at_mean = wls_model.predict(X_mean_c).iloc[0]
scale_factor = np.exp(log_y_at_mean)

print(f"WLS predicted TotalSpending at all-mean : {np.expm1(log_y_at_mean):.2f}")

beta = wls_model.params
mem_rows = []

for feat in X.columns:
    if feat == "NumStorePurchases_c":
        total_b = beta.get("NumStorePurchases_c", 0) + beta.get("Income_x_NumStorePurchases", 0) * 0.0
        mem_rows.append({
            "Feature": "NumStorePurchases (combined)",
            "MarginalEffect_dollar": scale_factor * total_b,
            "Note": "linear + interaction at means (Income_c=0)",
        })
        continue
    if feat == "Income_x_NumStorePurchases":
        continue

    if feat == "NumWebPurchases_sq":
        total_b = beta.get("NumWebPurchases_c", 0) + 2 * beta.get("NumWebPurchases_sq", 0) * 0.0
        mem_rows.append({
            "Feature": "NumWebPurchases (combined)",
            "MarginalEffect_dollar": scale_factor * total_b,
            "Note": "linear + squared at means",
        })
        continue
    if feat == "NumWebPurchases_c":
        continue

    if feat == "NumWebVisitsMonth_sq":
        total_b = beta.get("NumWebVisitsMonth_c", 0) + 2 * beta.get("NumWebVisitsMonth_sq", 0) * 0.0
        mem_rows.append({
            "Feature": "NumWebVisitsMonth (combined)",
            "MarginalEffect_dollar": scale_factor * total_b,
            "Note": "linear + squared at means",
        })
        continue
    if feat == "NumWebVisitsMonth_c":
        continue

    mem_rows.append({
        "Feature": feat,
        "MarginalEffect_dollar": scale_factor * beta.get(feat, 0.0),
        "Note": "linear at means",
    })

mem_df = pd.DataFrame(mem_rows).set_index("Feature")
print(mem_df.round(4).to_string())
print("\nInterpretation: estimated dollar change in TotalSpending per one-unit increase at sample means.")

mem_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "inference_marginal_effects_at_mean.csv"))
print("Saved: sl_results/inference_marginal_effects_at_mean.csv")


# SECTION 10 - Interaction marginal effect at different income levels


income_mean = df["Income"].mean()
income_pctls = np.percentile(df["Income"], [10, 50, 90])
income_labels = ["P10 (low)", "P50 (median)", "P90 (high)"]

b_store = beta["NumStorePurchases_c"]
b_inter = beta["Income_x_NumStorePurchases"]
inter_rows = []

for label, inc in zip(income_labels, income_pctls):
    inc_c = inc - income_mean
    dlogY_dStore = b_store + b_inter * inc_c
    X_sc = X_mean_s.copy()
    X_sc["Income_c"] = inc_c
    X_sc["Income_x_NumStorePurchases"] = X_sc["Income_c"] * X_sc["NumStorePurchases_c"]
    X_sc_c = sm.add_constant(pd.DataFrame([X_sc]), has_constant="add")[p_names]
    log_yhat = wls_model.predict(X_sc_c).iloc[0]
    yhat = np.expm1(log_yhat)
    me_dollar = np.exp(log_yhat) * dlogY_dStore

    inter_rows.append({
        "Income_level": label,
        "Income": round(inc, 0),
        "Income_c": round(inc_c, 2),
        "dLogY_dStore": round(dlogY_dStore, 5),
        "Predicted_TotalSpending": round(yhat, 2),
        "ME_dollar_per_store_purchase": round(me_dollar, 2),
    })
    print(f"Income level : {label} (Income = {inc:.0f}, centered = {inc_c:.1f})")
    print(f" dlog(Y)/d(Store) = {dlogY_dStore:.5f}")
    print(f" Predicted TotalSpend = {yhat:.2f}")
    print(f" Marginal effect ($) = {me_dollar:.2f}\n")

inter_df = pd.DataFrame(inter_rows)
inter_df.to_csv(os.path.join(OUTPUT_DIR, "inference_interaction_marginal_effects.csv"), index=False)
print("Saved: sl_results/inference_interaction_marginal_effects.csv")


# SECTION 11 - Standardized beta coefficients

sd_y = y.std()
std_rows = []
for feat in X.columns:
    if feat not in wls_model.params.index:
        continue
    sd_x = X[feat].std()
    raw_b = wls_model.params[feat]
    std_b = raw_b * (sd_x / sd_y)
    std_rows.append({
        "Feature": feat,
        "RawCoef": raw_b,
        "SD_x": sd_x,
        "SD_y": sd_y,
        "StdBeta": std_b,
    })

std_df = (
    pd.DataFrame(std_rows)
    .set_index("Feature")
    .sort_values("StdBeta", key=np.abs, ascending=False)
)

print(std_df[["RawCoef", "StdBeta"]].round(4).to_string())
std_df.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_standardized_betas.csv"))
print("Saved: sl_results/inference_standardized_betas.csv")


# SECTION 12 - Coefficient forest plot

print("\n[ 12. Coefficient Forest Plot ]\n")

plot_df = coef_table.drop("const", errors="ignore").copy()
plot_df.index = [FEAT_LABELS.get(f, f) for f in plot_df.index]
plot_df = plot_df.sort_values("Coef", ascending=True)
clr = np.where(plot_df["Coef"] >= 0, "#2A6496", "#A94442")
y_pos = np.arange(len(plot_df))

plt.rcParams["font.family"] = "DejaVu Sans"
fig, (ax_main, ax_val) = plt.subplots(
    ncols=2,
    figsize=(11, 6.5),
    sharey=True,
    gridspec_kw={"width_ratios": [4.5, 1.2], "wspace": 0.02},
)

for i, (_, row) in enumerate(plot_df.iterrows()):
    ax_main.plot(
        [row["CI95_lower"], row["CI95_upper"]],
        [i, i],
        color="#444",
        linewidth=1.8,
        solid_capstyle="round",
        zorder=1,
    )
    ax_main.scatter(
        row["Coef"],
        i,
        s=70,
        color=clr[i],
        edgecolor="white",
        linewidth=0.9,
        zorder=2,
    )

ax_main.axvline(0, color="#555", linewidth=1.1, linestyle="--", alpha=0.8)
ax_main.set_yticks(y_pos)
ax_main.set_yticklabels(plot_df.index, fontsize=10)
ax_main.set_xlabel("Coefficient on log(TotalSpending + 1) [WLS, HC3 95% CI]", fontsize=11)
ax_main.set_title("WLS Coefficients - 95% HC3-Robust Confidence Intervals", fontsize=13, weight="bold", pad=10)
ax_main.grid(axis="x", color="#E0E0E0", linewidth=0.7)
ax_main.set_axisbelow(True)
for sp in ["top", "right", "left"]:
    ax_main.spines[sp].set_visible(False)
ax_main.spines["bottom"].set_color("#999")
ax_main.tick_params(axis="y", length=0)
xr = plot_df["CI95_upper"].max() - plot_df["CI95_lower"].min()
ax_main.set_xlim(plot_df["CI95_lower"].min() - 0.08 * xr, plot_df["CI95_upper"].max() + 0.08 * xr)

ax_val.set_xlim(0, 1)
ax_val.set_xticks([])
ax_val.set_yticks(y_pos)
ax_val.tick_params(axis="y", left=False, labelleft=False)
for sp in ax_val.spines.values():
    sp.set_visible(False)
ax_val.set_title("Coef   p", fontsize=10, weight="bold", pad=10)
for i, (_, row) in enumerate(plot_df.iterrows()):
    ax_val.text(0.05, i, f"{row['Coef']:+.4f} {row['Stars']}", va="center", ha="left", fontsize=9.5, color="#222")

fig.text(0.74, 0.03, "Blue = positive   Red = negative   *** <.001  ** <.01  * <.05  . <.10", ha="center", fontsize=8.5, color="#555")
plt.subplots_adjust(left=0.28, right=0.97, top=0.90, bottom=0.11)
plt.savefig(os.path.join(OUTPUT_DIR, "inference_coefficient_plot.png"), dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved: sl_results/inference_coefficient_plot.png")


# SECTION 13 - Residual diagnostic plots

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(y_pred_wls, y, alpha=0.25, s=14, color="#1A5276", edgecolors="none")
lims = [min(y_pred_wls.min(), y.min()), max(y_pred_wls.max(), y.max())]
ax.plot(lims, lims, color="#C0392B", linewidth=1.3, linestyle="--", label="Perfect fit")
ax.set_xlabel("WLS fitted values [log(TotalSpending + 1)]", fontsize=11)
ax.set_ylabel("Actual values [log(TotalSpending + 1)]", fontsize=11)
ax.set_title("Fitted vs Actual - WLS Model", fontsize=13, weight="bold")
ax.legend(frameon=False, fontsize=10)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "inference_fitted_vs_actual.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved: sl_results/inference_fitted_vs_actual.png")

n_cols = 3
n_rows = int(np.ceil(n_feat / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
axes_flat = axes.flatten()

for i, feat in enumerate(feature_cols):
    ax = axes_flat[i]
    ax.scatter(X[feat], weighted_residuals_wls, alpha=0.20, s=10, color="#1A5276", edgecolors="none")
    ax.axhline(0, color="#C0392B", linewidth=1.1, linestyle="--")
    ax.set_xlabel(FEAT_LABELS.get(feat, feat), fontsize=9)
    ax.set_ylabel("Weighted residual" if i % n_cols == 0 else "", fontsize=9)
    ax.tick_params(labelsize=8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

for j in range(n_feat, len(axes_flat)):
    axes_flat[j].set_visible(False)

fig.suptitle("WLS Weighted Residuals vs Each Predictor", fontsize=14, weight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "inference_weighted_residuals_vs_predictors.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved: sl_results/inference_weighted_residuals_vs_predictors.png")

resid_export = pd.DataFrame({
    "y_log": y,
    "y_pred_log": y_pred_wls,
    "raw_residual": residuals_wls,
    "weighted_residual": weighted_residuals_wls,
    "weight": weights,
})
resid_export.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_residuals.csv"), index=False)
print("Saved: sl_results/inference_residuals.csv")


# SECTION 14 - Influence diagnostics

X_np2 = X_with_const.to_numpy(dtype=float)
w_np2 = np.asarray(weights, dtype=float)
sqrt_w = np.sqrt(w_np2)
X_w = X_np2 * sqrt_w[:, None]
y_np2 = y.to_numpy(dtype=float)
yhat_np2 = np.asarray(y_pred_wls, dtype=float)
resid_raw_np = y_np2 - yhat_np2
resid_w_np = sqrt_w * resid_raw_np

p_diag = X_np2.shape[1]
xtx_inv = np.linalg.pinv(X_w.T @ X_w)
leverage = np.sum((X_w @ xtx_inv) * X_w, axis=1)
mse_w_diag = np.sum(resid_w_np ** 2) / (n_obs - p_diag)
stud_resid = resid_w_np / np.sqrt(mse_w_diag * np.maximum(1 - leverage, 1e-12))
cooks_d = (stud_resid ** 2 / p_diag) * (leverage / np.maximum(1 - leverage, 1e-12))

thresh_cook = 4 / n_obs
thresh_lev = 2 * (n_feat + 1) / n_obs

infl_df = pd.DataFrame({
    "Cooks_D": cooks_d,
    "Leverage": leverage,
    "Stud_Resid": stud_resid,
}, index=y.index)
infl_df["High_Cooks"] = infl_df["Cooks_D"] > thresh_cook
infl_df["High_Leverage"] = infl_df["Leverage"] > thresh_lev
infl_df["Outlier_y"] = infl_df["Stud_Resid"].abs() > 2

n_cooks = infl_df["High_Cooks"].sum()
n_leverage = infl_df["High_Leverage"].sum()
n_outlier = infl_df["Outlier_y"].sum()

print(f"Cook's D threshold (4/n) : {thresh_cook:.5f} -> {n_cooks} obs above")
print(f"Leverage threshold (2(k+1)/n) : {thresh_lev:.5f} -> {n_leverage} obs above")
print(f"Studentized residual |SR| > 2 : {n_outlier} potential y-outliers")
print("\nTop influential obs by Cook's D:")
print(infl_df.sort_values("Cooks_D", ascending=False).head(10).round(5).to_string())

infl_df.round(6).to_csv(os.path.join(OUTPUT_DIR, "inference_influence_diagnostics.csv"))
print("\nSaved: sl_results/inference_influence_diagnostics.csv")


# SECTION 15 - Influence plots

fig, ax = plt.subplots(figsize=(9, 4))
ax.stem(np.arange(len(cooks_d)), cooks_d, linefmt="#AAAAAA", markerfmt=" ", basefmt=" ")
ax.axhline(thresh_cook, color="#C05070", linestyle="--", linewidth=1.2, label=f"Threshold 4/n = {thresh_cook:.4f}")
ax.set_xlabel("Observation index", fontsize=11)
ax.set_ylabel("Cook's Distance", fontsize=11)
ax.set_title("Cook's Distance - WLS Influential Observations", fontsize=13, weight="bold")
ax.legend(fontsize=10, frameon=False)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "inference_cooks_distance.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved: sl_results/inference_cooks_distance.png")

fig, ax = plt.subplots(figsize=(8, 5.5))
bubble_sizes = np.clip(cooks_d / thresh_cook * 30, 5, 300)
ax.scatter(leverage, stud_resid, s=bubble_sizes, alpha=0.45, color="#1A5276", edgecolors="none")
ax.axhline(2, color="#C0392B", linestyle="--", linewidth=1.0, alpha=0.7, label="|Stud resid| = 2")
ax.axhline(-2, color="#C0392B", linestyle="--", linewidth=1.0, alpha=0.7)
ax.axvline(thresh_lev, color="#E67E22", linestyle="--", linewidth=1.0, alpha=0.7, label=f"Leverage threshold = {thresh_lev:.3f}")

top5_idx = infl_df["Cooks_D"].nlargest(5).index
for idx in top5_idx:
    loc = y.index.get_loc(idx)
    ax.annotate(str(idx), (leverage[loc], stud_resid[loc]), textcoords="offset points", xytext=(5, 4), fontsize=8, color="#333")

ax.set_xlabel("Leverage", fontsize=11)
ax.set_ylabel("Studentized residual", fontsize=11)
ax.set_title("Leverage vs Studentized Residual\n(bubble size proportional to Cook's Distance)", fontsize=12, weight="bold")
ax.legend(fontsize=9, frameon=False)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "inference_leverage_vs_studresid.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved: sl_results/inference_leverage_vs_studresid.png")


# SECTION 16 - Master inference summary table

master_rows = []

for feat in coef_table.index:
    row = coef_table.loc[feat]
    bc = boot_ci.loc[feat]
    master_rows.append({
        "Section": "Coefficient t-test",
        "Feature": feat,
        "Metric": "Coef / t / p / 95%CI / 99%CI",
        "Value": (
            f"b={row['Coef']:+.4f}  t={row['t_stat']:+.3f}  "
            f"p={row['p_value']:.4f}{row['Stars']}  "
            f"95%CI=[{row['CI95_lower']:.4f},{row['CI95_upper']:.4f}]  "
            f"99%CI=[{row['CI99_lower']:.4f},{row['CI99_upper']:.4f}]"
        ),
        "Conclusion": "Sig at 5%" if row["Sig_0.05"] else ("Sig at 10%" if row["Sig_0.10"] else "Not sig"),
    })
    master_rows.append({
        "Section": "Bootstrap CI",
        "Feature": feat,
        "Metric": "Boot 95%CI / 99%CI / Bias",
        "Value": (
            f"95%CI=[{bc['Boot_CI95_low']:.4f},{bc['Boot_CI95_high']:.4f}]  "
            f"99%CI=[{bc['Boot_CI99_low']:.4f},{bc['Boot_CI99_high']:.4f}]  "
            f"bias={bc['Boot_Bias']:+.5f}"
        ),
        "Conclusion": "Full-pipeline bootstrap robustness check",
    })
    if feat != "const" and feat in mc_df.index:
        mc = mc_df.loc[feat]
        master_rows.append({
            "Section": "Multiple comparison",
            "Feature": feat,
            "Metric": "Bonferroni p / BH-FDR p",
            "Value": f"Bonf p={mc['p_bonferroni']:.5f}  BH p={mc['p_BH_FDR']:.5f}",
            "Conclusion": "Sig (Bonf)" if mc["sig_bonferroni"] else ("Sig (BH only)" if mc["sig_BH_FDR"] else "Not sig after correction"),
        })

master_rows.append({
    "Section": "Model fit",
    "Feature": "ALL",
    "Metric": "Weighted R2 / Adj-R2 / AIC / BIC",
    "Value": (
        f"Weighted R2={wls_model.rsquared:.4f}  "
        f"Adj weighted R2={wls_model.rsquared_adj:.4f}  "
        f"AIC={wls_model.aic:.2f}  BIC={wls_model.bic:.2f}"
    ),
    "Conclusion": "WLS log-scale model fit",
})
master_rows.append({
    "Section": "Overall F-test",
    "Feature": "ALL slopes",
    "Metric": "HC3 Wald-F / p",
    "Value": f"F={float(wald_all.statistic):.4f}  df=({int(df_model)},{int(df_resid)})  p={float(wald_all.pvalue):.2e}",
    "Conclusion": "Reject H0" if float(wald_all.pvalue) < 0.05 else "Fail to reject H0",
})
for pr in partial_rows:
    master_rows.append({
        "Section": "Partial F-test",
        "Feature": pr["Group"],
        "Metric": "Wald-F / p",
        "Value": f"F={pr['Wald_F']:.4f}  p={pr['p_value']:.4f}",
        "Conclusion": "Jointly sig" if pr["Jointly_sig"] else "NOT jointly sig",
    })
master_rows.append({
    "Section": "Influence",
    "Feature": "ALL obs",
    "Metric": "Cook's D / leverage / outliers",
    "Value": f"Cook's D flagged: {n_cooks}  |  High leverage: {n_leverage}  |  |SR|>2: {n_outlier}",
    "Conclusion": "Investigate flagged observations",
})

master_df = pd.DataFrame(master_rows)
print(master_df.to_string(index=False))
master_df.to_csv(os.path.join(OUTPUT_DIR, "inference_master_summary.csv"), index=False)
print("\nSaved: sl_results/inference_master_summary.csv")


# FINAL CONSOLE SUMMARY

print("INFERENCE COMPLETE - all outputs saved to sl_results/")
sig05 = coef_table[coef_table["Sig_0.05"]].index.tolist()
ns = coef_table[~coef_table["Sig_0.05"]].index.tolist()
print(f" Sig at p<0.05 : {sig05}")
print(f" Not sig : {ns}")
print(f" Overall HC3 Wald p-value : {float(wald_all.pvalue):.2e}")
print(f" Weighted R2 / Adj weighted R2  : {wls_model.rsquared:.4f} / {wls_model.rsquared_adj:.4f}")
print(f" Unweighted log R2 : {unweighted_log_r2:.4f}")
print(f" Apparent original-scale R2 : {original_scale_r2:.4f}")
print(f" AIC / BIC : {wls_model.aic:.2f} / {wls_model.bic:.2f}")
print(f" Influential obs : {n_cooks} (Cook's D > 4/n)")
print(f" High-leverage obs : {n_leverage}")
print(f" y-outliers |SR|>2 : {n_outlier}")
print()
print("  Output files:")
for fname in [
    "inference_fit_summary.csv",
    "inference_coef_ttest.csv",
    "inference_pct_change.csv",
    "inference_overall_ftest.csv",
    "inference_partial_ftests.csv",
    "inference_multiple_comparison.csv",
    "inference_bootstrap_ci.csv",
    "inference_prediction_intervals.csv",
    "inference_marginal_effects_at_mean.csv",
    "inference_interaction_marginal_effects.csv",
    "inference_standardized_betas.csv",
    "inference_coefficient_plot.png",
    "inference_fitted_vs_actual.png",
    "inference_weighted_residuals_vs_predictors.png",
    "inference_residuals.csv",
    "inference_influence_diagnostics.csv",
    "inference_cooks_distance.png",
    "inference_leverage_vs_studresid.png",
    "inference_master_summary.csv",
]:
    print(f" sl_results/{fname}")

