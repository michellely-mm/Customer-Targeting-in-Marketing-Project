import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

from All_spending_models import TotalSpendingFeatureTransformer, MODEL_FEATURES


# Configuration
DATA_PATH = "marketing_campaign_cleaned.csv"
TARGET_COL = "TotalSpending"
OUTPUT_DIR = "conformal_results_xgb"
RANDOM_STATE = 42
TEST_SIZE = 0.10
ALPHA = 0.05    #our goal is 95%

N_BINS = 4  # quartiles
N_BINS_LIST = [4, 6, 8] # sensitivity analysis for Mondrian bin count
MIN_BIN_SIZE = 30   # fallback to global q_hat if bin too small
PRED_FLOOR = 10 # minimum predicted spending for relative width scaling
CAL_SIZES = [0.10, 0.20, 0.30]
ALPHA_GRID = [0.05, 0.04, 0.03]
REPEAT_SEEDS = list(range(1, 31))


# XGBoost hyperparameter search space
XGB_PARAM_GRID = {
    "model__n_estimators": [150, 300, 500, 800],
    "model__max_depth": [2, 3, 4, 5],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.10],
    "model__subsample": [0.70, 0.85, 1.00],
    "model__colsample_bytree": [0.70, 0.85, 1.00],
    "model__min_child_weight": [1, 3, 5, 8],
    "model__gamma": [0, 0.01, 0.10],
    "model__reg_alpha": [0, 0.01, 0.10, 1.00],
    "model__reg_lambda": [0.50, 1.00, 2.00, 5.00, 10.00],
}
XGB_N_ITER = 60

# CQR quantile model hyperparameter search space
# tree depth and learning rate than regularization
CQR_PARAM_GRID = {
    "n_estimators": [150, 300, 500],
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.05, 0.10],
    "subsample": [0.70, 0.85, 1.00],
    "colsample_bytree": [0.70, 0.85, 1.00],
    "min_child_weight": [1, 3, 5],
}
CQR_N_ITER = 30

def build_xgb_pipeline(params, random_state):
    return Pipeline([
        ("features", TotalSpendingFeatureTransformer()),
        ("model", XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
            **params,
        )),
    ])


# model predict log scale
def orig_scale_rmse_score(estimator, X, y_log):
    pred_log = estimator.predict(X)
    y_true = np.expm1(y_log)
    y_pred = np.maximum(np.expm1(pred_log), 0.0)
    return -float(np.sqrt(mean_squared_error(y_true, y_pred)))

# XGBoost hyperparameter tuning via RandomizedSearchCV
def tune_xgb(X_train, y_train_log, random_state, n_iter=XGB_N_ITER):
    """
    RandomizedSearchCV over the XGB_PARAM_GRID.
    Returns the best fitted pipeline.
    """
    base_pipeline = Pipeline([
        ("features", TotalSpendingFeatureTransformer()),
        ("model", XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        )),
    ])

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=XGB_PARAM_GRID,
        n_iter=n_iter,
        cv=5,
        scoring=orig_scale_rmse_score,
        refit=True,
        random_state=random_state,
        n_jobs=1,
    )
    search.fit(X_train, y_train_log)

    best_xgb_params = {
        k.replace("model__", ""): v
        for k, v in search.best_params_.items()
    }
    print(f"  Best XGB params: {best_xgb_params}")
    return search.best_estimator_, best_xgb_params


def tune_cqr_quantile_models(X_train, y_train_orig, random_state,
                              n_iter=CQR_N_ITER):
    """
    Train lower (alpha/2) and upper (1 - alpha/2) quantile XGBoost models via RandomizedSearchCV. Models operate on dollar-scale y directly.
    """
    def _pinball_scorer(q):
        def scorer(estimator, X, y):
            pred = estimator.predict(X)
            errors = y - pred
            loss = np.where(errors >= 0, q * errors, (q - 1) * errors)
            return -float(loss.mean())
        return scorer

    results = {}
    for q_label, q_val in [("lower", ALPHA / 2), ("upper", 1 - ALPHA / 2)]:
        pipeline = Pipeline([
            ("features", TotalSpendingFeatureTransformer()),
            ("model", XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=q_val,
                tree_method="hist",
                random_state=random_state,
                n_jobs=1,
                verbosity=0,
            )),
        ])
        param_grid = {f"model__{k}": v for k, v in CQR_PARAM_GRID.items()}
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=5,
            scoring=_pinball_scorer(q_val),
            refit=True,
            random_state=random_state,
            n_jobs=1,
        )
        search.fit(X_train, y_train_orig)
        results[q_label] = search.best_estimator_
        print(f" CQR {q_label} best params: "
              f"{ {k.replace('model__', ''): v for k, v in search.best_params_.items()} }")

    return results["lower"], results["upper"]


def conformal_quantile(residuals, alpha):
    residuals = np.sort(np.asarray(residuals, dtype=float))
    n = len(residuals)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(residuals[k - 1])


# Global conformal intervals (single q_hat for all customers)
def global_conformal_intervals(pred_cal_log, y_cal_arr, pred_test_log, alpha):
    cal_residuals = np.abs(y_cal_arr - pred_cal_log)
    q_hat = conformal_quantile(cal_residuals, alpha)
    lower_dollars = np.maximum(np.expm1(pred_test_log - q_hat), 0.0)
    upper_dollars = np.expm1(pred_test_log + q_hat)
    return lower_dollars, upper_dollars, q_hat


# Mondrian conformal intervals (per-stratum q_hat)
# use the global q_hat instead to avoid unstable quantile estimates.
def mondrian_conformal_intervals(
    pred_cal_orig, pred_cal_log, y_cal_arr,
    pred_test_orig, pred_test_log,
    alpha, n_bins=4,
):
    """
    Mondrian split conformal prediction intervals.

    This produces narrower intervals for low-spending customers and wider intervals for high-spending customers, matching interval width to actual uncertainty within each spending segment 
    rather than inflating all intervals to match the worst-case residuals of high spenders.

    If a stratum has fewer than MIN_BIN_SIZE calibration samples, falls back to the global q_hat to avoid unstable quantile estimates.
    """
    cal_residuals = np.abs(y_cal_arr - pred_cal_log)
    global_q = conformal_quantile(cal_residuals, alpha)

    bin_edges = np.quantile(pred_cal_orig, np.linspace(0, 1, n_bins + 1))
    bin_edges[0] -= 1e-6
    bin_edges[-1] += 1e-6

    lower_log = np.full(len(pred_test_log), np.nan)
    upper_log = np.full(len(pred_test_log), np.nan)
    summary_rows = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]

        cal_mask = (pred_cal_orig >= lo) & (pred_cal_orig < hi)
        test_mask = (pred_test_orig >= lo) & (pred_test_orig < hi)

        stratum_residuals = cal_residuals[cal_mask]
        n_cal = int(cal_mask.sum())

        #fallback to global q_hat if bin too small
        if n_cal >= MIN_BIN_SIZE:
            q_hat_stratum = conformal_quantile(stratum_residuals, alpha)
            used_fallback = False
        else:
            q_hat_stratum = global_q
            used_fallback = True

        lower_log[test_mask] = pred_test_log[test_mask] - q_hat_stratum
        upper_log[test_mask] = pred_test_log[test_mask] + q_hat_stratum

        summary_rows.append({
            "stratum": f"Q{i+1}",
            "pred_range": f"[{lo:.0f}, {hi:.0f}]",
            "n_cal": n_cal,
            "q_hat_log": round(q_hat_stratum, 4),
            "fallback_to_global": used_fallback,
        })

    unassigned = np.isnan(lower_log)
    if unassigned.any():
        lower_log[unassigned] = pred_test_log[unassigned] - global_q
        upper_log[unassigned] = pred_test_log[unassigned] + global_q

    lower_dollars = np.maximum(np.expm1(lower_log), 0.0)
    upper_dollars = np.expm1(upper_log)

    return lower_dollars, upper_dollars, pd.DataFrame(summary_rows)


def cqr_conformal_intervals(
    lower_cal, upper_cal, y_cal_orig,
    lower_test, upper_test,
    alpha,
):
    """
    Conformalized Quantile Regression (CQR) prediction intervals.

    Nonconformity score: score_i = max(lower_cal_i - y_i, y_i - upper_cal_i)

    Negative score means y_i is already inside [lower, upper]. Conformal correction q_hat expands both bounds to achieve coverage.
    Coverage guarantee holds under exchangeability of calibration and test data.
    """
    cal_scores = np.maximum(lower_cal - y_cal_orig, y_cal_orig - upper_cal)
    q_hat = conformal_quantile(cal_scores, alpha)

    lower_dollars = np.maximum(lower_test - q_hat, 0.0)
    upper_dollars = upper_test + q_hat

    return lower_dollars, upper_dollars, q_hat

# Evaluation helpers
def compute_interval_metrics(y_true_orig, lower_orig, upper_orig, pred_orig, alpha):
    """
    Compute a full suite of prediction interval quality metrics.
    Winkler score
    Winkler skill score
        Reduction in Winkler score relative to a naive baseline whose half-width equals the empirical standard deviation of y_true. Higher is better.
    
    Max subgroup coverage violation
        Maximum absolute deviation of per-quartile coverage from the nominal level.
        Closer to zero means the interval is well-calibrated within every spending segment.

    CWC (Coverage-Width Criterion)
        Mean width multiplied by an exponential penalty when coverage falls below the nominal level (gamma=1,eta=50). Lower is better.

    relative_width_pct
        Average interval width as a percentage of predicted spending. 
        More interpretable than dollar width across spending segments.

    median_width_dollars reported alongside avg_width_dollars because interval widths are right-skewed. Median is more robust to extreme high-spending outliers.
    """
    inside = (y_true_orig >= lower_orig) & (y_true_orig <= upper_orig)
    width = upper_orig - lower_orig
    coverage = float(inside.mean())
    mean_width = float(width.mean())

    penalty_low = np.where(y_true_orig < lower_orig,
                            (2 / alpha) * (lower_orig - y_true_orig), 0)
    penalty_high = np.where(y_true_orig > upper_orig,
                            (2 / alpha) * (y_true_orig - upper_orig), 0)
    winkler = float((width + penalty_low + penalty_high).mean())

    naive_hw = float(np.std(y_true_orig))
    naive_mean = float(np.mean(y_true_orig))
    naive_lower = np.full_like(y_true_orig, naive_mean - naive_hw)
    naive_upper = np.full_like(y_true_orig, naive_mean + naive_hw)
    naive_pen_low = np.where(y_true_orig < naive_lower,
                              (2 / alpha) * (naive_lower - y_true_orig), 0)
    naive_pen_high = np.where(y_true_orig > naive_upper,
                              (2 / alpha) * (y_true_orig - naive_upper), 0)
    naive_winkler = float((2 * naive_hw + naive_pen_low + naive_pen_high).mean())
    skill_score = round(1 - winkler / naive_winkler, 4) if naive_winkler > 0 else np.nan

    try:
        bins = pd.Categorical(
            pd.qcut(pred_orig, q=4, labels=["Q1", "Q2", "Q3", "Q4"],
                    duplicates="drop")
        )
        violations = [
            abs(float(inside[bins == q].mean()) - (1 - alpha))
            for q in bins.categories
        ]
        max_violation = round(float(max(violations)) * 100, 2)
    except Exception:
        max_violation = np.nan

    gamma, eta = 1.0, 50.0
    cwc_penalty = (1 + gamma * np.exp(-eta * (coverage - (1 - alpha)))
                   if coverage < (1 - alpha) else 1.0)
    cwc = round(mean_width * cwc_penalty, 2)

    rel_width = float((width / np.maximum(pred_orig, PRED_FLOOR)).mean() * 100)

    return {
        "n_test": int(len(y_true_orig)),
        "n_inside_PI": int(inside.sum()),
        "coverage_pct": round(coverage * 100, 2),
        "target_coverage_pct": round((1 - alpha) * 100, 1),
        "avg_width_dollars": round(mean_width, 2),
        "median_width_dollars": round(float(np.median(width)), 2),
        "relative_width_pct": round(rel_width, 1),
        "point_pred_rmse": round(float(np.sqrt(mean_squared_error(
                                          y_true_orig, pred_orig))), 2),
        "winkler_score": round(winkler, 2),
        "winkler_skill_score": skill_score,
        "max_subgroup_violation_pct": max_violation,
        "cwc": cwc,
    }


def coverage_by_quartile(group_axis, y_true_orig, lower_orig, upper_orig,
                         label_prefix, n_bins=4):
    """
    Split customers into quartiles based on group_axis, then report whether actual TotalSpending is covered by the prediction interval. Includes relative_width_pct for cross-segment comparability.
    """
    quartile_labels = [f"Q{i+1}" for i in range(n_bins)]
    bins = pd.Categorical(
        pd.qcut(group_axis, q=n_bins, labels=quartile_labels, duplicates="drop")
    )

    rows = []
    for label in bins.categories:
        mask = (bins == label)
        inside_mask = (
            (y_true_orig[mask] >= lower_orig[mask]) &
            (y_true_orig[mask] <= upper_orig[mask])
        )
        w = upper_orig[mask] - lower_orig[mask]
        rows.append({
            f"{label_prefix}_quartile": label,
            "n_customers": int(mask.sum()),
            "range": f"[{group_axis[mask].min():.0f}, "
                     f"{group_axis[mask].max():.0f}]",
            "coverage_pct": round(float(inside_mask.mean() * 100), 2),
            "avg_width_dollars": round(float(w.mean()), 2),
            "median_width_dollars": round(float(np.median(w)), 2),
            "relative_width_pct": round(float(
                (w / np.maximum(group_axis[mask], PRED_FLOOR)).mean() * 100), 1),
        })
    return pd.DataFrame(rows)


# Plotting helpers
def plot_global_vs_mondrian_coverage(global_df, mondrian_df, output_dir):
    """
    Bar chart comparing per-quartile coverage between global and Mondrian
    conformal prediction using predicted-spending quartiles.
    """
    labels = global_df["predicted_spending_quartile"].tolist()
    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_g = ax.bar(x - w / 2, global_df["coverage_pct"],
                     w, label="Global conformal", color="#456990", zorder=3)
    bars_m = ax.bar(x + w / 2, mondrian_df["coverage_pct"],
                     w, label="Mondrian conformal", color="#EF767A", zorder=3)

    ax.axhline(95, color="#2C2C2A", linestyle="--", linewidth=1.2,
               label="95% target", zorder=1)
    ax.set_xlabel("Predicted-spending quartile")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("XGBoost Base: Global vs Mondrian Coverage by Predicted-Spending Quartile")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 125)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.25, zorder=0)

    for bar in list(bars_g) + list(bars_m):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#2C2C2A",
            zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)
        )
    fig.tight_layout()
    path = os.path.join(output_dir, "coverage_global_vs_mondrian.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calsize_sensitivity(cal_results, output_dir):
    """
    Dual-axis line chart: calibration size vs empirical coverage and avg width.
    """
    sizes = [r["cal_size_pct"] for r in cal_results]
    coverage = [r["coverage_pct"] for r in cal_results]
    widths = [r["avg_width_dollars"] for r in cal_results]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    ax1.plot(sizes, coverage, "o-", color="#5B9BD5", label="Coverage (%)")
    ax1.axhline(95, color="#5B9BD5", linestyle="--", linewidth=1, alpha=0.6)
    ax2.plot(sizes, widths, "s--", color="#ED7D31", label="Avg width ($)")

    ax1.set_xlabel("Calibration set size (% of total data)")
    ax1.set_ylabel("Empirical coverage (%)", color="#5B9BD5")
    ax2.set_ylabel("Average interval width ($)", color="#ED7D31")
    ax1.set_title("XGBoost Base: Calibration Size Sensitivity")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "calsize_sensitivity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_alpha_tradeoff(alpha_results, output_dir):
    """
    Scatter plot of average interval width vs empirical coverage across alpha values.
    """
    coverages = [r["coverage_pct"] for r in alpha_results]
    widths = [r["avg_width_dollars"] for r in alpha_results]
    alphas = [r["alpha"] for r in alpha_results]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(widths, coverages, zorder=3, s=80, color="#5B9BD5")

    for w, c, a in zip(widths, coverages, alphas):
        ax.annotate(f"α={a}", (w, c),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)

    ax.axhline(95, color="black", linestyle="--", linewidth=1.2, label="95% target")
    ax.set_xlabel("Average interval width ($)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("XGBoost Base: Coverage–Width Tradeoff Across Alpha Values")
    ax.legend()
    ax.grid(alpha=0.3, zorder=0)

    fig.tight_layout()
    path = os.path.join(output_dir, "alpha_tradeoff.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage_distribution(repeat_coverages, output_dir, method_label="Mondrian"):
    """
    Histogram of empirical coverage across 30 random train/cal/test splits.
    """
    mean_cov = float(np.mean(repeat_coverages))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(repeat_coverages, bins=12, color="#48C0AA", edgecolor="white",
            zorder=3, alpha=0.85)
    ax.axvline(95, color="#2C2C2A", linestyle="--", linewidth=1.5,
               label="95% target")
    ax.axvline(mean_cov, color="#CA3D59", linestyle="-", linewidth=1.8,
               label=f"Mean = {mean_cov:.1f}%")
    ax.set_xlabel("Empirical coverage (%)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"XGBoost Base: Coverage Distribution Across 30 Random Splits ({method_label})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3, zorder=0)

    fig.tight_layout()
    path = os.path.join(output_dir, "coverage_distribution_repeats.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# N_BINS sensitivity analysis
def plot_bins_sensitivity(bins_results, output_dir):
    """
    Table-style summary and bar chart comparing Mondrian performance
    across N_BINS = 4, 6, 8. Helps select the best bin count by
    balancing coverage, width, and subgroup calibration.
    """
    df = pd.DataFrame(bins_results)
    print("\nMondrian N_BINS sensitivity:")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(output_dir, "bins_sensitivity.csv"), index=False)

    x = np.arange(len(df))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, df["coverage_pct"], w, label="Coverage (%)", color="#456990", zorder=3)
    ax.bar(x, df["relative_width_pct"], w, label="Relative width (%)", color="#EF767A", zorder=3)
    ax.bar(x + w, df["max_subgroup_violation_pct"], w,
           label="Max subgroup violation (%)", color="#48C0AA", zorder=3)

    ax.axhline(95, color="#2C2C2A", linestyle="--", linewidth=1.2,
               label="95% target", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N_BINS={b}" for b in df["n_bins"]])
    ax.set_ylabel("Value (%)")
    ax.set_title("XGBoost Base: Mondrian Sensitivity to Number of Bins")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25, zorder=0)

    fig.tight_layout()
    path = os.path.join(output_dir, "bins_sensitivity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Three-method comparison: Global vs Mondrian vs CQR
# Coverage and relative width by actual-spending quartile.
# This is the main comparison plot for the report.
def plot_three_method_comparison(actual_q_global, actual_q_mondrian, actual_q_cqr,
                                  output_dir):
    """
    2x2 panel comparison of Global, Mondrian log-scale, and CQR across
    actual-spending quartiles. Panels:
        Top-left:  coverage (%)
        Top-right: relative interval width (%)
        Bottom-left:  avg width dollars
        Bottom-right: summary metrics table (coverage + rel width side-by-side)
    """
    labels = actual_q_global["actual_spending_quartile"].tolist()
    x = np.arange(len(labels))
    w = 0.25
    colors = {"Global": "#456990", "Mondrian": "#EF767A", "CQR": "#48C0AA"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    for df, label, offset in [
        (actual_q_global, "Global", -w),
        (actual_q_mondrian, "Mondrian", 0),
        (actual_q_cqr, "CQR", w),
    ]:
        bars = ax.bar(x + offset, df["coverage_pct"], w,
                      label=label, color=colors[label], zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8,
                    f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5,
                    color="#2C2C2A", zorder=10,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))
    ax.axhline(95, color="#2C2C2A", linestyle="--", linewidth=1.2,
               label="95% target", zorder=1)
    ax.set_xlabel("Actual-spending quartile")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("Coverage")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 125)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g%%"))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25, zorder=0)
 
    ax2 = axes[1]
    for df, label, offset in [
        (actual_q_global, "Global", -w),
        (actual_q_mondrian, "Mondrian", 0),
        (actual_q_cqr, "CQR", w),
    ]:
        bars = ax2.bar(x + offset, df["relative_width_pct"], w,
                       label=label, color=colors[label], zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1,
                     f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5,
                     color="#2C2C2A", zorder=10,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))
    ax2.set_xlabel("Actual-spending quartile")
    ax2.set_ylabel("Relative interval width (%)")
    ax2.set_title("Relative Width")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25, zorder=0)

    ax3 = axes[2]
    for df, label, offset in [
        (actual_q_global, "Global", -w),
        (actual_q_mondrian, "Mondrian", 0),
        (actual_q_cqr, "CQR", w),
    ]:
        bars = ax3.bar(x + offset, df["avg_width_dollars"], w,
                       label=label, color=colors[label], zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 5,
                     f"${h:.0f}", ha="center", va="bottom", fontsize=7.5,
                     color="#2C2C2A", zorder=10,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.0))
    ax3.set_xlabel("Actual-spending quartile")
    ax3.set_ylabel("Average interval width ($)")
    ax3.set_title("Avg Width ($)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels)
    ax3.legend(fontsize=8)
    ax3.grid(axis="y", alpha=0.25, zorder=0)

    fig.suptitle("XGBoost Base: Global vs Mondrian vs CQR by Actual-Spending Quartile",
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(output_dir, "three_method_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Overall metrics summary table for the three methods
def save_three_method_summary_table(metrics_g, metrics_m, metrics_cqr, output_dir):
    """
    Summary table comparing Global, Mondrian, and CQR on key metrics.
    """
    rows = []
    for label, m in [("Global", metrics_g),
                     ("Mondrian log-scale", metrics_m),
                     ("CQR", metrics_cqr)]:
        rows.append({
            "Method": label,
            "Coverage (%)": m["coverage_pct"],
            "Target (%)": m["target_coverage_pct"],
            "Avg width ($)": m["avg_width_dollars"],
            "Median width ($)": m["median_width_dollars"],
            "Relative width (%)": m["relative_width_pct"],
            "Winkler score": m["winkler_score"],
            "Winkler skill": m["winkler_skill_score"],
            "Max subgroup violation (%)": m["max_subgroup_violation_pct"],
            "CWC": m["cwc"],
        })
    df = pd.DataFrame(rows)
    print("\nThree-method summary:")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(output_dir, "three_method_summary.csv"), index=False)
    return df

def _single_run(df, alpha, cal_fraction, random_state,
                tune_params_once=None, cqr_models=None, n_bins=N_BINS):
    """
    One complete train / calibration / test cycle with XGBoost base predictor.
    Parameters
    df: full cleaned DataFrame
    alpha: miscoverage rate
    cal_fraction: calibration set as fraction of full data
    random_state: seed for train_test_split calls
    tune_params_once: if pre-tuned XGB params dict is provided, skip search
    cqr_models: tuple (lower_pipeline, upper_pipeline) if pre-trained; else None
    n_bins: number of Mondrian strata (default N_BINS)

    Returns a dict with arrays and metrics for Global, Mondrian, and CQR methods.
    """
    X_raw = df.drop(columns=[TARGET_COL])
    y_log = np.log1p(df[TARGET_COL])

    cal_of_trainval = cal_fraction / (1 - TEST_SIZE)

    X_trainval, X_test, y_trainval_log, y_test_log = train_test_split(
        X_raw, y_log, test_size=TEST_SIZE, random_state=random_state
    )
    X_train, X_cal, y_train_log, y_cal_log = train_test_split(
        X_trainval, y_trainval_log,
        test_size=cal_of_trainval, random_state=random_state
    )

    y_train_arr = y_train_log.values
    y_cal_arr = y_cal_log.values
    y_test_arr = y_test_log.values
    y_train_orig = np.expm1(y_train_arr)
    y_cal_orig = np.expm1(y_cal_arr)
    y_test_orig = np.expm1(y_test_arr)

    if tune_params_once is None:
        pipeline, best_params = tune_xgb(X_train, y_train_arr, random_state)
    else:
        pipeline = build_xgb_pipeline(tune_params_once, random_state)
        pipeline.fit(X_train, y_train_arr)
        best_params = tune_params_once

    pred_cal_log = pipeline.predict(X_cal)
    pred_test_log = pipeline.predict(X_test)
    pred_cal_orig = np.maximum(np.expm1(pred_cal_log), 0.0)
    pred_test_orig = np.maximum(np.expm1(pred_test_log), 0.0)

    # CQR quantile models — train once and reuse across runs
    if cqr_models is None:
        lower_pipe, upper_pipe = tune_cqr_quantile_models(
            X_train, y_train_orig, random_state
        )
    else:
        lower_pipe, upper_pipe = cqr_models
        lower_pipe.fit(X_train, y_train_orig)
        upper_pipe.fit(X_train, y_train_orig)

    lower_cal_cqr = np.maximum(lower_pipe.predict(X_cal), 0.0)
    upper_cal_cqr = np.maximum(upper_pipe.predict(X_cal), lower_cal_cqr)
    lower_test_cqr = np.maximum(lower_pipe.predict(X_test), 0.0)
    upper_test_cqr = np.maximum(upper_pipe.predict(X_test), lower_test_cqr)

    lower_g, upper_g, global_q = global_conformal_intervals(
        pred_cal_log, y_cal_arr, pred_test_log, alpha
    )
    lower_m, upper_m, mondrian_summary = mondrian_conformal_intervals(
        pred_cal_orig, pred_cal_log, y_cal_arr,
        pred_test_orig, pred_test_log,
        alpha=alpha, n_bins=n_bins,
    )
    lower_cqr, upper_cqr, cqr_q = cqr_conformal_intervals(
        lower_cal_cqr, upper_cal_cqr, y_cal_orig,
        lower_test_cqr, upper_test_cqr,
        alpha=alpha,
    )

    metrics_g = compute_interval_metrics(
        y_test_orig, lower_g, upper_g, pred_test_orig, alpha
    )
    metrics_m = compute_interval_metrics(
        y_test_orig, lower_m, upper_m, pred_test_orig, alpha
    )
    metrics_cqr = compute_interval_metrics(
        y_test_orig, lower_cqr, upper_cqr, pred_test_orig, alpha
    )

    return {
        "X_test": X_test,
        "X_train": X_train,
        "y_train_orig": y_train_orig,
        "y_test_orig": y_test_orig,
        "pred_test_orig": pred_test_orig,
        "lower_g": lower_g,
        "upper_g": upper_g,
        "lower_m": lower_m,
        "upper_m": upper_m,
        "lower_cqr": lower_cqr,
        "upper_cqr": upper_cqr,
        "metrics_g": metrics_g,
        "metrics_m": metrics_m,
        "metrics_cqr": metrics_cqr,
        "mondrian_summary": mondrian_summary,
        "cqr_q_hat": cqr_q,
        "best_params": best_params,
        "cqr_models": (lower_pipe, upper_pipe),
        "n_train": len(X_train),
        "n_cal": len(X_cal),
        "n_test": len(X_test),
    }


# Main experiment
def run_conformal_experiment(
    data_path = DATA_PATH,
    output_dir = OUTPUT_DIR,
    random_state = RANDOM_STATE,
    alpha = ALPHA,
):
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(data_path)

    run = _single_run(df, alpha=alpha, cal_fraction=CAL_SIZES[0],
                      random_state=random_state)

    for k, v in run["metrics_g"].items():
        print(f"{k:<30} {v}")

    print(f"\nMondrian log-scale conformal:")
    for k, v in run["metrics_m"].items():
        print(f"{k:<30} {v}")

    print(f"\nCQR conformal:")
    for k, v in run["metrics_cqr"].items():
        print(f"{k:<30} {v}")

    y_test = run["y_test_orig"]
    pred = run["pred_test_orig"]
    lower_g = run["lower_g"]
    upper_g = run["upper_g"]
    lower_m = run["lower_m"]
    upper_m = run["upper_m"]
    lower_cqr = run["lower_cqr"]
    upper_cqr = run["upper_cqr"]

    global_pred_q = coverage_by_quartile(
        group_axis=pred, y_true_orig=y_test,
        lower_orig=lower_g, upper_orig=upper_g,
        label_prefix="predicted_spending",
    )
    mondrian_pred_q = coverage_by_quartile(
        group_axis=pred, y_true_orig=y_test,
        lower_orig=lower_m, upper_orig=upper_m,
        label_prefix="predicted_spending",
    )
    actual_q_global = coverage_by_quartile(
        group_axis=y_test, y_true_orig=y_test,
        lower_orig=lower_g, upper_orig=upper_g,
        label_prefix="actual_spending",
    )
    actual_q_mondrian = coverage_by_quartile(
        group_axis=y_test, y_true_orig=y_test,
        lower_orig=lower_m, upper_orig=upper_m,
        label_prefix="actual_spending",
    )
    actual_q_cqr = coverage_by_quartile(
        group_axis=y_test, y_true_orig=y_test,
        lower_orig=lower_cqr, upper_orig=upper_cqr,
        label_prefix="actual_spending",
    )

    
    # Three-method comparison plot and summary table
    plot_three_method_comparison(actual_q_global, actual_q_mondrian, actual_q_cqr,
                                  output_dir)
    save_three_method_summary_table(
        run["metrics_g"], run["metrics_m"], run["metrics_cqr"], output_dir
    )

    # Calibration size sensitivity
    tuned_params = run["best_params"]
    tuned_cqr = run["cqr_models"]
    cal_results = []

    for cal_frac in CAL_SIZES:
        r = _single_run(df, alpha=alpha, cal_fraction=cal_frac,
                        random_state=random_state,
                        tune_params_once=tuned_params,
                        cqr_models=tuned_cqr)
        cal_results.append({
            "cal_size_pct": round(cal_frac * 100),
            "n_cal": r["n_cal"],
            "coverage_pct": r["metrics_m"]["coverage_pct"],
            "avg_width_dollars": r["metrics_m"]["avg_width_dollars"],
            "winkler_score": r["metrics_m"]["winkler_score"],
        })
        print(f"cal={cal_frac*100:.0f}%  "
              f"coverage={r['metrics_m']['coverage_pct']}%  "
              f"avg_width=${r['metrics_m']['avg_width_dollars']:,.0f}")

    cal_df = pd.DataFrame(cal_results)
    plot_calsize_sensitivity(cal_results, output_dir)

    alpha_results = []

    for a in ALPHA_GRID:
        r = _single_run(df, alpha=a, cal_fraction=CAL_SIZES[0],
                        random_state=random_state,
                        tune_params_once=tuned_params,
                        cqr_models=tuned_cqr)
        alpha_results.append({
            "alpha": a,
            "nominal_coverage": round((1 - a) * 100, 1),
            "coverage_pct": r["metrics_m"]["coverage_pct"],
            "avg_width_dollars": r["metrics_m"]["avg_width_dollars"],
            "winkler_score": r["metrics_m"]["winkler_score"],
        })
        print(f"alpha={a}  "
              f"coverage={r['metrics_m']['coverage_pct']}%  "
              f"avg_width=${r['metrics_m']['avg_width_dollars']:,.0f}")

    alpha_df = pd.DataFrame(alpha_results)
    plot_alpha_tradeoff(alpha_results, output_dir)

    # N_BINS sensitivity analysis
    bins_results = []
    for nb in N_BINS_LIST:
        r = _single_run(df, alpha=alpha, cal_fraction=CAL_SIZES[0],
                        random_state=random_state,
                        tune_params_once=tuned_params,
                        cqr_models=tuned_cqr,
                        n_bins=nb)
        bins_results.append({
            "n_bins": nb,
            "coverage_pct": r["metrics_m"]["coverage_pct"],
            "avg_width_dollars": r["metrics_m"]["avg_width_dollars"],
            "median_width_dollars": r["metrics_m"]["median_width_dollars"],
            "relative_width_pct": r["metrics_m"]["relative_width_pct"],
            "winkler_score": r["metrics_m"]["winkler_score"],
            "max_subgroup_violation_pct": r["metrics_m"]["max_subgroup_violation_pct"],
        })
        

    plot_bins_sensitivity(bins_results, output_dir)

    # Repeated random splits
    repeat_rows = []
    repeat_coverages_cqr = []

    for seed in REPEAT_SEEDS:
        r = _single_run(df, alpha=alpha, cal_fraction=CAL_SIZES[0],
                        random_state=seed,
                        tune_params_once=tuned_params,
                        cqr_models=tuned_cqr)
        repeat_rows.append({
            "seed": seed,
            "coverage_pct": r["metrics_m"]["coverage_pct"],
            "avg_width_dollars": r["metrics_m"]["avg_width_dollars"],
            "median_width": r["metrics_m"]["median_width_dollars"],
            "relative_width_pct": r["metrics_m"]["relative_width_pct"],
            "point_pred_rmse": r["metrics_m"]["point_pred_rmse"],
            "winkler_score": r["metrics_m"]["winkler_score"],
        })
        repeat_coverages_cqr.append(r["metrics_cqr"]["coverage_pct"])

    repeat_df = pd.DataFrame(repeat_rows)
    coverages = repeat_df["coverage_pct"].values
    
    plot_coverage_distribution(repeat_coverages_cqr, output_dir, method_label="CQR")


    # Save outputs
    interval_df = pd.DataFrame({
        "Original_Index": run["X_test"].index,
        "Actual_TotalSpending": y_test.round(2),
        "Predicted": pred.round(2),
        "Global_PI_Lower": lower_g.round(2),
        "Global_PI_Upper": upper_g.round(2),
        "Global_Interval_Width": (upper_g - lower_g).round(2),
        "Global_Relative_Width_Pct": ((upper_g - lower_g) / np.maximum(pred, PRED_FLOOR) * 100).round(1),
        "Global_Inside_PI": (y_test >= lower_g) & (y_test <= upper_g),
        "Mondrian_PI_Lower": lower_m.round(2),
        "Mondrian_PI_Upper": upper_m.round(2),
        "Mondrian_Interval_Width": (upper_m - lower_m).round(2),
        "Mondrian_Relative_Width_Pct": ((upper_m - lower_m) / np.maximum(pred, PRED_FLOOR) * 100).round(1),
        "Mondrian_Inside_PI": (y_test >= lower_m) & (y_test <= upper_m),
        "CQR_PI_Lower": lower_cqr.round(2),
        "CQR_PI_Upper": upper_cqr.round(2),
        "CQR_Interval_Width": (upper_cqr - lower_cqr).round(2),
        "CQR_Relative_Width_Pct": ((upper_cqr - lower_cqr) / np.maximum(pred, PRED_FLOOR) * 100).round(1),
        "CQR_Inside_PI": (y_test >= lower_cqr) & (y_test <= upper_cqr),
    })

    metrics_df = pd.DataFrame([
        {"method": "Global", **run["metrics_g"]},
        {"method": "Mondrian_log", **run["metrics_m"]},
        {"method": "CQR", **run["metrics_cqr"]},
    ])

    interval_df.to_csv(
        os.path.join(output_dir, "test_prediction_intervals.csv"), index=False)
    metrics_df.to_csv(
        os.path.join(output_dir, "interval_metrics.csv"), index=False)
    run["mondrian_summary"].to_csv(
        os.path.join(output_dir, "mondrian_strata_summary.csv"), index=False)
    actual_q_global.to_csv(
        os.path.join(output_dir, "coverage_actual_q_global.csv"), index=False)
    actual_q_mondrian.to_csv(
        os.path.join(output_dir, "coverage_actual_q_mondrian.csv"), index=False)
    actual_q_cqr.to_csv(
        os.path.join(output_dir, "coverage_actual_q_cqr.csv"), index=False)
    global_pred_q.to_csv(
        os.path.join(output_dir, "coverage_predicted_q_global.csv"), index=False)
    mondrian_pred_q.to_csv(
        os.path.join(output_dir, "coverage_predicted_q_mondrian.csv"), index=False)
    cal_df.to_csv(
        os.path.join(output_dir, "calsize_sensitivity.csv"), index=False)
    alpha_df.to_csv(
        os.path.join(output_dir, "alpha_sensitivity.csv"), index=False)
    repeat_df.to_csv(
        os.path.join(output_dir, "repeated_splits.csv"), index=False)

    return interval_df, metrics_df, repeat_df


if __name__ == "__main__":
    interval_df, metrics_df, repeat_df = run_conformal_experiment()
