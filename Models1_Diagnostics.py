
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = "/Users/michellewan/Desktop/16B_project"
DATA_PATH = os.path.join(PROJECT_DIR, "marketing_campaign_cleaned.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "all_model_results")
FIG_DIR = os.path.join(OUTPUT_DIR, "focused_figures_repeated")
os.makedirs(FIG_DIR, exist_ok=True)

REPEATED_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "model_comparison_repeated_summary.csv")
ALL_REPEATS_PATH = os.path.join(OUTPUT_DIR, "model_comparison_all_repeats.csv")
SEEDS_PATH = os.path.join(OUTPUT_DIR, "repeated_run_seeds.csv")

SINGLE_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "model_comparison_summary.csv")
SINGLE_PRED_PATH = os.path.join(OUTPUT_DIR, "test_set_predictions.csv")
SINGLE_NN_HISTORY_PATHS = [
    os.path.join(OUTPUT_DIR, "nn_training_history.csv"),
    os.path.join(OUTPUT_DIR, "neural_network_training_history.csv"),
]
SINGLE_NN_CONFIG_PATHS = [
    os.path.join(OUTPUT_DIR, "nn_config_results.csv"),
    os.path.join(OUTPUT_DIR, "neural_network_config_results.csv"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.0,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "grid.color": "#E0E0E0",
    "grid.linewidth": 0.7,
    "grid.alpha": 0.65,
})

COLORS = {
    "xgb": "#245F82",
    "nn": "#5B6ABF",
    "baseline": "#B8C0CC",
    "linear": "#8E7BB5",
    "ridge": "#7A8799",
    "lasso": "#C9A96E",
    "teal": "#3A9E8F",
    "crimson": "#B03050",
    "charcoal": "#3A3A3A",
    "light_blue": "#BFD8EA",
    "light_teal": "#B9E1DA",
}

BASIC_FEATURES = [
    "Income",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebPurchases",
    "NumWebVisitsMonth",
    "Children",
    "Education",
]

MODEL_FEATURES = [
    "Income_c",
    "NumCatalogPurchases_c",
    "NumStorePurchases_c",
    "NumWebPurchases_c",
    "NumWebVisitsMonth_c",
    "Children_c",
    "Education_enc",
    "NumCatalogPurchases_sq",
    "NumWebPurchases_sq",
    "NumWebVisitsMonth_sq",
    "Income_x_Children",
    "Income_x_NumCatalogPurchases",
    "Income_x_NumStorePurchases",
]

EDUCATION_ORDER = {"Basic": 0, "Graduation": 1, "Master": 2, "PhD": 3}

def savefig(name):
    path = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.show()
    print("Saved:", path)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def first_existing(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def clean_model_name(name):
    return name.replace("Neural Network", "NN")


def build_engineered_features(df):
    """Build the same 13 engineered candidate features used by ML models."""
    out = pd.DataFrame(index=df.index)
    center_cols = [
        "Income",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "NumWebPurchases",
        "NumWebVisitsMonth",
        "Children",
    ]

    for col in center_cols:
        out[f"{col}_c"] = df[col] - df[col].mean()

    out["Education_enc"] = df["Education"].map(EDUCATION_ORDER)
    if out["Education_enc"].isna().any():
        unknown = df.loc[out["Education_enc"].isna(), "Education"].unique()
        raise ValueError(f"Unknown Education values: {unknown.tolist()}")

    out["NumCatalogPurchases_sq"] = out["NumCatalogPurchases_c"] ** 2
    out["NumWebPurchases_sq"] = out["NumWebPurchases_c"] ** 2
    out["NumWebVisitsMonth_sq"] = out["NumWebVisitsMonth_c"] ** 2
    out["Income_x_Children"] = out["Income_c"] * out["Children_c"]
    out["Income_x_NumCatalogPurchases"] = out["Income_c"] * out["NumCatalogPurchases_c"]
    out["Income_x_NumStorePurchases"] = out["Income_c"] * out["NumStorePurchases_c"]

    return out[MODEL_FEATURES]


def metric_row(model, y_true, y_pred, repeat=None, seed=None):
    return {
        "Model": model,
        "Repeat": repeat,
        "Seed": seed,
        "RMSE": rmse(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "Relative_Error_Pct": mean_absolute_error(y_true, y_pred) / np.mean(np.abs(y_true)) * 100,
    }


def repeated_run_dirs():
    pattern = os.path.join(OUTPUT_DIR, "repeated_runs", "repeat_*")
    return sorted([p for p in glob.glob(pattern) if os.path.isdir(p)])


def representative_run_paths():
    """
    Pick one repeat for row-level diagnostics.

    Preference:
      1. Repeat whose XGBoost RMSE is closest to XGBoost mean RMSE.
      2. First repeated run folder.
      3. Single-run all_model_results files.
    """
    if os.path.exists(ALL_REPEATS_PATH):
        all_repeats = pd.read_csv(ALL_REPEATS_PATH)
        xgb = all_repeats[all_repeats["Model"] == "XGBoost"].copy()
        if not xgb.empty:
            xgb_mean = xgb["Test_RMSE"].mean()
            rep = xgb.iloc[(xgb["Test_RMSE"] - xgb_mean).abs().argmin()]
            repeat = int(rep["Repeat"])
            seed = int(rep["Seed"])
            folder = os.path.join(OUTPUT_DIR, "repeated_runs", f"repeat_{repeat:02d}_seed_{seed}")
            pred_path = os.path.join(folder, "test_set_predictions.csv")
            if os.path.exists(pred_path):
                return folder, pred_path

    dirs = repeated_run_dirs()
    if dirs:
        folder = dirs[0]
        pred_path = os.path.join(folder, "test_set_predictions.csv")
        if os.path.exists(pred_path):
            return folder, pred_path

    return OUTPUT_DIR, SINGLE_PRED_PATH


def compute_repeated_baselines():
    """
    Compute fair naive baselines for each repeat using train-set mean/median.

    This avoids using the test-set mean as a baseline. The split is recreated from repeated_run_seeds.csv using the same test_size/random_state.
    """
    if not (os.path.exists(SEEDS_PATH) and os.path.exists(DATA_PATH)):
        return None

    seeds = pd.read_csv(SEEDS_PATH)
    df = pd.read_csv(DATA_PATH)
    y = df["TotalSpending"]

    rows = []
    for _, srow in seeds.iterrows():
        repeat = int(srow["Repeat"])
        seed = int(srow["Seed"])

        _, _, y_train, y_test = train_test_split(
            df.drop(columns=["TotalSpending"]),
            y,
            test_size=0.10,
            random_state=seed,
        )

        y_true = y_test.to_numpy(dtype=float)
        mean_pred = np.full_like(y_true, y_train.mean(), dtype=float)
        median_pred = np.full_like(y_true, y_train.median(), dtype=float)

        rows.append(metric_row("Mean baseline", y_true, mean_pred, repeat=repeat, seed=seed))
        rows.append(metric_row("Median baseline", y_true, median_pred, repeat=repeat, seed=seed))

    return pd.DataFrame(rows)


def load_model_comparison_for_plot():
    """
    Return a model/baseline comparison table with mean/std metrics.
    """
    baseline_runs = compute_repeated_baselines()

    if os.path.exists(REPEATED_SUMMARY_PATH):
        repeated = pd.read_csv(REPEATED_SUMMARY_PATH).copy()
        model_rows = pd.DataFrame({
            "Model": repeated["Model"],
            "RMSE_mean": repeated["Test_RMSE_mean"],
            "RMSE_std": repeated["Test_RMSE_std"],
            "MAE_mean": repeated["Test_MAE_mean"],
            "MAE_std": repeated["Test_MAE_std"],
            "R2_mean": repeated["Test_R2_mean"],
            "R2_std": repeated["Test_R2_std"],
            "Relative_Error_Pct_mean": repeated["Test_Relative_Error_Pct_mean"],
            "Relative_Error_Pct_std": repeated["Test_Relative_Error_Pct_std"],
            "win_rate": repeated.get("win_rate", np.nan),
            "Source": "20 repeated random splits",
        })

        if baseline_runs is not None:
            baseline_summary = (
                baseline_runs
                .groupby("Model")
                .agg(
                    RMSE_mean=("RMSE", "mean"),
                    RMSE_std=("RMSE", "std"),
                    MAE_mean=("MAE", "mean"),
                    MAE_std=("MAE", "std"),
                    R2_mean=("R2", "mean"),
                    R2_std=("R2", "std"),
                    Relative_Error_Pct_mean=("Relative_Error_Pct", "mean"),
                    Relative_Error_Pct_std=("Relative_Error_Pct", "std"),
                )
                .reset_index()
            )
            baseline_summary["win_rate"] = np.nan
            baseline_summary["Source"] = "20 repeated random splits"
            out = pd.concat([baseline_summary, model_rows], ignore_index=True)
        else:
            out = model_rows

        out["RMSE_Improvement_vs_MeanBaseline_pct"] = np.nan
        if "Mean baseline" in out["Model"].values:
            mean_rmse = out.loc[out["Model"] == "Mean baseline", "RMSE_mean"].iloc[0]
            out["RMSE_Improvement_vs_MeanBaseline_pct"] = (1 - out["RMSE_mean"] / mean_rmse) * 100

        return out.sort_values("RMSE_mean")

    # Fallback: single run.
    summary = pd.read_csv(SINGLE_SUMMARY_PATH)
    preds = pd.read_csv(SINGLE_PRED_PATH)
    actual = preds["Actual_TotalSpending"].to_numpy(dtype=float)

    rows = [
        metric_row("Mean baseline", actual, np.full_like(actual, actual.mean(), dtype=float)),
        metric_row("Median baseline", actual, np.full_like(actual, np.median(actual), dtype=float)),
    ]

    for model_name in summary["Model"]:
        col = f"{model_name}_Predicted"
        if col in preds.columns:
            rows.append(metric_row(model_name, actual, preds[col].to_numpy(dtype=float)))

    single = pd.DataFrame(rows)
    out = pd.DataFrame({
        "Model": single["Model"],
        "RMSE_mean": single["RMSE"],
        "RMSE_std": 0.0,
        "MAE_mean": single["MAE"],
        "MAE_std": 0.0,
        "R2_mean": single["R2"],
        "R2_std": 0.0,
        "Relative_Error_Pct_mean": single["Relative_Error_Pct"],
        "Relative_Error_Pct_std": 0.0,
        "win_rate": np.nan,
        "Source": "single representative run",
    })

    mean_rmse = out.loc[out["Model"] == "Mean baseline", "RMSE_mean"].iloc[0]
    out["RMSE_Improvement_vs_MeanBaseline_pct"] = (1 - out["RMSE_mean"] / mean_rmse) * 100
    return out.sort_values("RMSE_mean")


comparison = load_model_comparison_for_plot()
comparison.to_csv(os.path.join(OUTPUT_DIR, "focused_repeated_baseline_comparison.csv"), index=False)

print("\nModel and baseline comparison")
print(comparison.round(3).to_string(index=False))

rep_folder, rep_pred_path = representative_run_paths()
preds = pd.read_csv(rep_pred_path)
actual = preds["Actual_TotalSpending"].to_numpy(dtype=float)

nn_history_path = first_existing([
    os.path.join(rep_folder, "nn_training_history.csv"),
    *SINGLE_NN_HISTORY_PATHS,
])
nn_config_path = first_existing([
    os.path.join(rep_folder, "nn_config_results.csv"),
    *SINGLE_NN_CONFIG_PATHS,
])
nn_history = pd.read_csv(nn_history_path) if nn_history_path else None
nn_configs = pd.read_csv(nn_config_path) if nn_config_path else None


# Figure 1 - repeated mean RMSE vs baselines
plot_order = ["Mean baseline", "Median baseline", "Linear Regression", "Ridge", "LASSO", "XGBoost", "Neural Network"]
plot_df = comparison[comparison["Model"].isin(plot_order)].copy()
plot_df["Model"] = pd.Categorical(plot_df["Model"], categories=plot_order, ordered=True)
plot_df = plot_df.sort_values("Model")

color_map = {
    "Mean baseline": COLORS["baseline"],
    "Median baseline": "#D2D7DE",
    "Linear Regression": COLORS["linear"],
    "Ridge": COLORS["ridge"],
    "LASSO": COLORS["lasso"],
    "XGBoost": COLORS["xgb"],
    "Neural Network": COLORS["nn"],
}

fig, ax = plt.subplots(figsize=(10.8, 5.6))
bars = ax.bar(
    plot_df["Model"].astype(str).map(clean_model_name),
    plot_df["RMSE_mean"],
    yerr=plot_df["RMSE_std"].fillna(0),
    capsize=4,
    color=[color_map[m] for m in plot_df["Model"].astype(str)],
    edgecolor="none",
    width=0.62,
)

ax.set_title("Prediction Error Across Repeated Random Splits", fontsize=15, pad=12)
ax.set_xlabel("Model")
ax.set_ylabel("Test RMSE on original TotalSpending scale")
ax.grid(True, axis="y")
ax.set_axisbelow(True)
yerr_vals = plot_df["RMSE_std"].fillna(0).to_numpy(dtype=float)
ax.set_ylim(
    0,
    plot_df["RMSE_mean"].max() + yerr_vals.max() + 125,
)

for bar, err, (_, row) in zip(bars, yerr_vals, plot_df.iterrows()):
    label_y = bar.get_height() + err + 18
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        label_y,
        f"{row['RMSE_mean']:.0f}",
        ha="center",
        va="bottom",
        fontsize=10.5,
        color=COLORS["charcoal"],
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        zorder=5,
    )

if "XGBoost" in comparison["Model"].values and "Mean baseline" in comparison["Model"].values:
    xgb_row = comparison[comparison["Model"] == "XGBoost"].iloc[0]
    ax.text(
        0.72,
        0.86,
        f"XGBoost reduces RMSE by\n"
        f"{xgb_row['RMSE_Improvement_vs_MeanBaseline_pct']:.1f}% vs mean baseline",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        color=COLORS["charcoal"],
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C8C8C8", alpha=0.95),
    )

plt.xticks(rotation=20, ha="right")
savefig("fig1_repeated_rmse_vs_baselines.png")


# Figure 2 - target distribution from representative test split
fig, ax = plt.subplots(figsize=(8.4, 5.2))
ax.hist(actual, bins=28, color=COLORS["light_blue"], edgecolor="white", alpha=0.95)
ax.axvline(np.mean(actual), color=COLORS["crimson"], linestyle="--", linewidth=1.4, label=f"Mean = {np.mean(actual):.0f}")
ax.axvline(np.median(actual), color=COLORS["xgb"], linestyle="-", linewidth=1.4, label=f"Median = {np.median(actual):.0f}")
ax.set_title("Representative Test Split: TotalSpending Is Highly Skewed")
ax.set_xlabel("Actual TotalSpending")
ax.set_ylabel("Number of test observations")
ax.legend(frameon=False)
ax.grid(True, axis="y")
ax.set_axisbelow(True)
ax.text(
    0.98,
    0.92,
    f"90th percentile = {np.percentile(actual, 90):.0f}\n"
    f"95th percentile = {np.percentile(actual, 95):.0f}\n"
    f"Max = {actual.max():.0f}",
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=11,
    color=COLORS["charcoal"],
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C8C8C8", alpha=0.95),
)
savefig("fig2_representative_target_distribution.png")


# Figure 2b - target concentration / skewness diagnostics on the full dataset
if os.path.exists(DATA_PATH):
    full_df = pd.read_csv(DATA_PATH)
    full_y = full_df["TotalSpending"].to_numpy(dtype=float)
    full_y_sorted = np.sort(full_y)[::-1]
    n_full = len(full_y_sorted)

    top_10_n = max(1, int(np.ceil(0.10 * n_full)))
    top_20_n = max(1, int(np.ceil(0.20 * n_full)))
    top_10_share = full_y_sorted[:top_10_n].sum() / full_y_sorted.sum() * 100
    top_20_share = full_y_sorted[:top_20_n].sum() / full_y_sorted.sum() * 100
    p10 = np.percentile(full_y, 10)
    p50 = np.percentile(full_y, 50)
    p90 = np.percentile(full_y, 90)
    p95 = np.percentile(full_y, 95)
    target_skew = pd.Series(full_y).skew()
    target_cv = full_y.std(ddof=1) / full_y.mean()

    difficulty_stats = pd.DataFrame([{
        "n_obs": n_full,
        "mean": full_y.mean(),
        "std": full_y.std(ddof=1),
        "coefficient_of_variation": target_cv,
        "skewness": target_skew,
        "p10": p10,
        "median_p50": p50,
        "p90": p90,
        "p95": p95,
        "p90_to_p10_ratio": p90 / max(p10, 1e-8),
        "top_10_pct_share_of_total_spending": top_10_share,
        "top_20_pct_share_of_total_spending": top_20_share,
    }])
    difficulty_stats.to_csv(os.path.join(OUTPUT_DIR, "focused_target_difficulty_stats.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    share_x = np.arange(1, n_full + 1) / n_full * 100
    share_y = np.cumsum(full_y_sorted) / full_y_sorted.sum() * 100
    ax.plot(share_x, share_y, color=COLORS["xgb"], linewidth=2.2)
    ax.axvline(10, color=COLORS["crimson"], linestyle="--", linewidth=1.2)
    ax.axhline(top_10_share, color=COLORS["crimson"], linestyle="--", linewidth=1.2)
    ax.set_title("Distribution of Total Customer Spending")
    ax.set_xlabel("Top customers ranked by TotalSpending (%)")
    ax.set_ylabel("Cumulative share of total spending (%)")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.text(
        0.98,
        0.18,
        f"Top 10% of customers account for\n{top_10_share:.1f}% of total spending\n"
        f"Skewness = {target_skew:.2f}\nP90 / P10 = {p90 / max(p10, 1e-8):.1f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10.5,
        color=COLORS["charcoal"],
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C8C8C8", alpha=0.95),
    )
    savefig("fig2b_totalspending_concentration.png")

    engineered = build_engineered_features(full_df)
    X_scaled = StandardScaler().fit_transform(engineered)
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean")
    nn.fit(X_scaled)
    distances, indices = nn.kneighbors(X_scaled)

    nearest_idx = indices[:, 1]
    nearest_dist = distances[:, 1]
    nearest_abs_diff = np.abs(full_y - full_y[nearest_idx])

    rng = np.random.default_rng(20260513)
    random_idx = rng.permutation(n_full)
    random_abs_diff = np.abs(full_y - full_y[random_idx])

    nn_ambiguity = pd.DataFrame({
        "row_index": full_df.index,
        "nearest_row_index": full_df.index[nearest_idx],
        "nearest_feature_distance": nearest_dist,
        "TotalSpending": full_y,
        "nearest_TotalSpending": full_y[nearest_idx],
        "nearest_abs_spending_difference": nearest_abs_diff,
        "random_pair_abs_spending_difference": random_abs_diff,
    })
    nn_ambiguity.to_csv(os.path.join(OUTPUT_DIR, "focused_nearest_neighbor_ambiguity.csv"), index=False)

    nn_summary = pd.DataFrame([{
        "nearest_pair_median_abs_diff": np.median(nearest_abs_diff),
        "nearest_pair_mean_abs_diff": nearest_abs_diff.mean(),
        "nearest_pair_p75_abs_diff": np.percentile(nearest_abs_diff, 75),
        "nearest_pair_p90_abs_diff": np.percentile(nearest_abs_diff, 90),
        "random_pair_median_abs_diff": np.median(random_abs_diff),
        "random_pair_mean_abs_diff": random_abs_diff.mean(),
        "share_nearest_pairs_abs_diff_gt_100": (nearest_abs_diff > 100).mean() * 100,
        "share_nearest_pairs_abs_diff_gt_250": (nearest_abs_diff > 250).mean() * 100,
    }])
    nn_summary.to_csv(os.path.join(OUTPUT_DIR, "focused_nearest_neighbor_ambiguity_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    data = [nearest_abs_diff, r andom_abs_diff]
    bp = ax.boxplot(
        data,
        labels=["Nearest-feature neighbor", "Random customer pair"],
        showfliers=False,
        patch_artist=True,
        widths=0.55,
    )
    for patch, color in zip(bp["boxes"], [COLORS["light_teal"], "#D8DDE5"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("#888888")
    for med in bp["medians"]:
        med.set_color(COLORS["crimson"])
        med.set_linewidth(1.8)
    for whisker in bp["whiskers"]:
        whisker.set_color("#999999")
    for cap in bp["caps"]:
        cap.set_color("#999999")

    ax.set_title("Total Spending Heterogeneity Among Similar Customer Profiles")
    ax.set_ylabel("Absolute TotalSpending difference")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.text(
        0.98,
        0.92,
        f"Nearest-neighbor median difference = {np.median(nearest_abs_diff):.0f}\n"
        f"Nearest-neighbor P90 difference = {np.percentile(nearest_abs_diff, 90):.0f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10.5,
        color=COLORS["charcoal"],
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C8C8C8", alpha=0.95),
    )
    savefig("fig2c_nearest_neighbor_ambiguity.png")


# Figure 3 - XGBoost error by spending quartile, representative split
xgb_col = "XGBoost_Predicted"
if xgb_col in preds.columns:
    xgb_pred = preds[xgb_col].to_numpy(dtype=float)
    error_df = pd.DataFrame({
        "Actual": actual,
        "Predicted": xgb_pred,
    })
    error_df["Residual"] = error_df["Actual"] - error_df["Predicted"]
    error_df["AbsError"] = error_df["Residual"].abs()
    error_df["RelativeError"] = error_df["AbsError"] / (error_df["Actual"].abs() + 1e-8)
    error_df["ActualQuartile"] = pd.qcut(
        error_df["Actual"],
        q=4,
        labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"],
    )

    quartile_summary = error_df.groupby("ActualQuartile", observed=False).agg(
        n=("Actual", "count"),
        mean_actual=("Actual", "mean"),
        median_actual=("Actual", "median"),
        mean_abs_error=("AbsError", "mean"),
        median_abs_error=("AbsError", "median"),
        mean_relative_error=("RelativeError", "mean"),
    )
    quartile_summary.to_csv(os.path.join(OUTPUT_DIR, "focused_repeated_xgboost_error_by_quartile.csv"))

    print("\nRepresentative XGBoost error by actual spending quartile")
    print(quartile_summary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    quartile_summary["mean_abs_error"].plot(
        kind="bar",
        ax=ax,
        color=[COLORS["light_teal"], "#9ED4CB", "#6AB6A9", COLORS["teal"]],
        edgecolor="none",
        width=0.62,
    )
    ax.set_title("XGBoost Prediction Error by Actual Spending Quartile")
    ax.set_xlabel("Actual TotalSpending quartile")
    ax.set_ylabel("Mean absolute error")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    for i, v in enumerate(quartile_summary["mean_abs_error"]):
        ax.text(i, v + 6, f"{v:.0f}", ha="center", va="bottom", fontsize=10.5, color=COLORS["charcoal"])
    plt.xticks(rotation=15, ha="right")
    savefig("fig3_representative_xgboost_error_by_quartile.png")

    # Figure 4 - actual vs predicted, top errors highlighted
    top_n = 8
    error_df["row_index"] = preds["row_index"].values if "row_index" in preds.columns else np.arange(len(error_df))
    top_err = error_df.nlargest(top_n, "AbsError")
    error_df.to_csv(os.path.join(OUTPUT_DIR, "focused_repeated_xgboost_error_table.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.scatter(error_df["Actual"], error_df["Predicted"], s=28, alpha=0.48, color=COLORS["xgb"], edgecolor="none")
    ax.scatter(
        top_err["Actual"],
        top_err["Predicted"],
        s=54,
        alpha=0.9,
        color=COLORS["crimson"],
        edgecolor="white",
        linewidth=0.7,
        label=f"Top {top_n} absolute errors",
    )
    min_val = min(error_df["Actual"].min(), error_df["Predicted"].min())
    max_val = max(error_df["Actual"].max(), error_df["Predicted"].max())
    ax.plot([min_val, max_val], [min_val, max_val], color=COLORS["crimson"], linestyle="--", linewidth=1.4, alpha=0.8)
    ax.set_title("Representative XGBoost Actual vs Predicted TotalSpending")
    ax.set_xlabel("Actual TotalSpending")
    ax.set_ylabel("Predicted TotalSpending")
    ax.legend(frameon=False)
    ax.grid(True)
    ax.set_axisbelow(True)
    savefig("fig4_representative_xgboost_actual_vs_predicted.png")


# Figure 5/6 - NN training curves from representative run
if nn_history is not None:
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.plot(nn_history["epoch"], nn_history["val_rmse"], color=COLORS["nn"], linewidth=2.2, label="Validation RMSE")
    if "val_mae" in nn_history.columns:
        ax.plot(nn_history["epoch"], nn_history["val_mae"], color=COLORS["teal"], linewidth=2.0, label="Validation MAE")

    best_idx = int(nn_history["val_rmse"].idxmin())
    best_epoch = int(nn_history.loc[best_idx, "epoch"])
    best_rmse = float(nn_history.loc[best_idx, "val_rmse"])
    ax.scatter(best_epoch, best_rmse, s=78, color=COLORS["crimson"], edgecolor="white", linewidth=0.8, zorder=5)
    ax.axvline(best_epoch, color=COLORS["crimson"], linestyle="--", linewidth=1.2, alpha=0.7)

    ax.set_title("Representative Neural Network Validation Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation error on original TotalSpending scale")
    ax.legend(frameon=False)
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.text(
        0.98,
        0.92,
        f"Best epoch = {best_epoch}\nBest val RMSE = {best_rmse:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        color=COLORS["charcoal"],
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#C8C8C8", alpha=0.95),
    )
    savefig("fig5_representative_nn_validation_curve.png")

    if "train_loss_scaled" in nn_history.columns:
        fig, ax = plt.subplots(figsize=(8.6, 5.2))
        ax.plot(nn_history["epoch"], nn_history["train_loss_scaled"], color=COLORS["linear"], linewidth=2.2)
        ax.set_title("Representative Neural Network Training Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss on standardized log target")
        ax.grid(True)
        ax.set_axisbelow(True)
        savefig("fig6_representative_nn_training_loss.png")


# Figure 7 - NN architecture comparison from representative run
if nn_configs is not None and "Best_Val_RMSE" in nn_configs.columns:
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    plot_cfg = nn_configs.sort_values("Best_Val_RMSE").copy()
    bars = ax.bar(
        plot_cfg["Config"],
        plot_cfg["Best_Val_RMSE"],
        color=[COLORS["nn"], "#7D8BD0", "#9DA7DD", "#B8C0EA"][:len(plot_cfg)],
        edgecolor="none",
        width=0.62,
    )
    ax.set_title("Representative Neural Network Architecture Comparison")
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Best validation RMSE")
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f}", ha="center", va="bottom", fontsize=10.5, color=COLORS["charcoal"])
    plt.xticks(rotation=20, ha="right")
    savefig("fig7_representative_nn_architecture_comparison.png")

