import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

INTERVALS_CSV = "conformal_results_xgb/test_prediction_intervals.csv"
RESPONSE_CSV = "campaign_response_predictions.csv"
OUTPUT_DIR = "business_analysis"

SMALL_EPS = 1e-8  # prevent division by zero in relative uncertainty

COLORS = {
    "blue": "#456990",
    "red": "#EF767A",
    "teal": "#48C0AA",
    "dark": "#2C2C2A",
    "orange": "#E07B39",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_merge():
    """
    Merge conformal spending intervals with response probabilities.

    Stage 1 (response model): P_Response = P(customer responds to campaign)
    Stage 2 (spending model): CQR interval = conditional spending if customer responds

    Joined on Original_Index. Only customers present in both files are kept.
    """
    intervals = pd.read_csv(INTERVALS_CSV)
    response = pd.read_csv(RESPONSE_CSV)

    # Clean column names
    intervals.columns = intervals.columns.str.strip()
    response.columns = response.columns.str.strip()

    print("Intervals columns:", intervals.columns.tolist())
    print("Response columns:", response.columns.tolist())


    if "Original_Index" not in intervals.columns:
        if "original_index" in intervals.columns:
            intervals = intervals.rename(columns={"original_index": "Original_Index"})
        elif "Original Index" in intervals.columns:
            intervals = intervals.rename(columns={"Original Index": "Original_Index"})
        elif "index" in intervals.columns:
            intervals = intervals.rename(columns={"index": "Original_Index"})
        elif "Unnamed: 0" in intervals.columns:
            intervals = intervals.rename(columns={"Unnamed: 0": "Original_Index"})
        else:
            raise KeyError(
                "Cannot find Original_Index in intervals file. "
                f"Available columns are: {intervals.columns.tolist()}"
            )

    if "Original_Index" not in response.columns:
        if "original_index" in response.columns:
            response = response.rename(columns={"original_index": "Original_Index"})
        elif "Original Index" in response.columns:
            response = response.rename(columns={"Original Index": "Original_Index"})
        elif "index" in response.columns:
            response = response.rename(columns={"index": "Original_Index"})
        elif "Unnamed: 0" in response.columns:
            response = response.rename(columns={"Unnamed: 0": "Original_Index"})
        else:
            raise KeyError(
                "Cannot find Original_Index in response file. "
                f"Available columns are: {response.columns.tolist()}"
            )


    response = response.rename(columns={
        "Response Probability": "P_Response",
        "Response_Probability": "P_Response",
        "response_probability": "P_Response",
        "P(response)": "P_Response",
        "P_Response": "P_Response",
        "Actual": "Actual_Response",
        "actual": "Actual_Response",
        "Actual_Response": "Actual_Response",
        "Predicted Class": "Predicted_Response_Class",
        "Predicted_Class": "Predicted_Response_Class",
        "predicted_class": "Predicted_Response_Class",
    })

    if "P_Response" not in response.columns:
        raise KeyError(
            "Cannot find response probability column. "
            f"Available columns are: {response.columns.tolist()}"
        )

    if "Actual_Response" not in response.columns:
        response["Actual_Response"] = np.nan

    intervals["Original_Index"] = intervals["Original_Index"].astype(int)
    response["Original_Index"] = response["Original_Index"].astype(int)

    merged = intervals.merge(
        response[["Original_Index", "P_Response", "Actual_Response"]],
        on="Original_Index",
        how="inner"
    )

    if "Predicted" in merged.columns:
        merged = merged.rename(columns={"Predicted": "Spending_Point_Pred"})
    elif "Spending_Point_Pred" not in merged.columns:
        raise KeyError(
            "Cannot find spending point prediction column. "
            f"Available columns are: {merged.columns.tolist()}"
        )

    print("Merged shape:", merged.shape)

    return merged

def compute_business_metrics(df):
    """
    Two-stage customer value framework.

    Expected_Revenue = P_Response * Spending_Point_Pred
    
    CQR interval (Conditional_Spending_Lower / Upper) 
    
    Conservative_Ranking_Score = P_Response * CQR_PI_Lower
    
    Upside_Potential_Score = P_Response * CQR_PI_Upper

    Risk_Adjusted_Revenue = Expected_Revenue / (1 + Relative_Uncertainty)
    # invertal lenght/expected value
    """
    df = df.copy()

    df["Expected_Revenue"] = df["P_Response"] * df["Spending_Point_Pred"]

    df["Conditional_Spending_Lower"] = df["CQR_PI_Lower"]
    df["Conditional_Spending_Upper"] = df["CQR_PI_Upper"]
    df["Spending_Uncertainty"] = df["CQR_Interval_Width"]
    df["Relative_Uncertainty"] = (
        df["Spending_Uncertainty"] / np.maximum(df["Spending_Point_Pred"], SMALL_EPS)
    )

   
    df["Conservative_Ranking_Score"] = df["P_Response"] * df["CQR_PI_Lower"]
    df["Upside_Potential_Score"] = df["P_Response"] * df["CQR_PI_Upper"]

    df["Risk_Adjusted_Revenue"] = (
        df["Expected_Revenue"] / (1 + df["Relative_Uncertainty"])
    )

    # response 分成3 groups
    df["Response_Tier"] = pd.cut(
    df["P_Response"],
    bins=[-np.inf, 0.3, 0.6, 1.0],
    labels=["Low (0–30%)", "Medium (30–60%)", "High (60–100%)"],
    include_lowest=True
)

    df["Expected_Revenue_Tier"] = pd.cut(
        df["Expected_Revenue"],
        bins=[-np.inf, 50, 150, 400, np.inf],
        labels=["Low (<$50)", "Medium ($50–150)", "High ($150–400)", "Premium (>$400)"],
        include_lowest=True
    )

    med_p = df["P_Response"].median()
    med_spend = df["Spending_Point_Pred"].median()
    med_upper = df["CQR_PI_Upper"].median()

    def classify(row):
        high_p = row["P_Response"] > med_p
        high_spend = row["Spending_Point_Pred"] > med_spend
        high_er = row["Expected_Revenue"] > df["Expected_Revenue"].median()
        high_upper = row["CQR_PI_Upper"] > med_upper
        wide = row["Relative_Uncertainty"] > df["Relative_Uncertainty"].median()

        if high_p and high_er:
            return "Priority targets"
        elif high_p and not high_er:
            return "Volume campaigns"
        elif not high_p and high_spend and wide:
            return "Risky high-upside"
        elif not high_p and high_upper:
            return "Win-back candidates"
        elif not high_p and high_spend:
            return "Upsell candidates"
        else:
            return "Deprioritize"

    df["Strategic_Segment"] = df.apply(classify, axis=1)
    return df


def save_summary_tables(df):
    """
    Three summary tables saved
    """

    rt = df.groupby("Response_Tier", observed=True).agg(
        n_customers =("P_Response", "count"),
        avg_p_response =("P_Response", "mean"),
        avg_spending_point_pred =("Spending_Point_Pred", "mean"),
        avg_expected_revenue =("Expected_Revenue", "mean"),
        avg_cqr_lower =("CQR_PI_Lower", "mean"),
        avg_cqr_upper =("CQR_PI_Upper", "mean"),
        avg_spending_uncertainty =("Spending_Uncertainty", "mean"),
        avg_relative_uncertainty =("Relative_Uncertainty", "mean"),
        avg_risk_adjusted_rev =("Risk_Adjusted_Revenue", "mean"),
    ).round(2)

    # B. By expected revenue tier
    et = df.groupby("Expected_Revenue_Tier", observed=True).agg(
        n_customers =("P_Response", "count"),
        avg_p_response =("P_Response", "mean"),
        avg_spending_point_pred =("Spending_Point_Pred", "mean"),
        avg_expected_revenue =("Expected_Revenue", "mean"),
        avg_cqr_lower =("CQR_PI_Lower", "mean"),
        avg_cqr_upper =("CQR_PI_Upper", "mean"),
        avg_spending_uncertainty=("Spending_Uncertainty", "mean"),
        avg_risk_adjusted_rev =("Risk_Adjusted_Revenue", "mean"),
    ).round(2)

    # C. By strategic segment
    seg = df.groupby("Strategic_Segment").agg(
        n_customers =("P_Response", "count"),
        avg_p_response =("P_Response", "mean"),
        avg_spending_point_pred =("Spending_Point_Pred", "mean"),
        avg_expected_revenue =("Expected_Revenue", "mean"),
        avg_spending_uncertainty =("Spending_Uncertainty", "mean"),
        avg_risk_adjusted_rev =("Risk_Adjusted_Revenue", "mean"),
    ).round(2) 

    rt.to_csv(os.path.join(OUTPUT_DIR, "summary_response_tier.csv"))
    et.to_csv(os.path.join(OUTPUT_DIR, "summary_revenue_tier.csv"))
    seg.to_csv(os.path.join(OUTPUT_DIR, "summary_strategic_segment.csv"))

# Plot B: Marketing Prioritization Matrix 
def plot_B_prioritization_matrix(df):
    """
    x = P_Response, y = Expected_Revenue.
    Bubble size = Spending_Uncertainty (CQR interval width).
    Colour = Risk_Adjusted_Revenue.
    Median lines at data medians.
    """
    med_p = df["P_Response"].median()
    med_er = df["Expected_Revenue"].median()

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_facecolor("#F7F7F5")

    sc = ax.scatter(
        df["P_Response"],
        df["Expected_Revenue"],
        s=df["Spending_Uncertainty"] / 3,
        c=df["Risk_Adjusted_Revenue"],
        cmap="YlOrRd",
        alpha=0.80,
        zorder=3,
        edgecolors="#888880",
        linewidths=0.3,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label(
        "Risk-Adjusted Revenue ($)",
        fontsize=8
    )

    # Median lines at actual data medians
    ax.axvline(med_p,  color="#444441", linestyle="--", linewidth=1.2,
               alpha=0.6, label=f"Median P_response ({med_p:.0%})")
    ax.axhline(med_er, color="#444441", linestyle=":",  linewidth=1.2,
               alpha=0.6, label=f"Median Expected Revenue (${med_er:.0f})")

    bbox_kw = dict(pad=4, edgecolor="none", boxstyle="round,pad=0.4")
    tkw = dict(transform=ax.transAxes, fontsize=8.5,
               color="#2C2C2A", zorder=6)

    ax.text(0.01, 0.99,
            "Low response + high spending",
            ha="left", va="top",
            bbox=dict(facecolor="#456990", alpha=0.80, **bbox_kw), **tkw)


    ax.text(0.01, 0.04,
            "Low response + low revenue",
            ha="left", va="top",
            bbox=dict(facecolor="#BBBBBB", alpha=0.80, **bbox_kw), **tkw)


    ax.text(0.99, 0.99,
            "High response + high revenue",
            ha="right", va="top",
            bbox=dict(facecolor="#EF767A", alpha=0.80, **bbox_kw), **tkw)


    ax.text(0.99, 0.01,
            "High response + low revenue",
            ha="right", va="bottom",
            bbox=dict(facecolor="#48C0AA", alpha=0.80, **bbox_kw), **tkw)

    ax.set_xlabel("Response Probability  P(respond to campaign)", fontsize=10)
    ax.set_ylabel("Expected Revenue ($)",
                  fontsize=10)
    ax.set_title(
        "Marketing Prioritization Matrix\n"
        "bubble size = CQR interval width",
        fontsize=10
    )
    ax.legend(fontsize=8, loc="center right",
              framealpha=0.9, edgecolor="#DDDDDD")
    ax.grid(alpha=0.15, zorder=0, color="#AAAAAA")

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "B_prioritization_matrix.png"), dpi=150)
    plt.close(fig)

# Plot C
def plot_C_top10(df):
    """
    Left panel: response probability bar.
    Right panel: Spending_Point_Pred with CQR conditional spending interval shown as error bars.
    """
    top10 = df.nlargest(10, "Risk_Adjusted_Revenue").reset_index(drop=True)
    top10["label"] = "C-" + top10["Original_Index"].astype(str)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    y = np.arange(len(top10))

    bars = ax1.barh(
        y,
        top10["P_Response"] * 100,
        color=COLORS["red"],
        alpha=0.8,
        zorder=3
    )

    ax1.axvline(
        50,
        color=COLORS["dark"],
        linestyle="--",
        linewidth=1,
        alpha=0.5,
        label="50% threshold"
    )

    for bar in bars:
        w = bar.get_width()
        ax1.text(
            w + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.0f}%",
            va="center",
            fontsize=8,
            color=COLORS["dark"]
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(top10["label"], fontsize=9)
    ax1.set_xlabel("Response probability (%)", fontsize=10)
    ax1.set_title("① Response Probability", fontsize=12)
    ax1.set_xlim(0, 110)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(axis="x", alpha=0.25, zorder=0)

    xerr_low = np.maximum(
        top10["Spending_Point_Pred"] - top10["CQR_PI_Lower"],
        0
    )

    xerr_high = np.maximum(
        top10["CQR_PI_Upper"] - top10["Spending_Point_Pred"],
        0
    )

    ax2.barh(
        y,
        top10["Spending_Point_Pred"],
        color=COLORS["blue"],
        alpha=0.6,
        zorder=2,
        label="Spending point prediction"
    )

    ax2.errorbar(
        top10["Spending_Point_Pred"],
        y,
        xerr=[xerr_low, xerr_high],
        fmt="none",
        color=COLORS["teal"],
        capsize=5,
        linewidth=1.8,
        zorder=4,
        label="CQR conditional spending interval\n(95% coverage, if customer responds)"
    )

    for i, row in top10.iterrows():
        ax2.text(
            row["CQR_PI_Lower"] - 10,
            i,
            f"${row['CQR_PI_Lower']:.0f}",
            ha="right",
            va="center",
            fontsize=8,
            color=COLORS["dark"]
        )

        ax2.text(
            row["CQR_PI_Upper"] + 10,
            i,
            f"${row['CQR_PI_Upper']:.0f}",
            ha="left",
            va="center",
            fontsize=8,
            color=COLORS["dark"]
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(top10))
    ax2.set_xlabel("Conditional spending ($) [if customer responds]", fontsize=10)
    ax2.set_title("Spending Point Prediction + CQR Interval", fontsize=12)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.25, zorder=0)

    ax1.invert_yaxis()
    ax2.invert_yaxis()

    fig.suptitle(
        "Top 10 Customers by Risk-Adjusted Revenue",
        fontsize=18,
        y=1.02
    )

    fig.tight_layout()
    fig.savefig(
        os.path.join(OUTPUT_DIR, "C_top10_risk_adjusted.png"),
        dpi=150,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("Saved: C_top10_risk_adjusted.png")

# Plot D:
def plot_D_segment_heatmap(df):
    """
    Enhanced heatmap combining customer counts with avg Expected Revenue.
    Rows = response probability tier, Cols = expected revenue tier.
    """
    pivot_n  = df.groupby(
        ["Response_Tier", "Expected_Revenue_Tier"], observed=True
    ).size().unstack(fill_value=0)

    pivot_er = df.groupby(
        ["Response_Tier", "Expected_Revenue_Tier"], observed=True
    )["Expected_Revenue"].mean().unstack(fill_value=0).round(0)

    pivot_rar = df.groupby(
        ["Response_Tier", "Expected_Revenue_Tier"], observed=True
    )["Risk_Adjusted_Revenue"].mean().unstack(fill_value=0).round(0)

    n_rows = len(pivot_n.index)
    n_cols = len(pivot_n.columns)

    cell_size = 2.2
    fig, ax = plt.subplots(figsize=(n_cols * cell_size + 3,
                                    n_rows * cell_size + 2))

    im = ax.imshow(pivot_n.values, cmap="Blues", aspect="equal",
                   vmin=0, vmax=pivot_n.values.max())

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(pivot_n.columns, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(pivot_n.index, fontsize=9)

    for i in range(n_rows):
        for j in range(n_cols):
            n_val = pivot_n.values[i, j]
            er_val = pivot_er.values[i, j]
            rar_val = pivot_rar.values[i, j]
            total = pivot_n.values.sum()
            pct = n_val / total * 100
            dark = n_val > pivot_n.values.max() * 0.55
            txt_color = "white" if dark else COLORS["dark"]

            # Line 1: customer count + percentage
            ax.text(j, i - 0.18,
                    f"n={n_val}  ({pct:.1f}%)",
                    ha="center", va="center", fontsize=12,
                    fontweight="bold", color=txt_color)

            # Line 2: avg expected revenue
            ax.text(j, i + 0.18,
                    f"ER ${er_val:.0f}",
                    ha="center", va="center", fontsize=13,
                    color=txt_color, style="italic")

            rect = plt.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                fill=False, edgecolor="#AAAAAA", linewidth=0.8
            )
            ax.add_patch(rect)

    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label("Number of customers", fontsize=9)

    ax.set_xlabel(
        "Expected Revenue tier",
        fontsize=12, labelpad=10
    )
    ax.set_ylabel("Response probability tier", fontsize=12)
    ax.set_title(
        "Customer Segment Heatmap",
        fontsize=15, pad=12
    )

    corner_kw = dict(fontsize=7.5, color="#2C2C2A",
                     bbox=dict(pad=2, edgecolor="none",
                               boxstyle="round,pad=0.3"))
    ax.text(n_cols - 1, n_rows - 1,
            "Priority",
            ha="center", va="center", fontweight="bold",
            bbox=dict(facecolor="#F0444A", alpha=0.5, pad=2,
                      edgecolor="none", boxstyle="round,pad=0.3"),
            fontsize=7, color="#2C2C2A",
            transform=ax.transData, zorder=5)

    ax.text(0, 0,
            "Deprioritize",
            ha="center", va="center", fontweight="bold",
            bbox=dict(facecolor="#BBBBBB", alpha=0.5, pad=2,
                      edgecolor="none", boxstyle="round,pad=0.3"),
            fontsize=7, color="#2C2C2A",
            transform=ax.transData, zorder=5)

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "D_segment_heatmap.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved: D_segment_heatmap.png")

def save_highlight_customers(df):
    """
    Save high-response high-revenue customers for RFM/K-means plotting.

    Rule:
    High response = P_Response >= 0.60
    High revenue  = Expected_Revenue > 400
    """
    highlight_df = df[
        (df["P_Response"] >= 0.60) &
        (df["Expected_Revenue"] > 400)
    ].copy()

    highlight_df = highlight_df.sort_values(
        "Expected_Revenue",
        ascending=False
    ).reset_index(drop=True)

    highlight_df["Customer_Label"] = "C-" + highlight_df["Original_Index"].astype(str)
    highlight_df["Highlight_Group"] = "High response + high revenue"

    keep_cols = [
        "Original_Index",
        "Customer_Label",
        "P_Response",
        "Spending_Point_Pred",
        "Expected_Revenue",
        "Risk_Adjusted_Revenue",
        "CQR_PI_Lower",
        "CQR_PI_Upper",
        "CQR_Interval_Width",
        "Highlight_Group"
    ]

    highlight_df = highlight_df[keep_cols]

    out_path = os.path.join(
        OUTPUT_DIR,
        "highlight_high_response_high_revenue_customers.csv"
    )

    highlight_df.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("Number of high-response high-revenue customers:", len(highlight_df))
    print(highlight_df.head())

    return highlight_df
    
# Main 
if __name__ == "__main__":
    df = load_and_merge()
    df = compute_business_metrics(df)

    save_summary_tables(df)
    highlight_df = save_highlight_customers(df)
    plot_B_prioritization_matrix(df)
    plot_C_top10(df)
    plot_D_segment_heatmap(df)

    df.round(2).to_csv(
        os.path.join(OUTPUT_DIR, "full_customer_analysis.csv"), index=False
    )
