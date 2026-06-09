import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D
from pathlib import Path
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

output_dir = Path("eda_graph")
output_dir.mkdir(exist_ok=True)

# Graph style setting
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
rcParams['font.size'] = 10
rcParams['axes.linewidth'] = 0.8
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False
rcParams['xtick.direction'] = 'out'
rcParams['ytick.direction'] = 'out'

# Refined color palette
STRONG_POS = '#1A5276'   # dark navy — strong positive
WEAK_POS   = '#85C1E9'   # light blue — weak positive
STRONG_NEG = "#AB380B"   # dark goldenrod — strong negative
WEAK_NEG   = "#F8B064"   # wheat — weak negative
GRAY       = '#7F8C8D'
BG_STRIPE  = '#F8F9FA'
MEDIAN_COL = "#F4BA1C"   # goldenrod for median annotations

# Load data
df = pd.read_csv('marketing_campaign_cleaned.csv')

# Delete the features we won't consider for this task
spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts',
                  'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
redundant_cols = ['ProbAccpCmp', 'AcceptedCmp1', 'AcceptedCmp2',
                  'AcceptedCmp3', 'AcceptedCmp4', 'AcceptedCmp5', 'Response']
df_sl = df.drop(columns=spending_cols + redundant_cols)

def get_color(v):
    """
    color by correlation strength
    """
    if v >= 0.5: return STRONG_POS
    elif v > 0: return WEAK_POS
    elif v >= -0.5: return WEAK_NEG
    else: return STRONG_NEG

def plot_lollipop(df_sl, target_col='TotalSpending', save_dir=output_dir):
    """
    Graph a lollipop chart
    Args
        df_sl: all the candidate features
        target_col
        save_dir: direction of where the graph saved
    """
    numeric_cols = df_sl.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_col]
    corr = df_sl[numeric_cols + [target_col]].corr()
    spending_corr = corr[target_col].drop(target_col).sort_values()
        # sort_values(): the most negative is at the bottom

    colors = [get_color(v) for v in spending_corr.values]

    fig, ax = plt.subplots(figsize=(8, 8))

    # Alternating row stripes: add grey area
    for i in range(len(spending_corr)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color=BG_STRIPE, zorder=0)

    # Stems
    for i, (val, color) in enumerate(zip(spending_corr.values, colors)):
        ax.plot([0, val], [i, i], color=color, linewidth=1.5,  # From 0 to its correlation value
                alpha=0.85, zorder=2)

    # Dots: size corrs with abs(r)
    dot_sizes = [120 * abs(v) + 30 for v in spending_corr.values]
    ax.scatter(spending_corr.values, range(len(spending_corr)),
               color=colors, s=dot_sizes, zorder=3,
               edgecolors='white', linewidths=0.8)

    # Threshold shading
    ax.axvspan(0.5, 1.0, alpha=0.04, color=STRONG_POS, zorder=0)
    ax.axvspan(-1.0, -0.5, alpha=0.04, color=STRONG_NEG, zorder=0)

    # Reference lines
    ax.axvline(0, color='black', linewidth=0.8, zorder=3)
    ax.axvline(0.5, color=STRONG_POS, linewidth=0.7, linestyle='--', alpha=0.5, zorder=1)
    ax.axvline(-0.5, color=STRONG_NEG, linewidth=0.7, linestyle='--', alpha=0.5, zorder=1)

    # Threshold labels at top
    ax.text(0.51,  len(spending_corr) - 0.5, 'r = 0.5',
            fontsize=8, color=STRONG_POS, style='italic', va='bottom')
    ax.text(-0.51, len(spending_corr) - 0.5, 'r = −0.5',
            fontsize=8, color=STRONG_NEG, style='italic', ha='right', va='bottom')

    # Value labels
    for i, val in enumerate(spending_corr.values):
        offset = 0.025 if val >= 0 else -0.025
        ha     = 'left' if val >= 0 else 'right'
        weight = 'bold' if abs(val) >= 0.5 else 'normal'
        ax.text(val + offset, i, f'{val:.2f}',
                va='center', ha=ha, fontsize=8,
                color=get_color(val), fontweight=weight)

    ax.set_yticks(range(len(spending_corr)))
    ax.set_yticklabels(spending_corr.index, fontsize=9.5)
    ax.set_xlabel('Pearson Correlation Coefficient (r)', fontsize=10, labelpad=8)
    ax.set_xlim(-0.78, 0.98)
    ax.set_ylim(-0.8, len(spending_corr) - 0.2)
    ax.set_title('Pearson Correlation of Candidate Features\nwith Total Spending',
                 fontsize=12, fontweight='bold', pad=14)

    # Legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=STRONG_POS, markersize=8,
               label='Strong positive (r ≥ 0.5)'),
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=WEAK_POS, markersize=6,
               label='Weak positive (0 < r < 0.5)'),
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=WEAK_NEG, markersize=6,
               label='Weak negative (−0.5 < r < 0)'),
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=STRONG_NEG, markersize=8,
               label='Strong negative (r ≤ −0.5)'),
    ]
    ax.legend(handles=legend_elements, fontsize=8.5,
              framealpha=0.8, loc='lower right',
              edgecolor='#CCCCCC', borderpad=0.8)
    plt.tight_layout()
    plt.savefig(save_dir / 'fig1_lollipop.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_categorical_vs_target(df, cat_col, target_col, ax, subtitle):
    """
    Graph a box plot to see the correlation between target and categorical variables
    """
    # Order boxes by median of spending (highest to lowest)
    order = (df.groupby(cat_col)[target_col]
               .median()
               .sort_values(ascending=False)
               .index)
    data = [df[df[cat_col] == cat][target_col].values for cat in order]

    bp = ax.boxplot(data, labels=order, patch_artist=True,
                    medianprops=dict(color="#114CB1", linewidth=1.8),
                    whiskerprops=dict(linewidth=0.8, color=GRAY),
                    capprops=dict(linewidth=0.8, color=GRAY),
                    flierprops=dict(marker='o', markersize=2.5,
                                    alpha=0.4, color=GRAY,
                                    markeredgewidth=0))

    medians = [np.median(d) for d in data]
    max_med = max(medians)
    for patch in bp['boxes']:
        patch.set_facecolor("#F1E2AF")
        patch.set_alpha(0.6)
        patch.set_linewidth(0.6)

    # Median value labels
    for i, med in enumerate(medians):
        ax.text(i + 1, med + 30, f'{med:.0f}',
                ha='center', va='bottom', fontsize=8,
                color="#114CB1", fontweight='bold')

    # Sample size labels at bottom
    for i, d in enumerate(data):
        ax.text(i + 1, -250, f'n={len(d)}',
                ha='center', va='top', fontsize=7.5,
                color=GRAY, style='italic')

    ax.set_ylim(-400, df[target_col].max() * 1.1)
    ax.set_xlabel(cat_col, fontsize=9, labelpad=35)
    ax.set_title(subtitle, fontsize=10, pad=8)
    ax.set_ylabel('Total Spending', fontsize=9)
    ax.tick_params(labelsize=8.5)


def plot_categorical_figure(df_sl, save_dir=output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Total Spending by Categorical Features',
                 fontsize=16, fontweight='bold', y=1.02)
    fig.text(0.5, 0.94,
             'Boxes ordered by median total spending',
             ha='center', fontsize=8.5, color=GRAY, style='italic')

    plot_categorical_vs_target(df_sl, 'Education',      'TotalSpending', axes[0], '(a) Education level')
    plot_categorical_vs_target(df_sl, 'Marital_Status', 'TotalSpending', axes[1], '(b) Marital status')

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.45)
    plt.savefig(save_dir / 'fig2_categorical_boxplot.png', dpi=300, bbox_inches='tight')
    plt.show()   


# Consider squared term by using EDA: Scatter plots: numeric candidates vs TotalSpending 
def plot_scatter_grid(df_sl, candidates, target_col='TotalSpending', save_dir=output_dir):
    """
    This generates scatter plots with lienar fit line, quadratic fit lin
    Args:
        df_sl = cleaned dataframe
        candidates = all the candidate features selected from last step
        target_col = totalspending
        save_dir
    """
    numeric_candidates = [c for c in candidates if c != 'Education']
    
    n = len(numeric_candidates)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    
    # Construct subplot grid
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.5 * nrows))
    axes = axes.flatten()
    
    for i, col in enumerate(numeric_candidates):    # col = income, etc.
        ax = axes[i]
        r = df_sl[col].corr(df_sl[target_col])
        
        # Scatter
        ax.scatter(df_sl[col], df_sl[target_col],
                   alpha=0.2, s=8, color=STRONG_POS, linewidths=0)
        
        # Linear fit line
        m, b = np.polyfit(df_sl[col], df_sl[target_col], 1)
        x_line = np.linspace(df_sl[col].min(), df_sl[col].max(), 200)   # using 200 points to draw the line
        ax.plot(x_line, m * x_line + b,
                color="#EB3A3A", linewidth=1.5, label='Linear fit')
        
        # Quadratic fit line
        coef = np.polyfit(df_sl[col], df_sl[target_col], 2)
        ax.plot(x_line, np.polyval(coef, x_line),
                color="#E1A52C", linewidth=1.5,
                linestyle='--', label='Quadratic fit')
        
        # Labels of each subplot
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel('Total Spending', fontsize=9)
        ax.set_title(f'r = {r:.2f}', fontsize=9, color=GRAY, style='italic')
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, framealpha=0.6)
    
    # Hide unused subplots (if grids are more than features)
    for j in range(len(numeric_candidates), len(axes)):
        axes[j].set_visible(False)
    
    fig.suptitle('Scatter Plots of Numeric Candidate Features vs. Total Spending\n',
                 fontsize=16, fontweight='bold', y=1.01)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'fig3_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_count_median_trends(
    df_sl,
    count_features=None,
    target_col="TotalSpending",
    save_dir=output_dir
):
    """
    Plot median TotalSpending by count value for discrete numeric predictors.
    
    This figure is used as an EDA diagnostic for possible squared terms.
    For each count variable, the graph shows:
    - median TotalSpending at each count value
    - sample size at each count value
    - linear fit on the median trend
    - quadratic fit on the median trend
    - Pearson correlation with TotalSpending
    """

    if count_features is None:
        count_features = [
            "NumCatalogPurchases",
            "NumStorePurchases",
            "NumWebPurchases",
            "NumWebVisitsMonth"
        ]

    n = len(count_features)
    ncols = 2
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.8 * nrows))
    axes = axes.flatten()

    for i, col in enumerate(count_features):
        ax = axes[i]

        # Group by each count value and compute median + sample size
        # NumStorePurchases = 0 
        # NumStorePurchases = 1 
        # summary is a dataframe
        summary = (
            df_sl.groupby(col)[target_col]
            .agg(median="median", count="count")
            .reset_index()
            .sort_values(col)
        )

        # Pearson correlation using original observations
        r = df_sl[col].corr(df_sl[target_col])

        # Bar plot for median spending at each count value
        ax.bar(
            summary[col],
            summary["median"],
            color=WEAK_POS,
            edgecolor="white",
            linewidth=0.6,
            alpha=0.35,
            zorder=1,
            label="Median spending"
        )

        # Median trend line: connect each count value's median
        ax.plot(
            summary[col],
            summary["median"],
            color=STRONG_POS,
            marker="o",
            markersize=5,
            linewidth=1.7,
            zorder=2,
            label="Median trend"
        )

        # Fit lines only if enough unique count values
        if summary[col].nunique() >= 3:
            x_line = np.linspace(summary[col].min(), summary[col].max(), 200)

            # Linear fit on median trend
            linear_coef = np.polyfit(summary[col], summary["median"], 1)
            ax.plot(
                x_line,
                np.polyval(linear_coef, x_line),
                color="#EB3A3A",
                linewidth=1.5,
                linestyle="-",
                zorder=3,
                label="Linear fit"
            )

            # Quadratic fit on median trend
            quad_coef = np.polyfit(summary[col], summary["median"], 2)
            ax.plot(
                x_line,
                np.polyval(quad_coef, x_line),
                color="#E1A52C",
                linewidth=1.7,
                linestyle="--",
                zorder=4,
                label="Quadratic fit"
            )

        # Sample size labels
        for k, (_, row) in enumerate(summary.iterrows()):
            offset = 15 if k % 2 == 0 else 55
            ax.text(
                row[col],
                row["median"] + offset,
                f"n={int(row['count'])}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=GRAY
            )

        # Titles and labels
        ax.set_title(
            f"{col}\nPearson r = {r:.2f}",
            fontsize=12,
            fontweight="bold",
            color="#333333",
            pad=8
        )
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("Median Total Spending", fontsize=9)
        ax.tick_params(labelsize=8.5)

        # Grid and legend
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
        ax.legend(fontsize=7.5, framealpha=0.75, loc="best")

    # Hide unused axes
    for j in range(len(count_features), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(
        "Median Total Spending by Purchase Count Variables\n",
        fontsize=16,
        fontweight="bold",
        y=1
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.subplots_adjust(hspace=0.45, wspace=0.25)
    plt.show()
    
def screen_interaction_terms(df, target_col, interaction_pairs):
    """
    Screen candidate interaction terms.
    For each pair (x1, x2), compare:
        Base model:
            y ~ x1 + x2
        Interaction model:
            y ~ x1 + x2 + x1*x2
    The interaction term is kept as a candidate if it:
        - improves adjusted R²
        - lowers AIC
        - lowers cross-validated RMSE
    This is only candidate screening, not final feature selection.
    """
    results = []

    for x1, x2 in interaction_pairs:
        temp = df[[x1, x2, target_col]].dropna().copy()

        # Center variables before creating interaction
        # This reduces multicollinearity between main effects and interaction term
        x1_c = x1 + "_c"
        x2_c = x2 + "_c"

        # Center variable: Income_c = income - mean(income)
        # 因为如果直接cross，很容易multicollinearity
        temp[x1_c] = temp[x1] - temp[x1].mean()
        temp[x2_c] = temp[x2] - temp[x2].mean()

        # Create interaction term
        inter_name = x1 + "_x_" + x2
        temp[inter_name] = temp[x1_c] * temp[x2_c]

        y = temp[target_col]

        # Base model: y ~ x1 + x2  (OLS fitting: minimize sum of sqaured residuals)
        X_base = sm.add_constant(temp[[x1_c, x2_c]])
        base_model = sm.OLS(y, X_base).fit()

        # Interaction model: y ~ x1 + x2 + x1*x2
        X_inter = sm.add_constant(temp[[x1_c, x2_c, inter_name]])
        inter_model = sm.OLS(y, X_inter).fit()

        # Cross-validation RMSE: 5-fold 
        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        base_cv_rmse = -cross_val_score(
            LinearRegression(),
            temp[[x1_c, x2_c]],
            y,
            cv=kf,
            scoring="neg_root_mean_squared_error"
        ).mean()

        inter_cv_rmse = -cross_val_score(
            LinearRegression(),
            temp[[x1_c, x2_c, inter_name]],
            y,
            cv=kf,
            scoring="neg_root_mean_squared_error"
        ).mean()

        # Store result
        results.append({
            "interaction": inter_name,
            "base_R2": base_model.rsquared,
            "inter_R2": inter_model.rsquared,
            "R2_gain": inter_model.rsquared - base_model.rsquared,

            "base_adj_R2": base_model.rsquared_adj,
            "inter_adj_R2": inter_model.rsquared_adj,
            "adj_R2_gain": inter_model.rsquared_adj - base_model.rsquared_adj,

            "base_AIC": base_model.aic,
            "inter_AIC": inter_model.aic,
            "AIC_change": inter_model.aic - base_model.aic,

            "base_BIC": base_model.bic,
            "inter_BIC": inter_model.bic,
            "BIC_change": inter_model.bic - base_model.bic,


            "base_CV_RMSE": base_cv_rmse,
            "inter_CV_RMSE": inter_cv_rmse,
            "CV_RMSE_change": inter_cv_rmse - base_cv_rmse
        })

    table = pd.DataFrame(results)

    # Decision rule
    table["Recommendation"] = np.where(
        (table["adj_R2_gain"] > 0) &
        (table["AIC_change"] < 0) &
        (table["CV_RMSE_change"] < 0)&
        (table["BIC_change"] < 0),
        "Keep as candidate",
        "Drop for now"
    )
    return table.sort_values("adj_R2_gain", ascending=False)


# Run 1
plot_lollipop(df_sl)

# Run 2
plot_categorical_figure(df_sl)

# Run 3
candidates = ['Income', 'NumCatalogPurchases', 'NumStorePurchases',
              'NumWebPurchases', 'NumWebVisitsMonth', 'Children', 'Education']
plot_scatter_grid(df_sl, candidates)

# Run 4
count_features = [
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebPurchases",
    "NumWebVisitsMonth"
]
plot_count_median_trends(df_sl, count_features)

# Run 5
interaction_pairs = [
    ("Income", "Children"),
    ("Income", "NumCatalogPurchases"),
    ("Income", "NumWebPurchases"),
    ("Income", "NumStorePurchases"),
    ("NumWebVisitsMonth", "NumWebPurchases")
]

interaction_screen = screen_interaction_terms(
    df_sl,
    target_col="TotalSpending",
    interaction_pairs=interaction_pairs
)

print(" Interaction Screening Table")
print(interaction_screen.round(4).to_string(index=False))
cols_to_show = [
    "interaction",
    "R2_gain",
    "adj_R2_gain",
    "AIC_change",
    "BIC_change",
    "CV_RMSE_change",
    "Recommendation"
]

print(interaction_screen[cols_to_show].round(4).to_string(index=False))
interaction_screen[cols_to_show].to_csv(
    output_dir / "interaction_screening_table_summary.csv",
    index=False
)




