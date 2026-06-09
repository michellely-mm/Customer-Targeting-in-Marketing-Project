import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
import statsmodels.api as sm

from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

class LinearRegressionChecker:
    """
    A general diagnostic class for fitted regression models.
    This class can be used with any fitted regression model as long as the user provides:
        x: The feature matrix used by the model
            X must be numeric. Categorical variables should be encoded first
        y_tru
            The true target values
        y_pred:
            The predicted values from the fitted model

    Parameters:
        X: pandas DataFrame or array-like fatures matrix used in the fitted model
        y_true: pandas Series
        y_oredL pandas Series
        model_name: str
            Name used for plt titles and output labels
        output_dir: str or None
            If a folder path is given, plots will also be saved
        independence_note: str or none
            Opt explanation for why the independece assumption is reasoable or not
    """
    def __init__(
        self,
        X,
        y_true,
        y_pred,
        model_name="Regression Model",
        output_dir=None,
        independence_note=None,
        encode_categoricals=False,
        drop_first=True
    ):
        # Validate and store X
        self.X = self._validate_numeric_X(
            X,
            encode_categoricals=encode_categoricals,
            drop_first=drop_first
        )

        # Convert y_true and y_pred to clean pandas Series
        self.y_true = self._to_series(y_true, name="y_true")
        self.y_pred = self._to_series(y_pred, name="y_pred")

        # Check dimensions
        if len(self.y_true) != len(self.y_pred):
            raise ValueError("y_true and y_pred must have the same length.")

        if len(self.X) != len(self.y_true):
            raise ValueError("X and y_true must have the same number of rows.")

        # Compute residuals
        self.residuals = self.y_true - self.y_pred

        # Model naming
        self.model_name = model_name
        self.safe_model_name = self._clean_filename(model_name)

        # Output directory
        self.output_dir = output_dir
        if self.output_dir is not None:
            os.makedirs(self.output_dir, exist_ok=True)

        # Independence explanation
        self.independence_note = independence_note

        # This will store final assumption-checking results
        self.summary_rows = []

        encode_categoricals = False

    
    # Helper function 1
    def _clean_filename (self, name):
        """
        Conver model name into a proper filename
        """
        name = str(name)
        name = re.sub(r"[^A-Za-z0-9]+", "_", name)
        name = name.strip("_")
        return name
    
    # Helper function 2: convert input into pandas series
    def _to_series(self, x, name = "value"):
        """
        Convert numpy array, list, or pandas Series into pandas Series.

        This makes the class work with both sklearn and statsmodels outputs.
        """
        if isinstance(x, pd.Series):
            return x.reset_index(drop=True)

        return pd.Series(np.asarray(x).ravel(), name=name)
    
    # Helper fucntion 3: validate X
    def _validate_numeric_X(self, X, encode_categoricals=False, drop_first=True):
        """
        Make sure X is a numeric DataFrame

        VIF and Breusch-pagan test require numeric predictors
        If X contains string categorical variables, encode them before using this check

        If encode_categoricals=True, categorical columns are automatically one-hot encoded using pandas.get_dummies().
        If encode_categoricals=False and X contains non-numeric columns, the function raises an error.

        X: pandas DataFrame or arrary-like
            feature matrix used by the model

        encode_categoricals: bool
            If True, automatically one-hot encode non-numeric columns
        
        drop_first: bool
            If true, drop the first dummy category to avoid perfect multicollinearity
        """

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        X = X.copy()

        non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()

        if len(non_numeric) > 0:
            if encode_categoricals:
                print(
                    f"One-hot encoding categorical columns: {non_numeric}"
                )

                X = pd.get_dummies(
                    X,
                    columns=non_numeric,
                    drop_first=drop_first,
                    dtype=float
                )

            else:
                raise ValueError(
                    f"X contains non-numeric columns: {non_numeric}. "
                    "Please encode categorical variables before running assumption checks, or set encode_categoricals=True."
                )

        # Final safety check
        non_numeric_after = X.select_dtypes(exclude=[np.number]).columns.tolist()

        if len(non_numeric_after) > 0:
            raise ValueError(
                f"X still contains non-numeric columns after encoding: {non_numeric_after}."
            )

        return X.reset_index(drop=True)
    
    # Helper function 4: save or show plot
    def _save_or_show_plot(self, fig, filename):
        """
        Save plot if output_dir is provided, then display it
        """
        if self.output_dir is not None:
            path = os.path.join(self.output_dir, filename)
            fig.savefig(path, dpi = 150, bbox_inches = "tight")
        plt. show()
    
    # Helper function 5: summary table 
    def _add_summary_row(self, assumption, method, result,evidence, suggestion):
        """
        Final summary table
        """
        self.summary_rows.append({
            "Assumption": assumption,
            "Method": method,
            "Result": result,
            "Evidence": evidence,
            "Suggested Fix": suggestion
        })

    # Return summary table
    def get_summary(self):
        """
        Return the assumption-checking summary table
        """
        return pd.DataFrame(self.summary_rows)
    
    # Save summary table
    def save_summary(self, filename=None):
        """
        Save the assumption-checking summary table as a CSV file.

        If output_dir is provided, the CSV is saved inside output_dir.
        If output_dir is None, the CSV is saved in the current working directory.
        """
        summary = self.get_summary()

        if filename is None:
            filename = f"{self.safe_model_name}_assumption_summary.csv"

        if self.output_dir is not None:
            path = os.path.join(self.output_dir, filename)
        else:
            path = filename

        summary.to_csv(path, index=False)

        print(f"Summary saved to: {path}")

        return summary
    
    def info(self):
        """
        Print basic information about the checker object.
        """
        print(f"Regression Assumption Checker: {self.model_name}")
        print(f"Number of observations: {len(self.y_true)}")
        print(f"Number of predictors: {self.X.shape[1]}")
        print(f"Output directory: {self.output_dir}")
        print()
        print("First five residuals:")
        print(self.residuals.head())


    # Helper fucntionL set consistent plot style
    def _set_plot_style(self):
        """
        Set a consistent visual style for all diagnostic plots.
        """
        plt.rcParams["font.family"] = "serif"
        plt.rcParams["font.size"] = 10
        plt.rcParams["axes.spines.top"] = False
        plt.rcParams["axes.spines.right"] = False
        plt.rcParams["axes.linewidth"] = 0.8
        plt.rcParams["xtick.direction"] = "out"
        plt.rcParams["ytick.direction"] = "out"

    # Helper function for graphing (LOWESS: locally weighted scatterplot Smoothing)
    # want residuals around 0
    # curved lowess - residual is not randomly disctibuted
    def _add_lowess_line(self, ax, x, y, frac=0.30, color="#E1A52C", label="LOWESS trend"):
        """
        Add a LOWESS smoothing line to an axis.
        """
        smooth = lowess(
            y,
            x,
            frac=frac,
            return_sorted=True
        )

        ax.plot(
            smooth[:, 0],
            smooth[:, 1],
            color=color,
            linewidth=2,
            label=label
        )
    
    # Helper function: print check result
    def _print_check_result(self, assumption, method, result, evidence, suggestion):
        """
        Print assumption-checking result in a consistent format.
        """
        print(f"[{assumption}]")
        print(f"Method : {method}")
        print(f"Result : {result}")
        print(f"Evidence: {evidence}")
        print(f"Suggested Fix: {suggestion}")
        print()


    # Assumption 1: Linearity
    def check_linearity(self):
        """
        Check linearity using residuals vs fitted values plot

        PASS:
            residuals are randomly scattered around 0
            LOWESS trend line is approximately flat

        WARNING / FAIL:
            Clear curve, U-shape, inverted U-shape, or systematic pattern.
        """
        self._set_plot_style()
        
        fig, ax = plt.subplots(figsize = (7,5))

        ax.scatter(
            self.y_pred,
            self.residuals,
            alpha=0.3,
            color="#0F70B6",
            edgecolors="none"
        )

        # zero residual line
        ax.axhline(
            color="#C0392B",
            linewidth=1.2,
            linestyle="--",
            label="Zero residual line"
        )

        self._add_lowess_line(
            ax=ax,
            x=self.y_pred,
            y=self.residuals,
            frac=0.30
        )

        ax.set_xlabel("Fitted Values")
        ax.set_ylabel("Residuals")
        ax.set_title(f"{self.model_name}: Residuals vs Fitted Values")
        ax.legend(frameon=False)

        plt.tight_layout()

        filename = f"{self.safe_model_name}_linearity_residuals_vs_fitted.png"
        self._save_or_show_plot(fig, filename)

        method = "Residuals vs. fitted plot with LOWESS trend"
        result = "visual check required"
        evidence = (
            "Check whether residuals are randomly scattered around zero and whether the LOWESS trend line is approximately flat."
        )
        suggestion = (
            "If a clear curve or systematic pattern appears, consider adding squared terms, interaction terms, transformations, or a more flexible model."
        )

        self._add_summary_row(
            assumption="Linearity",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )

        self._print_check_result(
            assumption="1. Linearity",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )
    
    # Assumption 2: Independence
    def check_independence(self, ordered=False):
        """
        Check independence assumption
        
        If ordered=False:
            independence is assessed based on data design
        If ordered=True:
            The function additionally checks residual autocorrelation using:
                1. Residuals vs observation order plot
                2. Residual lag plot: Residual[t] vs Residual[t+1]
                3. Durbin-Watson statistic
        """
        method = "Design-based assessment"

        # case 1
        if not ordered:
            method = "Design-based assessment"

            if self.independence_note is None:
                result = "User check required"
                evidence = (
                    "No independence note was provided. Independence cannot be "
                    "automatically verified. "
                    "Lag-based plots are not used because observations are not marked as ordered."
                )
            else:
                result = "Verified by source"
                evidence = self.independence_note

            suggestion = (
                "1. DATA SOURCE: Ensure one observation does not influence another.\n"
                "2. FIXES: If violated, use clustered standard errors, mixed models, "
                "time-series methods, or lagged variables."
            )

            self._add_summary_row(
                assumption="Independence",
                method=method,
                result=result,
                evidence=evidence,
                suggestion=suggestion
            )

            self._print_check_result(
                assumption="2. Independence",
                method=method,
                result=result,
                evidence=evidence,
                suggestion=suggestion
            )

            return    
        
        # case 2:
        self._set_plot_style()

        observation_order = np.arange(len(self.residuals))

        # get the values from the first to the second to the last from residuals
        resid_t = self.residuals.iloc[:-1].reset_index(drop=True)
        # t+1 value
        resid_next = self.residuals.iloc[1:].reset_index(drop=True)
            # reset index

        fig, axes = plt.subplot(1,2,figsize=(13,5))

        # plot1: Residuals vs.observation order
        axes[0].scatter(
            observation_order,
            self.residuals,
            alpha=0.30,
            s=18,
            color="#1A5276",
            edgecolors="none"
        )

        axes[0].axhline(
            0,
            color="#C0392B",
            linewidth=1.2,
            linestyle="--"
        )

        axes[0].set_xlabel("Observation Order")
        axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs. Observation Order")

        # plot2: Residual lag plot
        axes[1].scatter(
            resid_t,
            resid_next,
            alpha=0.30,
            s=18,
            color="#1A5276",
            edgecolors="none"
        )

        axes[1].axhline(
            0,
            color="#C0392B",
            linewidth=1.0,
            linestyle="--"
        )

        axes[1].axvline(
            0,
            color="#C0392B",
            linewidth=1.0,
            linestyle="--"
        )

        axes[1].set_xlabel("Residual[t]")
        axes[1].set_ylabel("Residual[t+1]")
        axes[1].set_title("Residual Lag Plot")

        fig.suptitle(
            f"{self.model_name}: Independence Check",
            fontsize=12,
            fontweight="bold"
        )

        plt.tight_layout()

        filename = f"{self.safe_model_name}_independence.png"
        self._save_or_show_plot(fig, filename)

        # Durbin-Watson statistic (values between 0 and 4; center is 2; we want it to be around 2)
        dw_stat = sm.stats.stattools.durbin_watson(self.residuals)
        if 1.5 <= dw_stat <= 2.5:
            result = "PASS"
            evidence = (
                f"Durbin-Watson statistic = {dw_stat:.4f}, which is close to 2. "
                "This suggests no strong residual autocorrelation. "
                "The residual order plot and lag plot should still be visually inspected."
            )
        elif dw_stat < 1.5:
            result = "FAIL"
            evidence = (
                f"Durbin-Watson statistic = {dw_stat:.4f}, which suggests possible positive autocorrelation. In the lag plot, this may appear as an upward pattern."
            )
        else:
            result = "FAIL"
            evidence = (
                f"Durbin-Watson statistic = {dw_stat:.4f}, which suggests possible "
                "negative autocorrelation. In the lag plot, this may appear as a downward pattern."
            )

        method = (
            "Residuals vs observation order plot, residual lag plot, "
            "and Durbin-Watson statistic"
        )

        suggestion = (
            "1. DATA SOURCE: Ensure one observation does not influence another."
            "2. ORDER CHECK: Use ordered=True only when the row order is meaningful, "
            "such as time order or repeated measurement order."
            "3. FIXES: If violated, use clustered standard errors, mixed models, time-series methods, Newey-West standard errors, or lagged variables."
        )

        self._add_summary_row(
            assumption="Independence",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )

        self._print_check_result(
            assumption="2. Independence",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )
    
    # Assumption 3: 
        # notes
    def check_homoscedasticity(self, alpha = 0.05):
        """
        Homoscedasticity means the variance of residuals should be roughly constant across fitted values.

        Visual checks:
            1. Residuals vs fitted plot from check_linearity()
               - Also used to inspect funnel-shaped residual spread.
            2. Scale-location plot
               - Shows whether residual spread changes with fitted values.

        Formal test:
            Breusch-Pagan test.

        Interpretation:
            PASS:
                Breusch-Pagan p-value >= alpha.
                No strong evidence of heteroscedasticity.

            FAIL:
                Breusch-Pagan p-value < alpha.
                Residual variance may not be constant.
        """

        # Scale-Location plot
        sqrt_abs_resid = np.sqrt(np.abs(self.residuals))

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.scatter(
            self.y_pred,
            sqrt_abs_resid,
            alpha=0.30,
            s=18,
            color="#0F70B6",
            edgecolors="none"
        )

        self._add_lowess_line(
            ax=ax,
            x=self.y_pred,
            y=sqrt_abs_resid,
            frac=0.30,
            label="LOWESS trend"
        )

        ax.set_xlabel("Fitted Values")
        ax.set_ylabel("√|Residuals|")
        ax.set_title(f"{self.model_name}: Scale-Location Plot")

        ax.legend(frameon=False)

        plt.tight_layout()

        filename = f"{self.safe_model_name}_homoscedasticity_scale_location.png"
        self._save_or_show_plot(fig, filename)

        # Breusch-Pagan test
        X_bp = sm.add_constant(self.X, has_constant="add")

        bp_stat, bp_pvalue, f_stat, f_pvalue = het_breuschpagan(
            self.residuals,
            X_bp
        )

        if bp_pvalue >= alpha:
            result = "PASS"
            evidence = (
                f"Breusch-Pagan p-value = {bp_pvalue:.4f} >= {alpha}. "
                "There is no strong statistical evidence of heteroscedasticity. "
                "Also inspect the residuals vs fitted plot from the linearity check and the scale-location plot for funnel-shaped patterns."
            )
            suggestion = (
                "No correction is required based on the Breusch-Pagan test. "
                "If the plots still show mild changing spread, consider reporting robust standard errors."
            )
        else:
            result = "FAIL"
            evidence = (
                f"Breusch-Pagan p-value = {bp_pvalue:.4f} < {alpha}. "
                "This suggests heteroscedasticity. "
                "Check whether the residuals vs fitted plot or scale-location plot shows "
                "a funnel-shaped or systematic spread pattern."
            )
            suggestion = (
                "Consider using robust standard errors, weighted least squares, target transformation, or adding missing nonlinear terms."
            )

        method = (
            "Scale-location plot, residuals vs fitted plot from linearity check, and Breusch-Pagan test"
        )

        self._add_summary_row(
            assumption="Homoscedasticity",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )

        self._print_check_result(
            assumption="3. Homoscedasticity",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )
    
    # Assumption 4: Normality of Residuals 
    def check_normality(self, alpha=0.05):
        """
        Check normality of residuals.

        Visual check:
            1. Q-Q plot

        Formal test:
            Shapiro-Wilk test

        Interpretation:
            PASS:
                Shapiro-Wilk p-value >= alpha.
                No strong evidence against normality.

            FAIL:
                Shapiro-Wilk p-value < alpha.
                Residuals significantly deviate from normality.

        Note:
            For large samples, Shapiro-Wilk can be very sensitive.
            Always interpret it together with the Q-Q plot.
        """

        self._set_plot_style()

        # Q-Q plot
        fig, ax = plt.subplots(figsize=(6, 5))

        sm.qqplot(
            self.residuals,
            line="s",
            ax=ax,
            alpha=0.35,
            markerfacecolor="#0F70B6",
            markeredgewidth=0
        )

        ax.set_title(f"{self.model_name}: Q-Q Plot of Residuals")

        plt.tight_layout()

        filename = f"{self.safe_model_name}_normality_qq_plot.png"
        self._save_or_show_plot(fig, filename)


        # Shapiro-Wilk test
        residual_array = np.asarray(self.residuals).ravel()

        # Shapiro-Wilk can be slow/sensitive for very large samples.
        # Use at most 5000 observations.
        if len(residual_array) > 5000:
            np.random.seed(42)
            residual_sample = np.random.choice(
                residual_array,
                size=5000,
                replace=False
            )
            sample_note = "Shapiro-Wilk test used a random sample of 5000 residuals."
        else:
            residual_sample = residual_array
            sample_note = "Shapiro-Wilk test used all residuals."

        sw_stat, sw_pvalue = stats.shapiro(residual_sample)

        if sw_pvalue >= alpha:
            result = "PASS"
            evidence = (
                f"Shapiro-Wilk p-value = {sw_pvalue:.4f} >= {alpha}. "
                "There is no strong statistical evidence against residual normality. "
                f"{sample_note}"
            )
            suggestion = (
                "No correction is required based on the Shapiro-Wilk test. "
                "Still inspect the Q-Q plot for tail deviations."
            )
        else:
            result = "FAIL"
            evidence = (
                f"Shapiro-Wilk p-value = {sw_pvalue:.4f} < {alpha}. "
                "This suggests that residuals deviate from normality. "
                f"{sample_note}"
            )
            suggestion = (
                "Check the Q-Q plot to see whether the deviation is mild or severe. "
                "For large samples, OLS coefficient estimates can still be useful, but inference may require robust standard errors, transformations, "
                "or bootstrap confidence intervals."
            )   
                # bootstrap就是如果就是不normal，仍然有valid的置信区间

        method = "Q-Q plot and Shapiro-Wilk test"

        self._add_summary_row(
            assumption="Normality of Residuals",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )

        self._print_check_result(
            assumption="4. Normality of Residuals",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )
    
    # Assumption 5: Multicollinearity

    def check_multicollinearity(self, vif_warning=5, vif_fail=10, show_corr=True):
        """
        Check multicollinearity among predictors.

        Multicollinearity means predictors are highly correlated with each other.
        It can make coefficient estimates unstable and make p-values unreliable.

        Main diagnostic:
            Variance Inflation Factor (VIF)

        Optional visual check:
            Correlation heatmap

        Interpretation:
            PASS:
                All VIF values < vif_warning.

            WARNING:
                At least one VIF is between vif_warning and vif_fail.

            FAIL:
                At least one VIF >= vif_fail.
        """

        self._set_plot_style()

        # Compute VIF
        X_vif = self.X.copy()

        # Add small protection against infinite / failed VIF due to constant columns
        constant_cols = [
            col for col in X_vif.columns
            if X_vif[col].nunique() <= 1
        ]
        if len(constant_cols) > 0:
            X_vif = X_vif.drop(columns=constant_cols)

        vif_rows = []

        for i, col in enumerate(X_vif.columns):
            try:
                vif_value = variance_inflation_factor(X_vif.values, i)
            except Exception:
                vif_value = np.nan

            vif_rows.append({
                "Feature": col,
                "VIF": vif_value
            })

        vif_table = (
            pd.DataFrame(vif_rows)
            .sort_values("VIF", ascending=False)
            .reset_index(drop=True)
        )

        self.vif_table = vif_table

     
        # Determine result
        max_vif = vif_table["VIF"].replace([np.inf, -np.inf], np.nan).max()
            # if完全线性相关，inf变为nan，这样才能从rest中找出max

        severe_features = vif_table[vif_table["VIF"] >= vif_fail]["Feature"].tolist()
        warning_features = vif_table[
            (vif_table["VIF"] >= vif_warning) &
            (vif_table["VIF"] < vif_fail)
        ]["Feature"].tolist()

        if len(severe_features) > 0:
            result = "FAIL"
            evidence = (
                f"Maximum VIF = {max_vif:.2f}. "
                f"Features with VIF >= {vif_fail}: {severe_features}."
            )
            suggestion = (
                "Severe multicollinearity detected. Consider removing redundant predictors, combining correlated variables, centering variables before creating squared or interaction terms, or using Ridge regression."
            )

        elif len(warning_features) > 0:
            result = "WARNING"
            evidence = (
                f"Maximum VIF = {max_vif:.2f}. "
                f"Features with VIF between {vif_warning} and {vif_fail}: {warning_features}."
            )
            suggestion = (
                "Moderate multicollinearity detected. Monitor coefficient stability. "
                "Consider dropping highly correlated features."
            )

        else:
            result = "PASS"
            evidence = (
                f"Maximum VIF = {max_vif:.2f}. "
                f"All VIF values are below {vif_warning}."
            )
            suggestion = (
                "No major multicollinearity concern based on VIF."
            )

        # Optional correlation heatmap
        if show_corr:
            corr = X_vif.corr()

            fig, ax = plt.subplots(figsize=(9, 7))

            im = ax.imshow(
                corr,
                cmap="coolwarm",
                vmin=-1,
                vmax=1,
                aspect="auto"
            )

            ax.set_xticks(np.arange(len(corr.columns)))
            ax.set_yticks(np.arange(len(corr.columns)))

            ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(corr.columns, fontsize=8)

            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label("Correlation")

            ax.set_title(f"{self.model_name}: Predictor Correlation Heatmap")

            plt.tight_layout()

            filename = f"{self.safe_model_name}_multicollinearity_corr_heatmap.png"
            self._save_or_show_plot(fig, filename)


        # Add summary row
        method = "Variance Inflation Factor (VIF) and predictor correlation heatmap"

        self._add_summary_row(
            assumption="Multicollinearity",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )

        self._print_check_result(
            assumption="5. Multicollinearity",
            method=method,
            result=result,
            evidence=evidence,
            suggestion=suggestion
        )

        print("VIF Table:")
        print(vif_table.round(2).to_string(index=False))
        print()

        return vif_table
    
      
    # Run all assumption checks
    def run_all_checks(
        self,
        ordered=False,
        alpha=0.05,
        show_corr=True,
        save_csv=False,
        csv_filename=None
    ):
        """
        Run all regression assumption checks and return a summary table.

        Parameters
        ordered: bool
            Whether observations have a meaningful order.
            If True, independence check includes residual order plot,
            lag plot, and Durbin-Watson statistic.
            If False, independence is assessed based on data design.

        alpha: float
            Significance level used for Breusch-Pagan and Shapiro-Wilk tests.

        show_corr: bool
            Whether to show predictor correlation heatmap for multicollinearity.

        save_csv: bool
            Whether to save the final summary table as a CSV.

        csv_filename: str or None
            Optional CSV filename.
        """

        # Clear previous summary rows to avoid duplicated rows if run multiple times
        self.summary_rows = []

   
        print(f"Regression Assumption Checks: {self.model_name}\n")
        print()

        self.check_linearity()
        self.check_independence(ordered=ordered)
        self.check_homoscedasticity(alpha=alpha)
        self.check_normality(alpha=alpha)
        self.check_multicollinearity(show_corr=show_corr)

        summary = self.get_summary()

 
        print("Final Assumption Checking Summary\n")


        if save_csv:
            self.save_summary(filename=csv_filename)

        return summary
