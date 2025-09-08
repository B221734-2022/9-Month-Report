#!/usr/bin/env python3
"""
miRPath_4.0 Pipeline: Filter, Enrich, and Plot

A pipeline to filter miRPath_4.0 predictions, perform Fisher's Exact Test for
enrichment analysis, and generate:
1. Violin plot of Log2 Fold Change (screen data) with outliers.
2. Violin plot of Absolute EdU signal (screen data) with outliers.
3. Scatter plot of Prediction Merged FDR vs. Log2 Fold Change (Coloured by Category).
4. Scatter plot of Prediction Merged FDR vs. Absolute EdU signal (Coloured by Category).

Usage:
    python miRPath_4.0_pipeline.py --name <output_name> --predictions <path/to/miRPath_4.0_predictions.csv>
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests

# Configuration
# Hard-coded input and output directories 
SCREEN_CSV = "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Datasets/Renikunta_et_al_proliferation/processed_Renikunta_et_al_cm_proliferation_functional_screen_with_cytotoxic.csv"
BASE_RESULTS_DIR = "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Enrichment-based_tools/Results/miRPath_4.0/Renikunta_et_al_proliferation"
DATASETS_DIR = "/home/ciano/Projects/miRNA_Target_Prediction/Datasets/miRPath_4.0"
EDU_COLUMN = "edu_mean"
CATEGORIES_ORDER = ["pro-proliferative", "anti-proliferative", "neutral", "cytotoxic"]



def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="miRPath_4.0 workflow: filter, enrich, and generate multiple plots"
    )
    parser.add_argument(
        "--name", required=True, help="Base name for outputs and result folder"
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to miRPath_4.0 predictions CSV (must contain 'miRNA Name' and 'Merged FDR')",
    )
    return parser.parse_args()


def filter_predictions(predictions_csv: str, output_name: str):
    """Filters predictions to include only miRNAs present in the screen data."""

    # Load the predictions and screen csv files.
    try:
        df_pred = pd.read_csv(predictions_csv)
        screen_df = pd.read_csv(SCREEN_CSV)
    except FileNotFoundError as e:
        print(f"Error loading file: {e}")
        raise

    # Regex pattern to extract miRNA names in the format:
    # - Starts with 'hsa-' followed by 'mir', 'let', 'miR', or 'Let' 
    # - Followed by alphanumeric characters, hyphens, and optional '-3p' or '-5p' suffixes.
    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"

    if "miRNA Name" not in df_pred.columns:
        raise KeyError(
            f"'miRNA Name' column not found in predictions file: {predictions_csv}"
        )
    if "human_mirnamimics" not in screen_df.columns:
        raise KeyError(
            f"'human_mirnamimics' column not found in screen file: {SCREEN_CSV}"
        )

    # Using the regex pattern defined above, extract the miRNA names from both dataframes.
    # .dropna() is used to remove rows with NaN values in the 'miRNA' column.
    df_pred["miRNA"] = df_pred["miRNA Name"].str.extract(pattern, expand=False)
    df_pred = df_pred.dropna(subset=["miRNA"])

    screen_df["miRNA_screen"] = screen_df["human_mirnamimics"].str.extract(
        pattern, expand=False
    )

    # Make a list of unique miRNAs from the screen data.
    miRNA_list_screen = screen_df["miRNA_screen"].dropna().unique()

    # Ensure the datasets directory exists; create it if it doesn't
    os.makedirs(DATASETS_DIR, exist_ok=True)

    # Filter the predictions dataframe to include only miRNAs present in the screen data.
    df_pred_filtered = df_pred[df_pred["miRNA"].isin(miRNA_list_screen)]

    os.makedirs(DATASETS_DIR, exist_ok=True)
    filtered_path = os.path.join(
        DATASETS_DIR, f"{output_name}_filtered_for_enrichment.csv"
    )
    df_pred_filtered.to_csv(filtered_path, index=False)
    return df_pred_filtered, filtered_path


def run_enrichment(df_filt: pd.DataFrame, output_name: str):
    """Performs Fisher's Exact Test for enrichment of predicted miRNAs in screen categories."""
    try:
        screen_df = pd.read_csv(SCREEN_CSV)
    except FileNotFoundError as e:
        print(f"Error loading screen file: {e}")
        raise

    if (
        "human_mirnamimics" not in screen_df.columns
        or "edu_category" not in screen_df.columns
    ):
        raise KeyError(
            f"Required columns ('human_mirnamimics', 'edu_category') not found in {SCREEN_CSV}"
        )

    # Extract miRNA names and categories from the screen data, renaming the columns for clarity.
    classes = screen_df.loc[:, ["human_mirnamimics", "edu_category"]].rename(
        columns={"human_mirnamimics": "miRNA", "edu_category": "class"}
    )

    # Convert 'edu_category' column to lowercase and set it as a categorical variable
    # with a predefined order based on CATEGORIES_ORDER.
    # CATEGORIES_ORDER is defined at the top of the script under the configuration section.
    classes["class"] = pd.Categorical(
        classes["class"].str.lower(), categories=[c.lower() for c in CATEGORIES_ORDER]
    )

    # Regex pattern to extract miRNA names in the format:
    # - Starts with 'hsa-' followed by 'mir', 'let', 'miR', or 'Let' (case-insensitive).
    # - Followed by alphanumeric characters, hyphens, and optional '-3p' or '-5p' suffixes.
    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"

    # Extract miRNA names from the screen data using the regex pattern.
    classes["miRNA"] = classes["miRNA"].str.extract(pattern, expand=False)
    classes = classes.dropna(subset=["miRNA", "class"])

    universe = set(classes["miRNA"].unique())
    predicted_set = set(df_filt["miRNA"].unique())

    if not universe:
        
        print(
            "Warning: No valid miRNAs found in the screen data universe for enrichment analysis."
        )
        return pd.DataFrame()

    total = len(universe)
    pred_total = len(predicted_set)

    results = []
    for cls_name in [c.lower() for c in CATEGORIES_ORDER]:
        cls_set = set(classes.loc[classes["class"] == cls_name, "miRNA"])
        K = len(cls_set)
        k = len(cls_set & predicted_set)
        a = k
        b = K - k
        c = pred_total - k
        d = total - K - c

        if a >= 0 and b >= 0 and c >= 0 and d >= 0:
            if (
                (a + b + c + d) > 0
                and (a + c) > 0
                and (b + d) > 0
                and (a + b) > 0
                and (c + d) > 0
            ):
                try:
                    odds, p_val = fisher_exact([[a, b], [c, d]], alternative="greater")
                    results.append((cls_name, K, k, odds, p_val))
                except ValueError as e:
                    
                    print(
                        f"Warning: Fisher test failed for class '{cls_name}' with table [[{a}, {b}], [{c}, {d}]]. Error: {e}"
                    )
                    results.append((cls_name, K, k, np.nan, np.nan))
            else:
                results.append((cls_name, K, k, np.nan, np.nan))
        else:
            
            # print(f"Warning: Skipping Fisher test for class '{cls_name}' due to invalid contingency table values: [[{a}, {b}], [{c}, {d}]]")
            results.append(
                (cls_name, K, k, np.nan, np.nan)
            )  # Silently append if invalid

    if not results:
        print("No enrichment results generated.") 
        return pd.DataFrame()

    out = pd.DataFrame(
        results, columns=["class", "K_total", "k_in_predicted", "odds_ratio", "p_value"]
    )

    valid_p = out["p_value"].notna()
    out["p_fdr_bh"] = 1.0 
    out["signif_fdr"] = False  

    if valid_p.any():
        pvals_to_correct = out.loc[valid_p, "p_value"].clip(0, 1)
        if not pvals_to_correct.empty:
            rej, p_fdr, _, _ = multipletests(
                pvals_to_correct, alpha=0.05, method="fdr_bh"
            )
            out.loc[valid_p, "p_fdr_bh"] = p_fdr
            out.loc[valid_p, "signif_fdr"] = rej

    
    out["signif_fdr"] = (
        out["signif_fdr"].fillna(False).infer_objects(copy=False).astype(bool)
    )

    out = out.sort_values("p_fdr_bh")

    result_dir = os.path.join(BASE_RESULTS_DIR, output_name)
    os.makedirs(result_dir, exist_ok=True)
    enrich_path = os.path.join(result_dir, f"{output_name}_enrichment.csv")
    out.to_csv(enrich_path, index=False)

    return out


def make_dataframe(screen_csv: str, filtered_pred_csv: str):
    """Prepares DataFrame for Log2FC violin plot."""
    try:
        df = pd.read_csv(screen_csv)
        df_pred_filt = pd.read_csv(filtered_pred_csv)
    except FileNotFoundError as e:
        print(f"Error loading file: {e}")
        raise

    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"
    if "human_mirnamimics" not in df.columns:
        raise KeyError(
            f"'human_mirnamimics' column not found in screen file: {screen_csv}"
        )
    df["miRNA"] = df["human_mirnamimics"].str.extract(pattern, expand=False)
    df = df.dropna(subset=["miRNA"])

    if EDU_COLUMN not in df.columns:
        raise KeyError(f"Missing column '{EDU_COLUMN}' in screen file: {screen_csv}")

    df[EDU_COLUMN] = pd.to_numeric(df[EDU_COLUMN], errors="coerce")
    df = df.dropna(subset=[EDU_COLUMN])

    pos_vals = df.loc[df[EDU_COLUMN] > 0, EDU_COLUMN]
    eps = 0.5 * pos_vals.min() if not pos_vals.empty else 1e-9
    median_val = df[EDU_COLUMN].median()

    if (denominator := median_val + eps) > 0:
        numerator = df[EDU_COLUMN] + eps
        df["log2_fc"] = np.log2(numerator.clip(lower=eps) / denominator)
    else:
     
        print(
            f"Warning: Median value ({median_val}) + epsilon ({eps}) is not positive. Cannot calculate log2_fc reliably."
        )
        df["log2_fc"] = np.nan

    df = df.dropna(subset=["log2_fc"])

    predicted_miRNAs = set(df_pred_filt["miRNA"].unique())
    is_pred = df["miRNA"].isin(predicted_miRNAs)

    n_pred = is_pred.sum()
    n_non = (~is_pred).sum()
    group_pred = f"Predicted\n(n={n_pred})"
    group_non = f"Not predicted\n(n={n_non})"
    df["group"] = np.where(is_pred, group_pred, group_non)
    group_order = [group_pred, group_non]

    df_plot = df[["miRNA", "log2_fc", "group"]].copy()
    return df_plot, group_order


def make_dataframe_absolute(screen_csv: str, filtered_pred_csv: str, edu_col: str):
    """Prepares DataFrame for Absolute EdU violin plot."""
    try:
        df = pd.read_csv(screen_csv)
        df_pred_filt = pd.read_csv(filtered_pred_csv)
    except FileNotFoundError as e:
        print(f"Error loading file: {e}")
        raise

    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"
    if "human_mirnamimics" not in df.columns:
        raise KeyError(
            f"'human_mirnamimics' column not found in screen file: {screen_csv}"
        )
    df["miRNA"] = df["human_mirnamimics"].str.extract(pattern, expand=False)
    df = df.dropna(subset=["miRNA"])

    if edu_col not in df.columns:
        raise KeyError(f"Missing column '{edu_col}' in screen file: {screen_csv}")

    df[edu_col] = pd.to_numeric(df[edu_col], errors="coerce")
    df = df.rename(columns={edu_col: "absolute_value"})
    df = df.dropna(subset=["absolute_value"])

    predicted_miRNAs = set(df_pred_filt["miRNA"].unique())
    is_pred = df["miRNA"].isin(predicted_miRNAs)

    n_pred = is_pred.sum()
    n_non = (~is_pred).sum()
    group_pred = f"Predicted\n(n={n_pred})"
    group_non = f"Not predicted\n(n={n_non})"
    df["group"] = np.where(is_pred, group_pred, group_non)
    group_order = [group_pred, group_non]

    df_plot = df[["miRNA", "absolute_value", "group"]].copy()
    return df_plot, group_order


def _plot_violin_generic(
    df_plot: pd.DataFrame,
    y_column: str,
    group_order: list,
    output_path: str,
    title_suffix: str,
    y_label: str,
    palette_name: str,
):
    """Generic function to create styled violin plots with outliers and stats."""
    sns.set_style("ticks")
    sns.set_context("notebook", font_scale=1.2)
    plt.figure(figsize=(7, 7))

    df_plot[y_column] = pd.to_numeric(df_plot[y_column], errors="coerce")
    df_plot_valid = df_plot.dropna(subset=[y_column])

    if df_plot_valid.empty:
     
        plt.close()
        return

    outlier_dfs = []
    for group in group_order:
        group_data = df_plot_valid.loc[df_plot_valid["group"] == group, y_column]
        if not group_data.empty:
            Q1 = group_data.quantile(0.25)
            Q3 = group_data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR if IQR > 0 else Q1
            upper_bound = Q3 + 1.5 * IQR if IQR > 0 else Q3
            is_outlier_group = (group_data < lower_bound) | (group_data > upper_bound)
            outliers_indices = group_data[is_outlier_group].index
            if not outliers_indices.empty:
                outlier_dfs.append(df_plot.loc[outliers_indices])

    df_outliers = (
        pd.concat(outlier_dfs) if outlier_dfs else pd.DataFrame(columns=df_plot.columns)
    )

    ax = sns.violinplot(
        x="group",
        y=y_column,
        data=df_plot_valid,
        order=group_order,
        hue="group",
        palette=palette_name,
        legend=False,
        inner="box",
        linewidth=1.5,
        cut=0,
        density_norm="width",
        width=0.8,
    )

    if not df_outliers.empty:
        df_outliers[y_column] = pd.to_numeric(df_outliers[y_column], errors="coerce")
        df_outliers_valid = df_outliers.dropna(subset=[y_column])
        if not df_outliers_valid.empty:
            sns.stripplot(
                x="group",
                y=y_column,
                data=df_outliers_valid,
                order=group_order,
                color="black",
                size=4,
                jitter=True,
                ax=ax,
                legend=False,
            )

    data1 = df_plot_valid.loc[df_plot_valid["group"] == group_order[0], y_column]
    data2 = df_plot_valid.loc[df_plot_valid["group"] == group_order[1], y_column]

    if len(data1) > 1 and len(data2) > 1:
        try:
            stat, pval = mannwhitneyu(data1, data2, alternative="two-sided")
            y_values = df_plot_valid[y_column]
            y_max = y_values.max()
            y_min = y_values.min()
            y_range = (
                y_max - y_min if y_max > y_min else abs(y_max) if y_max != 0 else 1
            )
            annotation_y = y_max + y_range * 0.05
            bar_height = max(y_range * 0.02, 0.02 * abs(y_max) if y_max != 0 else 0.02)
            ax.plot(
                [0, 0, 1, 1],
                [
                    annotation_y,
                    annotation_y + bar_height,
                    annotation_y + bar_height,
                    annotation_y,
                ],
                lw=1.5,
                c="k",
            )
            ax.text(
                0.5,
                annotation_y + bar_height * 1.5,
                f"p = {pval:.2e}",
                ha="center",
                va="bottom",
                fontsize=11,
            )
        except ValueError as e:
            print(
                f"Warning: Mann-Whitney U test failed for {title_suffix}. Error: {e}"
            )  
 


    ax.set_title(
        f"Predicted vs Non-predicted miRNAs:\nEffect on CM Proliferation ({title_suffix})",
        fontsize=14,
        weight="bold",
        pad=20,
    )
    ax.set_ylabel(y_label)
    ax.set_xlabel("")

    ax.set_xticks(range(len(group_order)))
    ax.set_xticklabels(group_order, rotation=0, ha="center")
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()



def plot_violin(df_plot: pd.DataFrame, group_order: list, output_path: str):
    """Generates violin plot for Log2 Fold Change."""
    _plot_violin_generic(
        df_plot,
        "log2_fc",
        group_order,
        output_path,
        "Log2 FC",
        r"$\log_2$ Fold Change in EdU Signal ($\epsilon$-adjusted)",
        "Pastel1",
    )


def plot_violin_absolute(df_plot: pd.DataFrame, group_order: list, output_path: str):
    """Generates violin plot for Absolute EdU Signal."""
    _plot_violin_generic(
        df_plot,
        "absolute_value",
        group_order,
        output_path,
        "Absolute EdU",
        "Absolute EdU Signal",
        "Pastel2",
    )


def prepare_fdr_vs_effect_data(
    screen_csv_path: str, raw_predictions_csv_path: str, edu_column_name: str
):
    """
    Prepares merged DataFrame for plotting miRNA prediction FDR against screen effects.
    Includes miRNA name and functional category. Calculates -log10(FDR).
    """
    try:
        df_screen = pd.read_csv(screen_csv_path)
        df_pred_raw = pd.read_csv(raw_predictions_csv_path)
    except FileNotFoundError as e:
        print(f"Error loading file: {e}")
        raise

    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"

    if "human_mirnamimics" not in df_screen.columns:
        raise KeyError(
            f"'human_mirnamimics' column not found in screen file: {screen_csv_path}"
        )
    df_screen["miRNA_mimic"] = df_screen["human_mirnamimics"]
    df_screen["miRNA"] = df_screen["human_mirnamimics"].str.extract(
        pattern, expand=False
    )
    df_screen = df_screen.dropna(subset=["miRNA"])

    if edu_column_name not in df_screen.columns:
        raise KeyError(
            f"Missing column '{edu_column_name}' in screen file: {screen_csv_path}"
        )
    if "edu_category" not in df_screen.columns:
        raise KeyError(
            f"Missing column 'edu_category' in screen file: {screen_csv_path}"
        )

    df_screen[edu_column_name] = pd.to_numeric(
        df_screen[edu_column_name], errors="coerce"
    )
    df_screen["edu_category"] = df_screen["edu_category"].astype(str).str.lower()
    df_screen = df_screen.dropna(subset=[edu_column_name])
    df_screen["absolute_value"] = df_screen[edu_column_name]

    pos_vals = df_screen.loc[df_screen[edu_column_name] > 0, edu_column_name]
    eps = 0.5 * pos_vals.min() if not pos_vals.empty else 1e-9
    median_val = df_screen[edu_column_name].median()

    if (denominator := median_val + eps) > 0:
        numerator = df_screen[edu_column_name] + eps
        df_screen["log2_fc"] = np.log2(numerator.clip(lower=eps) / denominator)
    else:
        df_screen["log2_fc"] = np.nan

    df_screen_processed = df_screen[
        ["miRNA", "log2_fc", "absolute_value", "edu_category"]
    ].copy()
    df_screen_processed = df_screen_processed.dropna(
        subset=["log2_fc", "absolute_value"], how="all"
    )

    if "miRNA Name" not in df_pred_raw.columns:
        raise KeyError(
            f"'miRNA Name' column not found in predictions file: {raw_predictions_csv_path}"
        )


    fdr_col_name = None
    if "Merged FDR" in df_pred_raw.columns:
        fdr_col_name = "Merged FDR"
    elif "FDR" in df_pred_raw.columns:
        fdr_col_name = "FDR"
    else:
        raise KeyError(
            f"Neither 'Merged FDR' nor 'FDR' column found in predictions file: {raw_predictions_csv_path}"
        )


    df_pred_raw["miRNA"] = df_pred_raw["miRNA Name"].str.extract(pattern, expand=False)
    df_pred_raw = df_pred_raw.dropna(subset=["miRNA"])

    df_pred_fdr = df_pred_raw[["miRNA", fdr_col_name]].copy()

    df_pred_fdr = df_pred_fdr.rename(columns={fdr_col_name: "Merged FDR"})

    df_pred_fdr["Merged FDR"] = pd.to_numeric(
        df_pred_fdr["Merged FDR"], errors="coerce"
    )
    df_pred_fdr = df_pred_fdr.dropna(subset=["Merged FDR"])
    df_pred_fdr = df_pred_fdr.sort_values("Merged FDR").drop_duplicates(
        "miRNA", keep="first"
    )

    df_merged = pd.merge(df_screen_processed, df_pred_fdr, on="miRNA", how="left")
    df_merged["was_predicted"] = df_merged["Merged FDR"].notna()
    df_merged["Merged FDR"] = df_merged["Merged FDR"].fillna(1.0)

    min_fdr = df_merged.loc[df_merged["Merged FDR"] > 0, "Merged FDR"].min()
    epsilon_log = (min_fdr / 2) if (pd.notna(min_fdr) and min_fdr > 0) else 1e-300
    df_merged["neg_log10_fdr"] = -np.log10(
        df_merged["Merged FDR"].clip(lower=epsilon_log)
    )
    df_merged["neg_log10_fdr"] = df_merged["neg_log10_fdr"].replace(-0.0, 0.0)

    df_merged = df_merged.dropna(subset=["neg_log10_fdr", "edu_category"], how="any")
    df_merged = df_merged[df_merged["miRNA"].notna()]

    df_merged["edu_category"] = pd.Categorical(
        df_merged["edu_category"],
        categories=[
            c.lower() for c in CATEGORIES_ORDER
        ],  
        ordered=True,
    )
    df_merged = df_merged.dropna(subset=["edu_category"])

    return df_merged


def plot_fdr_vs_effect_scatter(
    df_merged: pd.DataFrame, output_name: str, results_dir: str
):
    """
    Generates scatter plots using -log10(FDR) transformation, colored by functional category.
    1. log2 Fold Change (Y) vs. -log10(FDR) (X) - Custom Colors, NO Labels.
    2. Absolute EdU Value (Y) vs. -log10(FDR) (X) - Custom Colors, NO Labels.
    """
    if df_merged.empty:

        return

    sns.set_style("whitegrid")
    point_alpha = 0.7
    point_size = 25
    legend_title = "Functional Category"
    palette = {  # Custom bright palette
        "pro-proliferative": "green",
        "anti-proliferative": "red",
        "neutral": "blue",
        "cytotoxic": "gold",
    }
    hue_order = [c.lower() for c in CATEGORIES_ORDER]

    fdr_threshold = 0.05
    min_fdr_plot = df_merged.loc[df_merged["Merged FDR"] > 0, "Merged FDR"].min()
    epsilon_plot = (
        (min_fdr_plot / 2) if (pd.notna(min_fdr_plot) and min_fdr_plot > 0) else 1e-300
    )
    neg_log10_fdr_threshold = -np.log10(max(fdr_threshold, epsilon_plot))

    # --- Plot 1: log2 Fold Change (Y) vs. -log10(FDR) (X) ---
    plt.figure(figsize=(10, 7))
    df_plot1 = df_merged.dropna(subset=["neg_log10_fdr", "log2_fc", "edu_category"])
    if not df_plot1.empty:
        ax1 = sns.scatterplot(
            data=df_plot1,
            x="neg_log10_fdr",
            y="log2_fc",
            hue="edu_category",
            hue_order=hue_order,
            palette=palette,
            alpha=point_alpha,
            s=point_size,
            linewidth=0,
        )
        handles, labels = ax1.get_legend_handles_labels()
        capitalized_labels = [label.replace("-", " ").capitalize() for label in labels]
        ax1.legend(handles=handles, labels=capitalized_labels, title=legend_title)
        ax1.axvline(neg_log10_fdr_threshold, ls="--", color="darkgrey", alpha=0.8)
        text_x_pos = (
            neg_log10_fdr_threshold * 1.05 if neg_log10_fdr_threshold > 0 else 0.1
        )
        ax1.text(
            text_x_pos,
            ax1.get_ylim()[1] * 0.95,
            f"FDR={fdr_threshold}",
            color="darkgrey",
            ha="left",
            va="top",
            fontsize=10,
        )
        plt.title("Log2 Fold Change vs. Prediction Significance", fontsize=14, pad=15)
        plt.xlabel(r"$-\log_{10}(\text{Merged FDR})$")
        plt.ylabel(r"$\log_2$ Fold Change in EdU Signal ($\epsilon$-adjusted)")
        plt.tight_layout()
        plot1_path = os.path.join(
            results_dir, f"{output_name}_scatter_log2fc_vs_neglog10fdr_colored.png"
        )
        plt.savefig(plot1_path, dpi=300, bbox_inches="tight")

    plt.close()  

    # --- Plot 2: Absolute EdU Value (Y) vs. -log10(FDR) (X) ---
    plt.figure(figsize=(10, 7))
    df_plot2 = df_merged.dropna(
        subset=["neg_log10_fdr", "absolute_value", "edu_category"]
    )
    if not df_plot2.empty:
        ax2 = sns.scatterplot(
            data=df_plot2,
            x="neg_log10_fdr",
            y="absolute_value",
            hue="edu_category",
            hue_order=hue_order,
            palette=palette,
            alpha=point_alpha,
            s=point_size,
            linewidth=0,
        )
        handles, labels = ax2.get_legend_handles_labels()
        capitalized_labels = [label.replace("-", " ").capitalize() for label in labels]
        ax2.legend(handles=handles, labels=capitalized_labels, title=legend_title)
        ax2.axvline(neg_log10_fdr_threshold, ls="--", color="darkgrey", alpha=0.8)
        text_x_pos = (
            neg_log10_fdr_threshold * 1.05 if neg_log10_fdr_threshold > 0 else 0.1
        )
        ax2.text(
            text_x_pos,
            ax2.get_ylim()[1] * 0.95,
            f"FDR={fdr_threshold}",
            color="darkgrey",
            ha="left",
            va="top",
            fontsize=10,
        )
        plt.title(
            "Absolute EdU Signal vs. Prediction Significance", fontsize=14, pad=15
        )
        plt.xlabel(r"$-\log_{10}(\text{Merged FDR})$")
        plt.ylabel("Absolute EdU Signal")
        plt.tight_layout()
        plot2_path = os.path.join(
            results_dir, f"{output_name}_scatter_absolute_vs_neglog10fdr_colored.png"
        )
        plt.savefig(plot2_path, dpi=300, bbox_inches="tight")

    plt.close() 


def main():
    """Main execution flow of the pipeline."""
    args = parse_args()

    result_dir = os.path.join(BASE_RESULTS_DIR, args.name)


    script_name = os.path.basename(__file__) 
    print(f"Running pipeline: {script_name} for '{args.name}'...")

    os.makedirs(result_dir, exist_ok=True)

    # --- Filtering ---
    try:
        df_filt_enrich, filtered_pred_path_enrich = filter_predictions(
            args.predictions, args.name
        )
    except (FileNotFoundError, KeyError) as e:
        print(f"\nError during prediction filtering: {e}")
        print("Pipeline aborted.")
        return

    # --- Enrichment ---
    if not df_filt_enrich.empty:
        try:
            enrichment_results = run_enrichment(df_filt_enrich, args.name)
            # Optional: Check if results are empty and print a concise message if needed
            # if enrichment_results.empty:
            #      print("  - Enrichment analysis completed but produced no results.")
        except (FileNotFoundError, KeyError) as e:
            print(f"\nError during enrichment analysis: {e}")  # Keep errors visible
        except Exception as e:
            print(f"\nAn unexpected error occurred during enrichment: {e}")

    # --- Violin Plots ---
    try:
        df_plot_log2, group_order_log2 = make_dataframe(
            SCREEN_CSV, filtered_pred_path_enrich
        )
        if not df_plot_log2.empty:
            plot_log2_path = os.path.join(
                result_dir, f"{args.name}_violin_log2fc_outliers.png"
            )
            plot_violin(df_plot_log2, group_order_log2, plot_log2_path)
 
    except (FileNotFoundError, KeyError) as e:
        print(
            f"\nError preparing data for Log2 FC violin plot: {e}"
        ) 
    except Exception as e:
        print(f"\nAn unexpected error occurred generating Log2 FC violin plot: {e}")

    try:
        df_plot_abs, group_order_abs = make_dataframe_absolute(
            SCREEN_CSV, filtered_pred_path_enrich, EDU_COLUMN
        )
        if not df_plot_abs.empty:
            plot_abs_path = os.path.join(
                result_dir, f"{args.name}_violin_absolute_outliers.png"
            )
            plot_violin_absolute(df_plot_abs, group_order_abs, plot_abs_path)
        # else: print("Skipping Absolute Value violin plot: No data after processing.") # Reduced print
    except (FileNotFoundError, KeyError) as e:
        print(
            f"\nError preparing data for Absolute Value violin plot: {e}"
        ) 
    except Exception as e:
        print(
            f"\nAn unexpected error occurred generating Absolute Value violin plot: {e}"
        )

    # --- Scatter Plots ---
    try:
        df_scatter_data = prepare_fdr_vs_effect_data(
            SCREEN_CSV, args.predictions, EDU_COLUMN
        )
        if not df_scatter_data.empty and "edu_category" in df_scatter_data.columns:
            if df_scatter_data["edu_category"].notna().any():
                plot_fdr_vs_effect_scatter(df_scatter_data, args.name, result_dir)

    except (FileNotFoundError, KeyError) as e:
        print(
            f"\nError preparing or plotting data for FDR vs Effect scatter plots: {e}"
        ) 
    except Exception as e:
        print(
            f"\nAn unexpected error occurred generating FDR vs Effect scatter plots: {e}"
        )

  
    print(f"Pipeline finished.")
    print(f"Results saved in: {result_dir}")

    os.chdir(DATASETS_DIR)
    os.system("rm -fr *filtered*")


if __name__ == "__main__":
    main()
