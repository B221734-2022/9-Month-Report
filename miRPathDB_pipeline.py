#!/usr/bin/env python3
"""
miRPathDB Pipeline (Modified for New vSMC Dataset): Filter, Enrich, and Plot

A pipeline to filter miRPathDB predictions by evidence type (intersection/union),
perform Fisher's Exact Test for enrichment analysis, and generate:
1. Violin plots of Log Fold Change (screen data) with outliers.
2. Violin plots of Absolute EdU signal (screen data) with outliers.
3. Scatter plots of Prediction P-value vs. Log Fold Change.
4. Scatter plots of Prediction P-value vs. Absolute EdU signal.

Usage:
    python <script_name.py> --name <output_name> --predictions <path/to/miRPathDB_predictions.csv>


"""

import argparse
import os
import warnings

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend BEFORE importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.multitest import multipletests


SCREEN_CSV = "/home/ciano/Projects/miRNA_Target_Prediction/Datasets/vSMC_proliferation_dataset/vSMC_proliferation.csv"
MIARNA_ID_COLUMN_IN_SCREEN_DATA = "miRNA"

LOG_FC_COLUMN_NEW = "Log_FoldChange_%_EdU+_Cells_vs_miRControl"
CATEGORY_COLUMN_NEW = "Category"
ABSOLUTE_EDU_COLUMN_NEW = "Percentage_EdU+_Cells"

BASE_RESULTS_DIR = (
    "/home/ciano/Projects/miRNA_Target_Prediction/Results/miRPathDB/vSMC_proliferation"
)
DATASETS_DIR = "/home/ciano/Projects/miRNA_Target_Prediction/Datasets/miRPathDB"

CATEGORIES_ORDER = ["pro-proliferative", "anti-proliferative", "neutral", "toxic"]

SIGNIFICANCE_COLUMN_PRED = "P-value"
PREDICTION_MIRNA_COLUMN_PRED = "miRNA"



def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="miRPathDB workflow (vSMC dataset): filter, enrich, and generate plots"
    )
    parser.add_argument(
        "--name", required=True, help="Base name for outputs and result folder"
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help=f"Path to miRPathDB predictions CSV (must contain '{PREDICTION_MIRNA_COLUMN_PRED}' and '{SIGNIFICANCE_COLUMN_PRED}')",
    )
    return parser.parse_args()


def filter_predictions(predictions_csv: str, output_name: str, evidence_type: str):
    """Filters miRPathDB predictions for a specific evidence type and presence in the screen."""
    try:
        df_pred = pd.read_csv(predictions_csv)
        screen_df = pd.read_csv(SCREEN_CSV)
    except FileNotFoundError as e:
        print(f"Error loading file: {e}")
        raise

    if "Evidence" not in df_pred.columns:
        raise KeyError(
            f"Required column 'Evidence' not found in predictions: {predictions_csv}"
        )
    df_filt = df_pred[df_pred["Evidence"] == evidence_type].copy()

    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"

    screen_df["miRNA_screen_extracted"] = (
        screen_df[MIARNA_ID_COLUMN_IN_SCREEN_DATA]
        .astype(str)
        .str.extract(pattern, expand=False)
    )
    screen_df = screen_df.dropna(subset=["miRNA_screen_extracted"])
    miRNA_list_screen = screen_df["miRNA_screen_extracted"].unique()

    df_filt.loc[:, PREDICTION_MIRNA_COLUMN_PRED] = (
        df_filt[PREDICTION_MIRNA_COLUMN_PRED]
        .astype(str)
        .str.extract(pattern, expand=False)
    )
    df_filt = df_filt.dropna(subset=[PREDICTION_MIRNA_COLUMN_PRED])

    df_filt_screen = df_filt[
        df_filt[PREDICTION_MIRNA_COLUMN_PRED].isin(miRNA_list_screen)
    ]

    os.makedirs(DATASETS_DIR, exist_ok=True)
    evidence_filename_str = (
        evidence_type.replace(" ", "_").replace("(", "").replace(")", "")
    )
    filtered_path = os.path.join(
        DATASETS_DIR,
        f"{output_name}_miRPathDB_filtered_{evidence_filename_str}.csv",
    )
    df_filt_screen.to_csv(filtered_path, index=False)
    return df_filt_screen, filtered_path


def run_enrichment(
    df_filt_pred: pd.DataFrame, output_name: str, results_dir: str, evidence_type: str
):
    """Performs Fisher's Exact Test for a given evidence type."""
    try:
        screen_df = pd.read_csv(SCREEN_CSV)
    except FileNotFoundError as e:
        print(f"Error loading screen file for enrichment: {e}")
        raise

    classes = screen_df[[MIARNA_ID_COLUMN_IN_SCREEN_DATA, CATEGORY_COLUMN_NEW]].rename(
        columns={
            MIARNA_ID_COLUMN_IN_SCREEN_DATA: "miRNA_orig_screen",
            CATEGORY_COLUMN_NEW: "class",
        }
    )
    classes["class"] = pd.Categorical(
        classes["class"].astype(str).str.lower(),
        categories=[c.lower() for c in CATEGORIES_ORDER],
    )
    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"
    classes["miRNA"] = (
        classes["miRNA_orig_screen"].astype(str).str.extract(pattern, expand=False)
    )
    classes = classes.dropna(subset=["miRNA", "class"])

    universe = set(classes["miRNA"].unique())
    predicted_set = set(df_filt_pred[PREDICTION_MIRNA_COLUMN_PRED].unique())

    if not universe or not predicted_set:
        print(
            f"Warning: Cannot run enrichment for '{evidence_type}' due to empty miRNA set."
        )
        return pd.DataFrame()

    results = []
    total, pred_total = len(universe), len(predicted_set)
    for cls_name in [c.lower() for c in CATEGORIES_ORDER]:
        cls_set = set(classes.loc[classes["class"] == cls_name, "miRNA"])
        K, k = len(cls_set), len(cls_set & predicted_set)
        a, b = k, K - k
        c, d = pred_total - k, total - K - (pred_total - k)
        if all(val >= 0 for val in [a, b, c, d]) and (a + b + c + d) > 0:
            try:
                _, p_val = fisher_exact([[a, b], [c, d]], alternative="greater")
                results.append((cls_name, K, k, p_val))
            except ValueError:
                results.append((cls_name, K, k, np.nan))
        else:
            results.append((cls_name, K, k, np.nan))

    out_df = pd.DataFrame(
        results, columns=["class", "K_total", "k_in_predicted", "p_value"]
    )
    valid_p = out_df["p_value"].notna()
    if valid_p.any():
        pvals_to_correct = out_df.loc[valid_p, "p_value"]
        rej, p_fdr, _, _ = multipletests(pvals_to_correct, alpha=0.05, method="fdr_bh")
        out_df.loc[valid_p, "p_fdr_bh"] = p_fdr
        out_df.loc[valid_p, "signif_fdr"] = rej
    out_df["p_fdr_bh"] = out_df["p_fdr_bh"].fillna(1.0)
    out_df["signif_fdr"] = (
        out_df["signif_fdr"].fillna(False).infer_objects(copy=False).astype(bool)
    )
    out_df = out_df.sort_values("p_fdr_bh")

    evidence_filename_str = (
        evidence_type.replace(" ", "_").replace("(", "").replace(")", "")
    )
    enrich_path = os.path.join(
        results_dir, f"{output_name}_enrichment_{evidence_filename_str}.csv"
    )
    out_df.to_csv(enrich_path, index=False)
    return out_df


def make_dataframe_violin(
    screen_csv_path: str, filtered_pred_csv_path: str, value_col: str, new_col_name: str
):
    """Generic function to prepare DataFrame for violin plots."""
    df_screen = pd.read_csv(screen_csv_path)
    df_pred_filt = pd.read_csv(filtered_pred_csv_path)
    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"
    df_screen["miRNA"] = (
        df_screen[MIARNA_ID_COLUMN_IN_SCREEN_DATA]
        .astype(str)
        .str.extract(pattern, expand=False)
    )
    df_screen[new_col_name] = pd.to_numeric(df_screen[value_col], errors="coerce")
    df_screen = df_screen.dropna(subset=["miRNA", new_col_name])

    predicted_miRNAs_set = set(df_pred_filt[PREDICTION_MIRNA_COLUMN_PRED].unique())
    is_pred = df_screen["miRNA"].isin(predicted_miRNAs_set)
    n_pred, n_non = is_pred.sum(), (~is_pred).sum()
    df_screen["group"] = np.where(
        is_pred, f"Predicted\n(n={n_pred})", f"Not Predicted\n(n={n_non})"
    )
    group_order_list = [f"Predicted\n(n={n_pred})", f"Not Predicted\n(n={n_non})"]
    return df_screen[["miRNA", new_col_name, "group"]], group_order_list


def _plot_violin_generic(
    df_plot: pd.DataFrame,
    y_col: str,
    grp_order: list,
    out_path: str,
    title_sfx: str,
    y_lbl: str,
    pal_name: str,
    evidence_type: str,
):
    """Generic function for violin plots with outliers and stats."""
    plt.figure(figsize=(7, 7))
    sns.set_style("ticks")

    # Ensure y-column is numeric and handle any NaNs created by coercion
    df_plot[y_col] = pd.to_numeric(df_plot[y_col], errors="coerce")
    df_plot_valid = df_plot.dropna(subset=[y_col])

    if df_plot_valid.empty:
        print(f"Warning: No valid data to plot for {title_sfx}. Skipping plot.")
        plt.close()
        return

    # --- Outlier Detection Logic ---
    outlier_dfs = []
    for group in grp_order:
        group_data = df_plot_valid.loc[df_plot_valid["group"] == group, y_col]
        if not group_data.empty:
            Q1 = group_data.quantile(0.25)
            Q3 = group_data.quantile(0.75)
            IQR = Q3 - Q1
            # Define bounds for outliers
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            # Identify outliers
            is_outlier_group = (group_data < lower_bound) | (group_data > upper_bound)
            outliers_indices = group_data[is_outlier_group].index
            if not outliers_indices.empty:
                outlier_dfs.append(df_plot.loc[outliers_indices])

    # Concatenate all outliers into a single DataFrame
    df_outliers = (
        pd.concat(outlier_dfs) if outlier_dfs else pd.DataFrame(columns=df_plot.columns)
    )

    # --- Plotting ---
    ax_plot = sns.violinplot(
        x="group",
        y=y_col,
        data=df_plot_valid,  # Use the NaN-free dataframe for plotting
        order=grp_order,
        hue="group",
        palette=pal_name,
        legend=False,
        inner="box",
        cut=0,
    )

    # Plot outliers if any exist
    if not df_outliers.empty:
        sns.stripplot(
            x="group",
            y=y_col,
            data=df_outliers,
            order=grp_order,
            color="black",  
            size=4,
            jitter=True,
            ax=ax_plot,
            legend=False,
        )

    evidence_title_str = (
        evidence_type.replace("predicted", "").replace("()", "").strip().capitalize()
    )
    ax_plot.set_title(
        f"Predicted ({evidence_title_str}) vs Non-predicted miRNAs:\nEffect on Proliferation ({title_sfx})",
        fontsize=14,
        weight="bold",
        pad=20,
    )
    ax_plot.set_ylabel(y_lbl)
    ax_plot.set_xlabel("")
    ax_plot.set_xticks(range(len(grp_order)))
    ax_plot.set_xticklabels(grp_order)
    sns.despine()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_violin(
    df_plot: pd.DataFrame,
    group_order: list,
    output_path: str,
    plot_type: str,
    evidence_type: str,
):
    """Dispatches to the correct violin plot generic function."""
    if plot_type == "logfc":
        _plot_violin_generic(
            df_plot,
            "value",
            group_order,
            output_path,
            "Log2 Fold Change",
            "Log2 Fold Change",
            "Pastel1",
            evidence_type,
        )
    elif plot_type == "absolute":
        _plot_violin_generic(
            df_plot,
            "value",
            group_order,
            output_path,
            "Absolute EdU",
            ABSOLUTE_EDU_COLUMN_NEW.replace("_", " "),
            "Pastel2",
            evidence_type,
        )


def prepare_pval_vs_effect_data(
    screen_csv_path: str, raw_predictions_csv_path: str, evidence_type: str
):
    """Prepares merged DataFrame for plotting P-value vs. screen effects for a given evidence type."""
    df_screen = pd.read_csv(screen_csv_path)
    df_pred_raw = pd.read_csv(raw_predictions_csv_path)
    df_pred_raw = df_pred_raw[df_pred_raw["Evidence"] == evidence_type]

    pattern = r"(hsa-(?:mir|let|miR|Let)-[A-Za-z0-9\-]+(?:-[35]p)?)"
    df_screen["miRNA"] = (
        df_screen[MIARNA_ID_COLUMN_IN_SCREEN_DATA]
        .astype(str)
        .str.extract(pattern, expand=False)
    )
    df_screen["log2_fc"] = pd.to_numeric(df_screen[LOG_FC_COLUMN_NEW], errors="coerce")
    df_screen["absolute_value"] = pd.to_numeric(
        df_screen[ABSOLUTE_EDU_COLUMN_NEW], errors="coerce"
    )
    df_screen[CATEGORY_COLUMN_NEW] = (
        df_screen[CATEGORY_COLUMN_NEW].astype(str).str.lower()
    )
    df_screen_processed = df_screen.dropna(
        subset=["miRNA", "log2_fc", "absolute_value", CATEGORY_COLUMN_NEW]
    )

    df_pred_raw[PREDICTION_MIRNA_COLUMN_PRED] = (
        df_pred_raw[PREDICTION_MIRNA_COLUMN_PRED]
        .astype(str)
        .str.extract(pattern, expand=False)
    )
    df_pred_sig = df_pred_raw.dropna(
        subset=[PREDICTION_MIRNA_COLUMN_PRED, SIGNIFICANCE_COLUMN_PRED]
    )
    df_pred_sig = df_pred_sig[
        [PREDICTION_MIRNA_COLUMN_PRED, SIGNIFICANCE_COLUMN_PRED]
    ].rename(columns={PREDICTION_MIRNA_COLUMN_PRED: "miRNA"})
    df_pred_sig[SIGNIFICANCE_COLUMN_PRED] = pd.to_numeric(
        df_pred_sig[SIGNIFICANCE_COLUMN_PRED], errors="coerce"
    )
    df_pred_sig = df_pred_sig.sort_values(SIGNIFICANCE_COLUMN_PRED).drop_duplicates(
        "miRNA", keep="first"
    )

    df_merged_out = pd.merge(
        df_screen_processed, df_pred_sig, on="miRNA", how="left"
    ).fillna({SIGNIFICANCE_COLUMN_PRED: 1.0})
    min_pval = df_merged_out.loc[
        df_merged_out[SIGNIFICANCE_COLUMN_PRED] > 0, SIGNIFICANCE_COLUMN_PRED
    ].min()
    epsilon = min_pval / 2 if pd.notna(min_pval) else 1e-300
    df_merged_out["neg_log10_pvalue"] = -np.log10(
        df_merged_out[SIGNIFICANCE_COLUMN_PRED].clip(lower=epsilon)
    )
    df_merged_out[CATEGORY_COLUMN_NEW] = pd.Categorical(
        df_merged_out[CATEGORY_COLUMN_NEW],
        categories=[c.lower() for c in CATEGORIES_ORDER],
        ordered=True,
    )
    return df_merged_out.dropna(
        subset=["neg_log10_pvalue", CATEGORY_COLUMN_NEW, "miRNA"]
    )


def plot_pval_vs_effect_scatter(
    df_merged: pd.DataFrame, output_name: str, results_dir: str, evidence_type: str
):
    """Generates scatter plots for a given evidence type."""
    if df_merged.empty:
        return
    sns.set_style("whitegrid")
    palette = {
        "pro-proliferative": "green",
        "anti-proliferative": "red",
        "neutral": "blue",
        "toxic": "gold",
    }
    hue_order = [c.lower() for c in CATEGORIES_ORDER if c.lower() in palette]
    evidence_title = (
        evidence_type.replace("predicted", "").replace("()", "").strip().capitalize()
    )
    evidence_file_str = (
        evidence_type.replace(" ", "_").replace("(", "").replace(")", "")
    )

    for plot_conf in [
        ("log2_fc", "Log2 Fold Change"),
        ("absolute_value", ABSOLUTE_EDU_COLUMN_NEW.replace("_", " ")),
    ]:
        y_col, y_label = plot_conf
        plt.figure(figsize=(10, 7))
        ax = sns.scatterplot(
            data=df_merged,
            x="neg_log10_pvalue",
            y=y_col,
            hue=CATEGORY_COLUMN_NEW,
            hue_order=hue_order,
            palette=palette,
            s=25,
        )
        ax.legend(
            title="Functional Category",
            labels=[l.replace("-", " ").capitalize() for l in hue_order],
        )
        ax.axvline(-np.log10(0.05), ls="--", color="grey")
        ax.text(
            -np.log10(0.05) * 0.95,
            ax.get_ylim()[1] * 0.95,
            "P-value=0.05",
            color="grey",
            ha="right",
        )
        plt.title(
            f"{y_label} vs. Prediction Significance ({evidence_title})",
            fontsize=14,
            pad=15,
        )
        plt.xlabel(r"$-\log_{10}(\text{miRPathDB P-value})$")
        plt.ylabel(y_label)
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                results_dir, f"{output_name}_scatter_{y_col}_{evidence_file_str}.png"
            ),
            dpi=300,
        )
        plt.close()


def main():
    """Main execution flow of the pipeline."""
    args = parse_args()
    results_main_dir = os.path.join(BASE_RESULTS_DIR, args.name)
    os.makedirs(results_main_dir, exist_ok=True)
    os.makedirs(DATASETS_DIR, exist_ok=True)
    print(
        f"Running pipeline for '{args.name}'. Results will be saved in '{results_main_dir}'"
    )

    evidence_types = ["predicted (intersection)", "predicted (union)"]

    for evidence in evidence_types:
        print(f"\n{'─'*20}\nProcessing Evidence Type: {evidence}\n{'─'*20}")
        evidence_file_str = evidence.replace(" ", "_").replace("(", "").replace(")", "")
        try:
            # Step 1: Filter predictions and run enrichment analysis
            print("Step 1: Filtering and Enrichment...")
            df_filtered, path_filtered = filter_predictions(
                args.predictions, args.name, evidence
            )
            if df_filtered.empty:
                print(
                    f"Warning: No miRNAs found for '{evidence}' after filtering. Skipping."
                )
                continue
            run_enrichment(df_filtered, args.name, results_main_dir, evidence)
            print("Enrichment analysis complete.")

            # Step 2: Generate Violin Plots
            print("Step 2: Generating violin plots...")
            df_logfc, order_logfc = make_dataframe_violin(
                SCREEN_CSV, path_filtered, LOG_FC_COLUMN_NEW, "value"
            )
            plot_violin(
                df_logfc,
                order_logfc,
                os.path.join(
                    results_main_dir,
                    f"{args.name}_violin_logfc_{evidence_file_str}.png",
                ),
                "logfc",
                evidence,
            )

            df_abs, order_abs = make_dataframe_violin(
                SCREEN_CSV, path_filtered, ABSOLUTE_EDU_COLUMN_NEW, "value"
            )
            plot_violin(
                df_abs,
                order_abs,
                os.path.join(
                    results_main_dir,
                    f"{args.name}_violin_absolute_{evidence_file_str}.png",
                ),
                "absolute",
                evidence,
            )
            print("Violin plots generated.")

            # Step 3: Generate Scatter Plots
            print("Step 3: Generating scatter plots...")
            df_scatter = prepare_pval_vs_effect_data(
                SCREEN_CSV, args.predictions, evidence
            )
            plot_pval_vs_effect_scatter(
                df_scatter, args.name, results_main_dir, evidence
            )
            print("Scatter plots generated.")

        except Exception as e:
            print(
                f"\nAn unexpected error occurred for '{evidence}': {e}\nSkipping this evidence type."
            )

    print(
        f"\n{'='*40}\nPipeline finished. All results saved in: {results_main_dir}\n{'='*40}"
    )


if __name__ == "__main__":
    main()
