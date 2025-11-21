#!/usr/bin/env python3
"""
Unified miRNA Target Prediction + Analysis + Plotting Pipeline

Steps:
1. User inputs:
   - miRNA list file (1 per line)
   - Transcriptome file (1 Ensembl ID per line)
   - DEG file (columns: miRNA,ENSEMBL)
   - Test name (e.g. 2025_10_28_test123)

2. Predictions:
   - TargetScan + miRDB caches compared
   - Outputs → /Predictions/

3. Analysis:
   - PPV (Positive Prediction Value), fold enrichment, Fisher’s OR per miRNA/tool
   - Outputs → /Analysis/Data/tool_performance_summary.csv

4. Plotting:
   - Automatically generates Prism-style figures
   - Outputs → /Analysis/Plots/
"""

import csv
import math
import multiprocessing
import pickle
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact

# === CONFIGURATION ===
BASE_RESULTS_DIR = Path(
    "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Non-enrichment-based_tools/miRNA-centric/Results"
)
MIRDB_FILE = Path(
    "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Datasets/miRDB/ensembl_id_human_only_miRDB_predictions.csv"
)
TARGETSCAN_FILE = Path(
    "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Datasets/TargetScan/Human_Summary_Counts.all_predictions_ensemblID.csv"
)
MIRDB_CACHE_FILE = Path(
    "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Datasets/miRDB/mirdb_ensembl_cache.pkl"
)
TARGETSCAN_CACHE_FILE = Path(
    "/home/ciano/Projects/PhD/miRNA_Target_Prediction/Datasets/TargetScan/all_counts_targetscan_cache.pkl"
)

_isoform_suffix = re.compile(r"\.\d+$")
mirdb_predictions = defaultdict(set)
targetscan_predictions = defaultdict(set)


# === HELPERS ===
def normalize_mirna(s: str) -> str:
    if s is None:
        return ""
    x = str(s).strip().lower()
    x = x.replace("hsa-", "")
    x = _isoform_suffix.sub("", x)
    return x


def sanitize_ensembl(x: str) -> str:
    return str(x).split(".")[0].strip()


def detect_columns(df, source_name):
    """
    Identify the correct miRNA and gene ID columns depending on data source.
    - miRDB → 'Ensembl_ID'
    - TargetScan → 'Gene ID'
    """

    cleaned = {c.strip().lower(): c for c in df.columns}

    # Detect miRNA column (used by both)
    mirna_col = next(
        (
            cleaned[c]
            for c in ["mirna", "representative mirna", "mirna id", "mirna family"]
            if c in cleaned
        ),
        None,
    )

    # Force correct gene column per source
    if source_name.lower() == "mirdb":
        gene_col = cleaned.get("ensembl_id")
    elif source_name.lower() == "targetscan":
        gene_col = cleaned.get("gene id")
    else:
        raise ValueError(f"Unknown source '{source_name}'")

    if not mirna_col or not gene_col:
        raise ValueError(
            f"Missing required columns for {source_name}. Found columns: {list(df.columns)}"
        )

    return mirna_col, gene_col


def build_cache(file_path, cache_path, source_name):
    df = pd.read_csv(file_path)
    df.columns = [c.strip() for c in df.columns]
    mirna_col, gene_col = detect_columns(df, source_name)
    mapping = defaultdict(set)
    for _, row in df.iterrows():
        mirna = normalize_mirna(row.get(mirna_col))
        gene = sanitize_ensembl(row.get(gene_col))
        if mirna and gene and mirna != "nan" and gene.lower() != "nan":
            mapping[mirna].add(gene)
    with open(cache_path, "wb") as f:
        pickle.dump(mapping, f)
    return mapping


def process_prediction_files(force_rebuild=False):
    global mirdb_predictions, targetscan_predictions
    if not force_rebuild and MIRDB_CACHE_FILE.exists():
        with open(MIRDB_CACHE_FILE, "rb") as f:
            mirdb_predictions = pickle.load(f)
    else:
        mirdb_predictions = build_cache(MIRDB_FILE, MIRDB_CACHE_FILE, "miRDB")
    if not force_rebuild and TARGETSCAN_CACHE_FILE.exists():
        with open(TARGETSCAN_CACHE_FILE, "rb") as f:
            targetscan_predictions = pickle.load(f)
    else:
        targetscan_predictions = build_cache(
            TARGETSCAN_FILE, TARGETSCAN_CACHE_FILE, "TargetScan"
        )


def compare_mirna(mirna):
    key = normalize_mirna(mirna)
    mirdb_set = mirdb_predictions.get(key, set())
    targetscan_set = targetscan_predictions.get(key, set())
    intersection = mirdb_set.intersection(targetscan_set)
    return {
        "miRNA": mirna,
        "TargetScan": ", ".join(sorted(targetscan_set)),
        "miRDB": ", ".join(sorted(mirdb_set)),
        "Intersection": ", ".join(sorted(intersection)),
    }


def export_filtered_predictions(df_path, mirna_list, output_path, source_name):
    df = pd.read_csv(df_path)
    df.columns = [c.strip() for c in df.columns]
    mirna_col, _ = detect_columns(df, source_name)
    df["_mirna_norm"] = df[mirna_col].apply(normalize_mirna)
    mirna_norm = [normalize_mirna(m) for m in mirna_list]
    filtered_df = df[df["_mirna_norm"].isin(mirna_norm)].drop(columns=["_mirna_norm"])
    filtered_df.to_csv(output_path, index=False)


# === ANALYSIS ===
def fisher_or_p(tp, pred_total, deg_total, bg_total):
    fp = pred_total - tp
    fn = deg_total - tp
    tn = bg_total - pred_total - fn
    if 0 in [tp, fp, fn, tn]:
        tp += 0.5
        fp += 0.5
        fn += 0.5
        tn += 0.5
    or_est, p = fisher_exact([[tp, fp], [fn, tn]], alternative="greater")
    try:
        se = math.sqrt(1 / tp + 1 / fp + 1 / fn + 1 / tn)
        lo = math.exp(math.log(or_est) - 1.96 * se)
        hi = math.exp(math.log(or_est) + 1.96 * se)
        ci = f"{lo:.3g}-{hi:.3g}"
    except Exception:
        ci = None
    return or_est, p, ci


def run_analysis(
    transcriptome_file, deg_file, predictions_file, output_csv, filter_by_transcriptome
):
    # Build background according to the chosen mode
    if filter_by_transcriptome:
        background = {
            sanitize_ensembl(l) for l in open(transcriptome_file) if l.strip()
        }
        bg_total = len(background)
        print(f"Using transcriptome filter ({bg_total} genes).")
    else:
        background = set()
        bg_total = None
        print(
            "Skipping transcriptome filtering — using all predicted genes as background."
        )

    # Load DEGs and predictions
    deg_df = pd.read_csv(deg_file)
    deg_df["miRNA"] = deg_df["miRNA"].apply(normalize_mirna)
    deg_df["ENSEMBL"] = deg_df["ENSEMBL"].apply(sanitize_ensembl)
    deg_groups = {m: set(g["ENSEMBL"]) for m, g in deg_df.groupby("miRNA")}
    pred_df = pd.read_csv(predictions_file, sep="\t")

    # If not filtering by transcriptome, define background as the union of all predicted genes
    if not filter_by_transcriptome:
        all_preds = set()
        for col in ["TargetScan", "miRDB"]:
            if col in pred_df.columns:
                for genes in pred_df[col].dropna():
                    for g in str(genes).split(","):
                        g = g.strip()
                        if g:
                            all_preds.add(sanitize_ensembl(g))
        background = all_preds
        bg_total = len(background)
        print(
            f"Using {bg_total:,} total predicted genes as background (no transcriptome filter)."
        )

    results = []
    for _, row in pred_df.iterrows():
        mir = normalize_mirna(row["miRNA"])
        if mir not in deg_groups:
            continue
        down = deg_groups[mir]
        deg_total = len(down)
        row_out = {"miRNA": mir}
        for tool in ["TargetScan", "miRDB", "Intersection"]:
            if tool == "Intersection":
                preds_ts = {
                    sanitize_ensembl(g)
                    for g in str(row.get("TargetScan", "")).split(",")
                    if g.strip()
                } & background
                preds_db = {
                    sanitize_ensembl(g)
                    for g in str(row.get("miRDB", "")).split(",")
                    if g.strip()
                } & background
                preds = preds_ts & preds_db
            else:
                preds = {
                    sanitize_ensembl(g)
                    for g in str(row.get(tool, "")).split(",")
                    if g.strip()
                } & background
            if not preds:
                continue
            tp = len(preds & down)
            prec = tp / len(preds)
            exp = (len(preds) * deg_total) / bg_total
            fe = (tp / exp) if exp > 0 else None
            or_est, p, ci = fisher_or_p(tp, len(preds), deg_total, bg_total)
            row_out.update(
                {
                    f"{tool}_nPred": len(preds),
                    f"{tool}_STC": tp,
                    f"{tool}_PPV": prec,
                    f"{tool}_foldEnrichment": fe,
                    f"{tool}_oddsRatio": or_est,
                    f"{tool}_fisherP": p,
                    f"{tool}_orCI95": ci,
                }
            )

        results.append(row_out)
    df = pd.DataFrame(results)
    avg = {"miRNA": "Average"}
    for tool in ["TargetScan", "miRDB", "Intersection"]:
        for met in [
            "PPV",
            "foldEnrichment",
        ]:
            avg[f"{tool}_{met}"] = df[f"{tool}_{met}"].mean(skipna=True)

        ors = df[f"{tool}_oddsRatio"].dropna()
        avg[f"{tool}_oddsRatio"] = (
            np.exp(np.mean(np.log(ors))) if not ors.empty else None
        )
        p = df[f"{tool}_fisherP"].dropna()
        avg[f"{tool}_pValue_or_pSig"] = (p < 0.05).mean() if not p.empty else None
    df = pd.concat([pd.DataFrame([avg]), df], ignore_index=True)
    df.to_csv(output_csv, index=False)
    # === Export detailed TP and prediction counts per miRNA/tool ===
    detailed_records = []
    for _, row in df[df["miRNA"] != "Average"].iterrows():
        mir = row["miRNA"]
        for tool in ["TargetScan", "miRDB", "Intersection"]:
            detailed_records.append(
                {
                    "miRNA": mir,
                    "Tool": tool,
                    "nPred": row.get(f"{tool}_nPred", np.nan),
                    "STC": row.get(f"{tool}_STC", np.nan),
                    "PPV": row.get(f"{tool}_PPV", np.nan),
                    "FoldEnrichment": row.get(f"{tool}_foldEnrichment", np.nan),
                    "OddsRatio": row.get(f"{tool}_oddsRatio", np.nan),
                    "FisherP": row.get(f"{tool}_fisherP", np.nan),
                    "OR_CI95": row.get(f"{tool}_orCI95", ""),
                }
            )

    detailed_df = pd.DataFrame(detailed_records)
    detailed_csv = output_csv.parent / "per_miRNA_tool_details.csv"
    detailed_df.to_csv(detailed_csv, index=False)

    mode_txt = output_csv.parent / "analysis_mode.txt"
    with open(mode_txt, "w") as fh:
        fh.write(
            "filter_by_transcriptome: "
            + ("yes" if filter_by_transcriptome else "no")
            + "\n"
        )

    print(f"Detailed per-miRNA results saved → {detailed_csv}")
    print(f"Analysis complete → {output_csv}")
    return output_csv


# === PLOTTING ===
def run_plotting(input_csv: Path, output_dir: Path):
    """
    Visualise miRNA target prediction benchmarking results (final version).
    Restores OR+CI and summary panels, keeps compact STC/Total annotations (Support Target Count),
    removes bubble plots.
    """
    print("\nGenerating Prism-style plots with compact count annotations...")
    output_dir.mkdir(exist_ok=True)

    sns.set(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.2,
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
            "axes.labelsize": 13,
            "axes.titlesize": 15,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.frameon": False,
        }
    )

    TOOL_COLORS = {
        "TargetScan": "#6BAED6",
        "miRDB": "#74C476",
        "Intersection": "#FD8D3C",
    }
    TOOL_ORDER = ["TargetScan", "miRDB", "Intersection"]

    df = pd.read_csv(input_csv)
    if "miRNA" not in df.columns:
        possible = [c for c in df.columns if "mir" in c.lower()]
        if possible:
            df.rename(columns={possible[0]: "miRNA"}, inplace=True)
    df["miRNA"] = df["miRNA"].astype(str).str.strip()

    avg_row = df[df["miRNA"].str.lower() == "average"].copy()
    df = df[df["miRNA"].str.lower() != "average"]
    df = df[df["miRNA"] != "Unknown"]

    # === Helpers ===
    def extract(df_in, metric):
        out = []
        for tool in TOOL_ORDER:
            col = f"{tool}_{metric}"
            if col in df_in.columns:
                tmp = df_in.loc[:, ["miRNA", col]].copy()
                tmp["Tool"] = tool
                tmp.rename(columns={col: metric}, inplace=True)
                out.append(tmp)
        return pd.concat(out, ignore_index=True)

    def extract_multi(df_in, metrics):
        out = []
        for tool in TOOL_ORDER:
            cols = [f"{tool}_{m}" for m in metrics if f"{tool}_{m}" in df_in.columns]
            if not cols:
                continue
            tmp = df_in.loc[:, ["miRNA"] + cols].copy()
            tmp["Tool"] = tool
            for m in metrics:
                if f"{tool}_{m}" in df_in.columns:
                    tmp[m] = tmp[f"{tool}_{m}"]
            out.append(tmp[["miRNA", "Tool"] + metrics])
        return pd.concat(out, ignore_index=True)

    def savefig(name):
        plt.tight_layout(pad=1.2)
        plt.savefig(output_dir / f"{name}.png", bbox_inches="tight")
        plt.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close()

    def apply_prism_style(ax):
        sns.despine(ax=ax, left=False, bottom=False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_linewidth(1.2)
            ax.spines[spine].set_color("0.25")
        ax.tick_params(
            axis="both", direction="out", length=4.5, width=1.0, color="0.25"
        )
        return ax

    # === PANEL A — Fold Enrichment per miRNA ===
    fold_df = extract_multi(df, ["foldEnrichment", "STC", "nPred"])
    order_a = df["miRNA"].unique().tolist()

    plt.figure(figsize=(13, 6))
    ax = sns.barplot(
        data=fold_df,
        x="miRNA",
        y="foldEnrichment",
        hue="Tool",
        hue_order=TOOL_ORDER,
        order=order_a,
        palette=TOOL_COLORS,
        edgecolor="0.4",
        linewidth=1,
    )
    ax.set_ylabel("Fold Enrichment", labelpad=10)
    ax.set_xlabel("miRNA", labelpad=8)
    plt.xticks(rotation=35, ha="right")

    ax.legend(
        title="",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.4),
        ncol=3,
        frameon=False,
        handletextpad=0.8,
        columnspacing=1.2,
    )
    apply_prism_style(ax)
    savefig("fold_enrichment_per_miRNA")
    print("Saved fold_enrichment_per_miRNA")

    # === PANEL C — Odds Ratios with 95% CI ===
    or_df = extract(df, "oddsRatio")
    ci_df = extract(df, "orCI95")
    or_df = or_df.merge(ci_df, on=["miRNA", "Tool"], how="left")

    def parse_ci(ci):
        if pd.isna(ci):
            return np.nan, np.nan
        s = str(ci).replace("–", "-")
        parts = s.split("-")
        if len(parts) != 2:
            return np.nan, np.nan
        try:
            lo, hi = float(parts[0]), float(parts[1])
            return (min(lo, hi), max(lo, hi))
        except Exception:
            return np.nan, np.nan

    ci_vals = or_df["orCI95"].map(parse_ci)
    or_df["ci_low"] = [v[0] for v in ci_vals]
    or_df["ci_high"] = [v[1] for v in ci_vals]
    or_df["oddsRatio"] = pd.to_numeric(or_df["oddsRatio"], errors="coerce")
    or_df = or_df.dropna(subset=["oddsRatio"])
    order_c = (
        or_df.groupby("miRNA")["oddsRatio"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    plt.figure(figsize=(11, 6))
    ax = plt.gca()
    y_map = {m: i for i, m in enumerate(order_c)}
    dodge = {"TargetScan": -0.25, "miRDB": 0.0, "Intersection": 0.25}
    marker = {"TargetScan": "o", "miRDB": "X", "Intersection": "s"}

    for tool in TOOL_ORDER:
        sub = or_df[or_df["Tool"] == tool].copy()
        if sub.empty:
            continue
        sub["y"] = sub["miRNA"].map(y_map) + dodge[tool]
        xerr = np.vstack(
            [
                np.clip(sub["oddsRatio"] - sub["ci_low"], a_min=0, a_max=None),
                np.clip(sub["ci_high"] - sub["oddsRatio"], a_min=0, a_max=None),
            ]
        )
        ax.errorbar(
            sub["oddsRatio"],
            sub["y"],
            xerr=xerr,
            fmt=marker[tool],
            ms=6,
            color=TOOL_COLORS[tool],
            ecolor=TOOL_COLORS[tool],
            elinewidth=1.4,
            capsize=3,
            label=tool,
            ls="none",
        )

    ax.set_yticks(list(y_map.values()))
    ax.set_yticklabels(list(y_map.keys()))
    ax.axvline(1, color="0.6", ls="--", lw=1.2)
    ax.set_xlim(0, np.nanmax(or_df["ci_high"]) * 1.1)
    ax.set_xlabel("Odds Ratio", labelpad=10)
    ax.set_ylabel("miRNA")
    ax.legend(
        title="",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        frameon=False,
    )
    apply_prism_style(ax)
    savefig("odds_ratio_with_CI")
    print("Saved odds_ratio_with_CI")

    # === PANEL D — Summary of Mean Fold Enrichment ===
    if not avg_row.empty:
        avg = avg_row.T
        avg.columns = ["Average"]
        avg = avg.reset_index().rename(columns={"index": "metric"})
        avg = avg[avg["metric"].str.contains("foldEnrichment")]

        def read_val(tool, met):
            vals = avg.loc[avg["metric"] == f"{tool}_{met}", "Average"].values
            return float(vals[0]) if len(vals) > 0 else np.nan

        summary = [
            {"Tool": tool, "FoldEnrichment": read_val(tool, "foldEnrichment")}
            for tool in TOOL_ORDER
        ]
        summary_df = pd.DataFrame(summary).dropna(subset=["FoldEnrichment"])

        plt.figure(figsize=(7.5, 4.5))
        ax = sns.barplot(
            data=summary_df,
            y="Tool",
            x="FoldEnrichment",
            order=TOOL_ORDER[::-1],
            palette=[TOOL_COLORS[t] for t in TOOL_ORDER[::-1]],
            orient="h",
            edgecolor="0.4",
            linewidth=1.2,
            width=0.7,
        )
        apply_prism_style(ax)
        ax.set_xlim(0, np.ceil(summary_df["FoldEnrichment"].max() * 1.25))
        ax.set_xlabel("Mean Fold Enrichment", fontsize=13, fontweight="semibold")
        ax.set_ylabel("")
        savefig("summary_fold_enrichment")
        print("Saved summary_fold_enrichment")

    # === PANEL E — PPV per miRNA ===
    prec_df = extract_multi(df, ["PPV", "STC", "nPred"])
    order_e = df["miRNA"].unique().tolist()

    plt.figure(figsize=(13, 6))
    ax = sns.barplot(
        data=prec_df,
        x="miRNA",
        y="PPV",
        hue="Tool",
        hue_order=TOOL_ORDER,
        order=order_e,
        palette=TOOL_COLORS,
        edgecolor="0.4",
        linewidth=1,
    )
    ax.set_ylabel("PPV (STC / Predicted)", labelpad=10)
    ax.set_xlabel("miRNA", labelpad=8)
    plt.xticks(rotation=35, ha="right")

    ax.legend(
        title="",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.4),
        ncol=3,
        frameon=False,
        handletextpad=0.8,
        columnspacing=1.2,
    )
    apply_prism_style(ax)
    savefig("PPV_per_miRNA")
    print("Saved PPV_per_miRNA")

    # === PANEL F — Summary of Mean PPV ===
    if not avg_row.empty:
        avg = avg_row.T
        avg.columns = ["Average"]
        avg = avg.reset_index().rename(columns={"index": "metric"})
        avg = avg[avg["metric"].str.contains("PPV")]

        def read_val(tool, met):
            vals = avg.loc[avg["metric"] == f"{tool}_{met}", "Average"].values
            return float(vals[0]) if len(vals) > 0 else np.nan

        summary = [{"Tool": tool, "PPV": read_val(tool, "PPV")} for tool in TOOL_ORDER]
        summary_df = pd.DataFrame(summary).dropna(subset=["PPV"])

        plt.figure(figsize=(7.5, 4.5))
        ax = sns.barplot(
            data=summary_df,
            y="Tool",
            x="PPV",
            order=TOOL_ORDER[::-1],
            palette=[TOOL_COLORS[t] for t in TOOL_ORDER[::-1]],
            orient="h",
            edgecolor="0.4",
            linewidth=1.2,
            width=0.7,
        )
        apply_prism_style(ax)
        ax.set_xlim(0, np.ceil(summary_df["PPV"].max() * 1.25 * 2) / 2)
        ax.set_xlabel("Mean PPV", fontsize=13, fontweight="semibold")
        ax.set_ylabel("")
        savefig("summary_PPV")
        print("Saved summary_PPV")

    # === PANEL G1 — STC vs PPV per miRNA and Tool (Faceted with Fold Enrichment) ===
    print("Generating faceted STC vs PPV scatter...")

    tools = ["TargetScan", "miRDB", "Intersection"]
    TOOL_MARKERS = {"TargetScan": "o", "miRDB": "s", "Intersection": "X"}

    # Build long-form table with FE included
    stc_ppv_records = []
    for _, row in df[df["miRNA"].str.lower() != "average"].iterrows():
        mir = row["miRNA"]
        for tool in tools:
            stc_col = f"{tool}_STC"
            ppv_col = f"{tool}_PPV"
            fe_col = f"{tool}_foldEnrichment"
            if all(col in df.columns for col in [stc_col, ppv_col, fe_col]):
                stc, ppv, fe = row[stc_col], row[ppv_col], row[fe_col]
                if pd.notna(stc) and pd.notna(ppv) and pd.notna(fe):
                    stc_ppv_records.append(
                        {
                            "miRNA": mir,
                            "Tool": tool,
                            "STC": stc,
                            "PPV": ppv,
                            "FoldEnrichment": fe,
                        }
                    )

    plot_df = pd.DataFrame(stc_ppv_records)
    if not plot_df.empty:
        # Shared color map for continuous FE
        cmap = sns.color_palette("viridis", as_cmap=True)

        # Determine col_wrap: use 3 columns if >4 miRNAs, else 2 columns
        n_mirnas_plot = plot_df["miRNA"].nunique()
        col_wrap = 3 if n_mirnas_plot > 4 else 2

        # FacetGrid per miRNA
        g = sns.FacetGrid(
            plot_df,
            col="miRNA",
            col_wrap=col_wrap,
            height=4.5,
            sharex=True,
            sharey=True,
            aspect=1.1,
        )

        # Draw scatter with color for FE and shape for tool
        def facet_scatter(data, color):
            for tool, marker in TOOL_MARKERS.items():
                sub = data[data["Tool"] == tool]
                plt.scatter(
                    sub["STC"],
                    sub["PPV"],
                    c=sub["FoldEnrichment"],
                    cmap=cmap,
                    s=80,
                    marker=marker,
                    edgecolor="0.3",
                    linewidth=0.7,
                    alpha=0.9,
                    vmin=plot_df["FoldEnrichment"].min(),
                    vmax=plot_df["FoldEnrichment"].max(),
                )

        g.map_dataframe(facet_scatter)

        # Axis labels + facet titles
        g.set_axis_labels("", "")
        g.set_titles(col_template="{col_name}", pad=8, weight="bold")

        # Add single centered x-axis label
        g.fig.text(
            0.5,
            0.02,
            "Supported Target Count",
            ha="center",
            fontsize=16,
            fontweight="semibold",
        )

        # Add single centered y-axis label
        g.fig.text(
            -0.02,
            0.5,
            "Positive Predictive Value",
            va="center",
            rotation="vertical",
            fontsize=16,
            fontweight="semibold",
        )

        # Add colorbar for Fold Enrichment
        norm = plt.Normalize(
            plot_df["FoldEnrichment"].min(), plot_df["FoldEnrichment"].max()
        )
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = g.figure.colorbar(
            sm,
            ax=g.axes,
            label="Fold Enrichment",
            pad=0.04,  # horizontal offset of colorbar
            fraction=0.04,  # relative width
            aspect=25,
        )
        cbar.set_label("Fold Enrichment", fontsize=16, fontweight="semibold")

        # Add legend for tools (no title)
        from matplotlib.lines import Line2D

        tool_handles = [
            Line2D(
                [0],
                [0],
                marker=TOOL_MARKERS[t],
                color="w",
                markerfacecolor="0.4",
                markeredgecolor="0.3",
                label=t,
                markersize=8,
            )
            for t in tools
        ]
        g.figure.legend(
            handles=tool_handles,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.90),
        )

        # Adjust subplot spacing and margins
        g.fig.subplots_adjust(
            top=0.88, right=0.92, left=0.15, bottom=0.12
        )  # make room for axis labels and colorbar
        g.fig.tight_layout(rect=[0.02, 0.02, 0.95, 0.88])

        # Save
        g.savefig(
            output_dir / "STC_vs_PPV_per_miRNA_FE_faceted.png", bbox_inches="tight"
        )
        g.savefig(
            output_dir / "STC_vs_PPV_per_miRNA_FE_faceted.pdf", bbox_inches="tight"
        )
        plt.close(g.fig)
        print("Saved STC_vs_PPV_per_miRNA_FE_faceted")

    # === PANEL G2 — Tool Summary (Mean STC vs Mean PPV, color = Mean FE) ===
    print("Generating mean STC vs mean PPV summary plot (color = FE)...")

    summary_records = []
    for tool in tools:
        stc_col, ppv_col = f"{tool}_STC", f"{tool}_PPV"
        fe_col = f"{tool}_foldEnrichment"
        if stc_col in df.columns and ppv_col in df.columns and fe_col in df.columns:
            sub = df[df["miRNA"].str.lower() != "average"][
                [stc_col, ppv_col, fe_col]
            ].dropna()
            if not sub.empty:
                summary_records.append(
                    {
                        "Tool": tool,
                        "mean_STC": sub[stc_col].mean(),
                        "mean_PPV": sub[ppv_col].mean(),
                        "mean_FE": sub[fe_col].mean(),
                    }
                )

    if summary_records:
        summary_df = pd.DataFrame(summary_records)

        # Use same colormap as faceted plot for consistency
        cmap = sns.color_palette("viridis", as_cmap=True)
        norm = plt.Normalize(summary_df["mean_FE"].min(), summary_df["mean_FE"].max())

        plt.figure(figsize=(8.5, 6.5))
        ax = plt.gca()

        # Scatter with color-coded FE
        scatter = ax.scatter(
            summary_df["mean_STC"],
            summary_df["mean_PPV"],
            c=summary_df["mean_FE"],
            cmap=cmap,
            norm=norm,
            s=200,
            edgecolor="0.25",
            linewidth=1.2,
            alpha=0.9,
        )

        # Add tool labels near points
        for _, r in summary_df.iterrows():
            tool = r["Tool"]
            offset_x = r["mean_STC"] * 0.03 if r["mean_STC"] != 0 else 0.1
            offset_y = r["mean_PPV"] * 0.05 if r["mean_PPV"] != 0 else 0.002
            ax.text(
                r["mean_STC"] + offset_x,
                r["mean_PPV"] + offset_y,
                tool,
                fontsize=12,
                fontweight="semibold",
                ha="left",
                va="bottom",
            )

        ax.set_xlabel("Mean Supported Target Count (STC)", labelpad=10, fontsize=13)
        ax.set_ylabel("Mean Positive Predictive Value (PPV)", labelpad=10, fontsize=13)
        apply_prism_style(ax)
        ax.set_xlim(left=0, right=np.ceil(summary_df["mean_STC"].max() * 1.2 + 1))
        ax.set_ylim(bottom=0, top=min(1.0, summary_df["mean_PPV"].max() * 1.25))

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, label="Mean Fold Enrichment")
        cbar.set_label("Mean Fold Enrichment", fontsize=13, fontweight="semibold")

        plt.tight_layout()
        plt.savefig(output_dir / "STC_vs_PPV_tool_summary.png", bbox_inches="tight")
        plt.savefig(output_dir / "STC_vs_PPV_tool_summary.pdf", bbox_inches="tight")
        plt.close()
        print("Saved STC_vs_PPV_tool_summary")


# === MAIN ===
def main():
    print("\n=== Unified miRNA Target Prediction + Analysis + Plotting ===\n")
    mirna_file = Path(input("Enter path to miRNA list file: ").strip())
    transcriptome_file = Path(input("Enter path to transcriptome file: ").strip())
    deg_file = Path(input("Enter path to DEG file: ").strip())
    test_name = input("Enter test name (e.g. 2025_10_28_test123): ").strip()
    # Ask whether to filter by transcriptome
    filter_choice = (
        input("\nFilter predictions by transcriptome? (y/n): ").strip().lower()
    )
    filter_by_transcriptome = filter_choice == "y"

    # Directories
    test_dir = BASE_RESULTS_DIR / test_name
    pred_dir = test_dir / "Predictions"
    data_dir = test_dir / "Analysis" / "Data"
    plot_dir = test_dir / "Analysis" / "Plots"
    for d in [pred_dir, data_dir, plot_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Predictions
    process_prediction_files()
    with open(mirna_file) as f:
        mirnas = [normalize_mirna(l) for l in f if l.strip()]
    with multiprocessing.Pool(4) as p:
        res = p.map(compare_mirna, mirnas)
    out_file = pred_dir / "miRNA_comparison_output.tsv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["miRNA", "TargetScan", "miRDB", "Intersection"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(res)
    export_filtered_predictions(
        TARGETSCAN_FILE,
        mirnas,
        pred_dir / "TargetScan_filtered_predictions.csv",
        "TargetScan",
    )
    export_filtered_predictions(
        MIRDB_FILE, mirnas, pred_dir / "miRDB_filtered_predictions.csv", "miRDB"
    )

    cont = input("\nContinue to analysis? (y/n): ").strip().lower()
    if cont == "y":
        summary_csv = data_dir / "tool_performance_summary.csv"
        run_analysis(
            transcriptome_file, deg_file, out_file, summary_csv, filter_by_transcriptome
        )

        run_plotting(summary_csv, plot_dir)
    else:
        print("Exiting after prediction phase.")


if __name__ == "__main__":
    main()
