"""
This script processes the dataset from Renikunta et al that contains CM proliferation data from an miRNA functional screen,
The script does the following:
1. Averages the cell count between two replicates, labelling samples with less than half the mean as cytotoxic.
2. Averages the EDU data across the two replicates, creating a new column storing the averaged (mean) result.
3. Calculates a Z score for each result based on the median of the data (as was done in the paper).
4. Labels each miRNA as pro-proliferative (Z >= 3), neutral (3 > Z > -3) or anti-proliferative (Z < -3)
(Using the same Z score the authors used to clasify an miRNA as a "hit".), but gives prioirtiy to the cytotoxic label,
if the miRNA is deemed cytotoxic, that labels remains and is not relabelled pro-proliferative, neutral or anti-proliferative.

"""

import numpy as np
import pandas as pd


def label_cytotoxic_wells(
    df,
    rep1_col="total_number_of_analyzed_cells_replicate_1_object_count_hoechst",
    rep2_col="total_number_of_analyzed_cells_replicate_2_object_count_hoechst",
    threshold_fraction=0.5,
):
    """
    Computes cells_mean and flags cytotoxic wells
    Adds:
      - cells_mean: mean of replicate counts
      - cytotoxic: True if cells_mean < threshold_fraction * median(cells_mean)
    """
    missing = [c for c in (rep1_col, rep2_col) if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected cell-count columns: {missing}")

    df = df.copy()
    df["cells_mean"] = df[[rep1_col, rep2_col]].mean(axis=1)
    cutoff = threshold_fraction * df["cells_mean"].median()
    df["cytotoxic"] = df["cells_mean"] < cutoff
    return df


def calculate_edu_mean(
    df,
    col1="_edu_proliferation_of_hipsc_cardiomyocytes_replicate_1",
    col2="_edu_proliferation_of_hipsc_cardiomyocytes_replicate_2",
):
    missing = [c for c in (col1, col2) if c not in df.columns]
    if missing:
        raise KeyError(f"Missing expected EdU columns: {missing}")

    df = df.copy()
    df["edu_mean"] = df[[col1, col2]].mean(axis=1)
    return df


def calculate_z_and_category(
    df,
    score_col="edu_mean",
    z_col="edu_z",
    category_col="edu_category",
    mad_zero_replacement=1e-6,
):
    """
    Adds:
      - z_col: robust Z-score based on median & MAD
      - category_col: 'pro-proliferative', 'neutral', or 'anti-proliferative'
    Then (if df.cytotoxic exists) overrides category to 'cytotoxic'.
    """
    df = df.copy()
    median_val = df[score_col].median()
    mad = np.median(np.abs(df[score_col] - median_val))
    if mad == 0:
        mad = mad_zero_replacement

    df[z_col] = (df[score_col] - median_val) / mad

    # initial labelling
    conditions = [df[z_col] >= 3, df[z_col] <= -3]
    choices = ["pro-proliferative", "anti-proliferative"]
    df[category_col] = np.select(conditions, choices, default="neutral")

    # override with cytotoxic where flagged
    if "cytotoxic" in df.columns:
        df.loc[df["cytotoxic"], category_col] = "cytotoxic"

    return df


def main():
    # 1) load
    df = pd.read_csv(
        "/home/ciano/Projects/miRNA_Target_Prediction/"
        "Datasets/Renikunta_et_al_cm_proliferation_functional_screen_cleaned.csv",
        sep=",",
    )

    # 2) label cytotoxic wells (but keep all)
    df = label_cytotoxic_wells(df)

    # 3) compute EdU mean
    df = calculate_edu_mean(df)

    # 4) compute robust Z-score, category, then override cytotoxic
    df = calculate_z_and_category(df)

    # 5) save to CSV
    output_file = (
        "/home/ciano/Projects/miRNA_Target_Prediction/"
        "Datasets/processed_Renikunta_et_al_cm_proliferation_functional_screen_with_cytotoxic.csv"
    )
    df.to_csv(output_file, sep=",", index=False)
    print(f"Saved labelled data (including cytotoxic) to {output_file!r}")


if __name__ == "__main__":
    main()
