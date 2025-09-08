"""
This script filters the miRPathDB predicted miRNAs. It only keeps the "predicted (intersection)" evidence, it removes miRCarta entries, and it makes
sure that no miRNA is present in the predicted set that is not present in the proliferation dataset.

"""

import pandas as pd


def main():
    df1 = pd.read_csv(
        "/home/ciano/Projects/miRNA_Target_Prediction/Datasets/miRPathDB/miRPathDB_regulation_of_cardiac_muscle_cell_proliferation_miRNAs.csv",
        sep=",",
    )

    df2 = pd.read_csv(
        "/home/ciano/Projects/miRNA_Target_Prediction/Datasets/processed_Renikunta_et_al_cm_proliferation_functional_screen_with_cytotoxic.csv",
        sep=",",
    )

    df1 = df1[df1["Database"] != "miRCarta"]

    df1 = df1[df1["Evidence"] == "predicted (intersection)"]

    miRNA_list = df2["human_mirnamimics"]

    df1 = df1[df1["miRNA"].isin(miRNA_list)]

    output_file = "/home/ciano/Projects/miRNA_Target_Prediction/Datasets/miRPathDB/filtered_predicted_intersection_mirbase_miRPathDB_regulation_of_cardiac_muscle_cell_proliferation_miRNAs.csv"
    df1.to_csv(output_file, sep=",", index=False)


if __name__ == "__main__":
    main()
