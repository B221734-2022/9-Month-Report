#!/usr/bin/env python3
"""
GPU_mimosa.py

A wrapper that:
  - Reads miRNA and mRNA FASTA files and merges them in memory.
  - Forms the Cartesian product of miRNAs and mRNAs.
  - Processes the pairs in batches (default 100 per batch).
  - Loads the model once and uses GPU acceleration if available.
  - Calls the Mimosa prediction routines in memory (skipping file I/O for merging).

Usage example:
  python mimosa_batch_gpu.py --mirna_fasta human_mirna_fixed.fa --mrna_fasta cm_proliferation_negative_genes.fa --stepsize 5 --type complete --region complete --output global_results.csv --batch_size 100
"""

import argparse
import sys

import torch


from encoding import Smith_Waterman, get_embedding
from preprocess import segmentation_for_mRNA
from transfomer import Transformer

#############################
# Utility Functions
#############################


def read_fasta(fasta_file):
    """
    Read a FASTA file into a list of tuples: (header, sequence).
    Here, the sequence is converted to uppercase and T is replaced by U.
    """
    sequences = []
    header = None
    seq_lines = []
    with open(fasta_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    sequences.append(
                        (header, "".join(seq_lines).upper().replace("T", "U"))
                    )
                header = line[1:].strip()
                seq_lines = []
            else:
                seq_lines.append(line)
        if header is not None:
            sequences.append((header, "".join(seq_lines).upper().replace("T", "U")))
    return sequences


def cartesian_pairs(mi_list, mrna_list):
    """
    Form the Cartesian product of miRNAs and mRNAs.
    Each pair is a tuple: (miRNA_id, miRNA_seq, mRNA_id, mRNA_seq).
    """
    pairs = []
    for mi in mi_list:
        for mrna in mrna_list:
            pairs.append((mi[0], mi[1], mrna[0], mrna[1]))
    return pairs


#############################
# Modified Prediction Functions with GPU
#############################


def get_interaction_map_for_test(mirna, mrna):
    """
    A version of the function to compute the pairing map.
    Uses Smith-Waterman on mirna[:10] vs mrna[5:35].
    """
    len_mi = len(mirna)
    score, m_pair, mi_pair = Smith_Waterman(mirna[:10], mrna[5:35])
    map_m = [0] * 5 + m_pair + [0] * 5
    map_mi = mi_pair + (len_mi - 10) * [0]
    return map_m, map_mi


def get_interaction_map_for_test_short(mirna, mrna):
    """
    Computes the pairing map when the mRNA segment is shorter.
    """
    len_mi = len(mirna)
    score, m_pair, mi_pair = Smith_Waterman(mirna[:10], mrna[:])
    map_m = m_pair
    map_mi = mi_pair + (len_mi - 10) * [0]
    return map_m, map_mi


def kmers_predict(kmers, mirna, model, device):
    """
    Adapted from predict.py.
    For each mRNA segment (k-mer), it computes embeddings and pairing maps,
    converts them into tensors and runs them through the model.
    GPU device is used for tensor operations.
    """

    mirna = mirna + "X" * (30 - len(mirna))
    fea1, fea2, fea3, fea4 = [], [], [], []
    if len(kmers) == 0:
        return 0
    else:
        for kmer in kmers:
            emb_kmer = get_embedding(kmer)
            emb_mi = get_embedding(mirna)
            if "X" in kmer:
                pairing_m, pairing_mi = get_interaction_map_for_test_short(mirna, kmer)
            else:
                pairing_m, pairing_mi = get_interaction_map_for_test(mirna, kmer)
            fea1.append(emb_kmer)
            fea2.append(emb_mi)
            fea3.append(pairing_m)
            fea4.append(pairing_mi)

        # Convert lists to tensors and move to the specified device.
        fea1 = torch.tensor(fea1, dtype=torch.long, device=device)
        fea2 = torch.tensor(fea2, device=device)
        fea3 = torch.tensor(fea3, device=device)
        fea4 = torch.tensor(fea4, device=device)

        # Run the batch through the model.
        output = model(fea1, fea2, fea3, fea4)
        # Bring the output back to CPU for further processing.
        output_np = output.detach().cpu().numpy().tolist()
        # Determine the prediction using a simple thresholding:
        # (In the original code, determination() checks for at least one probability > 0.5)
        probabilities = [i[1] for i in output_np]
        if any(p > 0.5 for p in probabilities):
            return 1
        else:
            return 0


def process_batch(pairs, step_size, model, device):
    """
    Process a batch of miRNA–mRNA pairs.
    Applies segmentation on the mRNA and then uses kmers_predict to predict
    the interaction for each pair.
    Returns a list of result strings.
    """
    results = []
    for mi_id, mirna, mrna_id, mrna in pairs:
        kmers = segmentation_for_mRNA(mrna, step_size)
        prediction = kmers_predict(kmers, mirna, model, device)
        results.append(f"{mi_id},{mrna_id},{int(round(prediction))}")
    return results


#############################
# Main Function
#############################


def main():
    parser = argparse.ArgumentParser(
        description="Mimosa Batch GPU Wrapper: Merges input in memory, processes predictions in batches, and utilizes GPU acceleration."
    )
    parser.add_argument("--mirna_fasta", required=True, help="FASTA file for miRNAs")
    parser.add_argument("--mrna_fasta", required=True, help="FASTA file for mRNAs")
    parser.add_argument(
        "--stepsize", type=int, default=5, help="Sliding window step size (1-10)"
    )
    parser.add_argument("--output", required=True, help="Global output CSV file")
    parser.add_argument(
        "--type", required=True, choices=["complete", "3UTR"], help="Type of input mRNA"
    )
    parser.add_argument(
        "--region",
        required=True,
        choices=["complete", "3UTR"],
        help="Prediction region",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=100,
        help="Number of pairs processed per batch",
    )
    args = parser.parse_args()

    # Setup device: use GPU if available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Read FASTA files into memory.
    mi_list = read_fasta(args.mirna_fasta)
    mrna_list = read_fasta(args.mrna_fasta)
    if not mi_list:
        sys.exit(f"No miRNA sequences found in {args.mirna_fasta}")
    if not mrna_list:
        sys.exit(f"No mRNA sequences found in {args.mrna_fasta}")

    # Create Cartesian product of all pairs.
    all_pairs = cartesian_pairs(mi_list, mrna_list)
    total_pairs = len(all_pairs)
    print(f"Total pairs to process: {total_pairs}")

    # Partition the pairs into batches.
    batches = [
        all_pairs[i : i + args.batch_size]
        for i in range(0, total_pairs, args.batch_size)
    ]
    print(f"Processing in {len(batches)} batch(es) (batch size = {args.batch_size}).")

    # Load the model once and move it to the proper device.
    print("Loading model...")
    model = torch.load("model.pth", map_location=device)
    model.to(device)
    model.eval()
    torch.set_grad_enabled(False)  # Disable gradient computation for inference.

    global_results = []
    batch_count = 1
    for batch in batches:
        print(
            f"Processing batch {batch_count}/{len(batches)} with {len(batch)} pair(s)..."
        )
        batch_results = process_batch(batch, args.stepsize, model, device)
        global_results.extend(batch_results)
        batch_count += 1

    # Write global results to output CSV.
    with open(args.output, "w") as fout:
        fout.write("miRNA_id,mRNA_id,Prediction label\n")
        for line in global_results:
            fout.write(line + "\n")
    print("Global prediction results saved in", args.output)


if __name__ == "__main__":
    main()
