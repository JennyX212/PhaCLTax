#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/family_expansion/PALACE"
SOURCE = BASE / "consistency_10000_seed42/per_contig_consistency.csv"
OUT = BASE / "paper_display"


def main():
    df = pd.read_csv(SOURCE, keep_default_na=False)

    if len(df) != 3504 or df["contig_id"].duplicated().any():
        raise ValueError("Expected 3504 unique contig IDs")

    # Require actual named-family assignments from all external methods.
    named = pd.Series(True, index=df.index)
    for method in ["CAT", "PhaGCN2", "vConTACT3"]:
        named &= df[method + "_category"].isin(
            ["target_family", "outside_target_family"]
        )

    same = (
        named
        & df["CAT_family"].eq(df["PhaGCN2_family"])
        & df["CAT_family"].eq(df["vConTACT3_family"])
        & df["CAT_family"].eq(df["full_predicted_family"])
    )
    selected = df.loc[same].copy()

    if len(selected) != 288:
        raise ValueError(
            f"Expected 288 four-method consensus sequences; found {len(selected)}"
        )

    # Retrieve lengths using the original query IDs.
    fasta = ROOT / "data/casestudy/PALACE/Caudoviricetes_phage3504.fa"
    lengths = {}
    for record in SeqIO.parse(str(fasta), "fasta"):
        if record.id in lengths:
            raise ValueError("Duplicate FASTA ID: " + record.id)
        lengths[record.id] = len(record.seq)

    selected["length_bp"] = selected["contig_id"].map(lengths)
    if selected["length_bp"].isna().any():
        raise ValueError("Consensus sequence missing from FASTA")

    result = selected[[
        "contig_id",
        "cohort",
        "length_bp",
        "full_predicted_family",
        "full_confidence",
        "CAT_family",
        "PhaGCN2_family",
        "vConTACT3_family",
        "n_windows_matching_full",
        "window_full_agreement",
    ]].rename(columns={
        "contig_id": "sequence_id",
        "cohort": "dataset",
        "full_predicted_family": "consensus_family",
        "full_confidence": "PhaTCL_confidence",
        "n_windows_matching_full": "matching_10kbp_fragments",
        "window_full_agreement": "fragment_concordance",
    })

    result["length_bp"] = result["length_bp"].astype(int)
    result["total_10kbp_fragments"] = 5

    # Identical to consensus_family by construction, retained for easy checking.
    result["PhaTCL_family"] = result["consensus_family"]

    result = result[[
        "sequence_id", "dataset", "length_bp", "consensus_family",
        "PhaTCL_family", "CAT_family", "PhaGCN2_family", "vConTACT3_family",
        "PhaTCL_confidence", "matching_10kbp_fragments",
        "total_10kbp_fragments", "fragment_concordance",
    ]].sort_values(
        ["consensus_family", "dataset", "sequence_id"]
    )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "PALACE_four_method_consensus_288.csv"
    result.to_csv(path, index=False, encoding="utf-8-sig")

    print("CONSENSUS_SEQUENCES:", len(result))
    print("CONSENSUS_FAMILIES:", result["consensus_family"].nunique())
    print("\nFAMILY_COUNTS:")
    print(result["consensus_family"].value_counts().to_string())
    print("\nDATASET_COUNTS:")
    print(result["dataset"].value_counts().to_string())
    print("\nSAVED:", path)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
