#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import random

import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/family_expansion"
DEST = BASE / "contigs/10000/train"
LENGTH = 10000
NUMBER = 5
SEED = 42


def main():
    if DEST.exists():
        raise FileExistsError(DEST)

    fasta = BASE / "raw/selected_40_genomes.fasta"
    metadata = BASE / "metadata/selected_40_genomes.csv"
    meta = pd.read_csv(metadata, dtype=str)

    if meta[["genome_id", "Family"]].isna().any().any():
        raise ValueError("Missing genome ID/family")
    if meta["genome_id"].duplicated().any():
        raise ValueError("Duplicate metadata genome IDs")

    family_map = dict(zip(meta["genome_id"], meta["Family"]))
    if len(family_map) != 3449 or len(set(family_map.values())) != 40:
        raise ValueError("Expected 3449 genomes and 40 families")

    records = list(SeqIO.parse(str(fasta), "fasta"))
    ids = [rec.id for rec in records]
    if len(ids) != len(set(ids)) or set(ids) != set(family_map):
        raise ValueError("FASTA/metadata ID mismatch")

    DEST.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    with TemporaryDirectory(prefix=".contigs_", dir=DEST.parent) as td:
        tmp = Path(td)
        with (tmp / "sequences.fasta").open("w") as handle:
            for rec in records:
                sequence = str(rec.seq).upper()
                n_starts = len(sequence) - LENGTH + 1
                if n_starts < NUMBER:
                    raise ValueError("Insufficient start positions: " + rec.id)

                digest = hashlib.sha256(
                    f"{SEED}:{rec.id}".encode("utf-8")
                ).digest()
                rng = random.Random(int.from_bytes(digest, "big"))
                starts = sorted(rng.sample(range(n_starts), NUMBER))

                for index, start in enumerate(starts):
                    cid = f"{rec.id}_contig_{index}"
                    fragment = sequence[start:start + LENGTH]
                    handle.write(f">{cid}\n{fragment}\n")
                    rows.append({
                        "contig_id": cid,
                        "phage_id": rec.id,
                        "family": family_map[rec.id],
                        "start_0based": start,
                        "end_exclusive": start + LENGTH,
                        "length_bp": len(fragment),
                        "non_acgt_count": sum(
                            nt not in "ACGT" for nt in fragment
                        ),
                    })

        labels = pd.DataFrame(rows)
        if len(labels) != 17245 or labels["contig_id"].duplicated().any():
            raise ValueError("Incorrect contig count or duplicate IDs")
        if not labels["length_bp"].eq(LENGTH).all():
            raise ValueError("Incorrect contig lengths")
        if not labels.groupby("phage_id").size().eq(NUMBER).all():
            raise ValueError("Incorrect contigs per genome")

        labels[["contig_id", "phage_id", "family"]].to_csv(
            tmp / "labels.csv", index=False
        )
        labels.to_csv(tmp / "sampling_metadata.csv", index=False)
        (tmp / "sampling_protocol.json").write_text(
            json.dumps({
                "seed": SEED,
                "length_bp": LENGTH,
                "contigs_per_genome": NUMBER,
                "unique_starts_per_genome": True,
                "overlap_allowed": True,
                "ambiguous_bases": "retained",
                "seed_rule": "SHA256 of seed:genome_id",
                "training_scope": "All selected genomes; no held-out split",
            }, indent=2),
            encoding="utf-8"
        )
        tmp.rename(DEST)

    print("GENOMES:", labels["phage_id"].nunique())
    print("FAMILIES:", labels["family"].nunique())
    print("CONTIGS:", len(labels))
    print("CONTIG_LENGTH:", LENGTH)
    print("CONTIGS_WITH_NON_ACGT:",
          int(labels["non_acgt_count"].gt(0).sum()))
    print("OUTPUT:", DEST)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
