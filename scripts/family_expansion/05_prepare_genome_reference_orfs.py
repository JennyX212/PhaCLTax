#!/usr/bin/env python3
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import json

import pandas as pd
from Bio import SeqIO

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/family_expansion"
DEST = DATA / "reference/prodigal"


def normalize(value):
    import re
    return re.sub(r"\.\d+$", "", str(value).strip())


def main():
    if DEST.exists():
        raise FileExistsError(DEST)

    genomes = {}
    for rec in SeqIO.parse(
        str(DATA / "raw/selected_40_genomes.fasta"), "fasta"
    ):
        key = normalize(rec.id)
        if key in genomes:
            raise ValueError("Duplicate selected genome: " + key)
        genomes[key] = rec
    if len(genomes) != 3449:
        raise ValueError("Expected 3449 selected genomes")

    old_map = pd.read_csv(
        ROOT / "data/reference/prodigal/protein_to_genome.tsv",
        sep="\t", dtype=str
    )
    if old_map[["protein_id", "genome_id"]].isna().any().any():
        raise ValueError("Missing reference mapping")
    if old_map["protein_id"].duplicated().any():
        raise ValueError("Duplicate old protein IDs")
    protein_parent = dict(zip(old_map["protein_id"], old_map["genome_id"]))

    # Verify local original sequences for genomes whose ORFs will be reused.
    reusable_keys = {
        normalize(gid) for gid in old_map["genome_id"]
    } & set(genomes)
    verified = set()
    for rec in SeqIO.parse(
        str(ROOT / "data/genomes/sequence_2784.fasta"), "fasta"
    ):
        key = normalize(rec.id)
        if key in reusable_keys:
            if str(rec.seq).upper() != str(genomes[key].seq).upper():
                raise ValueError("Changed genome sequence: " + key)
            verified.add(key)
    if verified != reusable_keys:
        raise ValueError("Cannot verify all reusable genome sequences")

    spec = importlib.util.spec_from_file_location(
        "query_preparation", ROOT / "scripts/prepare_query.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    DEST.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".genome_orfs_", dir=DEST.parent) as td:
        tmp = Path(td)
        covered = set()
        seen = set()
        n_reused = 0
        n_new = 0

        with (tmp / "train_proteins.faa").open("w") as faa, \
             (tmp / "protein_to_genome.tsv").open("w") as mapping, \
             (tmp / "protein_provenance.tsv").open("w") as provenance:

            mapping.write("protein_id\tgenome_id\n")
            provenance.write("protein_id\toriginal_protein_id\tsource\n")

            def write_protein(rec, genome_id, source, number):
                pid = f"REFP_{number:09d}"
                faa.write(f">{pid}\n{str(rec.seq)}\n")
                mapping.write(f"{pid}\t{genome_id}\n")
                provenance.write(f"{pid}\t{rec.id}\t{source}\n")

            for rec in SeqIO.parse(
                str(ROOT / "data/reference/prodigal/train_proteins.faa"),
                "fasta"
            ):
                if rec.id in seen or rec.id not in protein_parent:
                    raise ValueError("Invalid old protein ID: " + rec.id)
                seen.add(rec.id)
                key = normalize(protein_parent[rec.id])
                if key not in genomes:
                    continue
                covered.add(key)
                n_reused += 1
                write_protein(
                    rec, genomes[key].id, "reused_old_reference", n_reused
                )

            if seen != set(protein_parent):
                raise ValueError("Old protein FASTA/mapping mismatch")

            missing_keys = sorted(set(genomes) - covered)
            missing_fasta = tmp / "missing_genomes.fasta"
            SeqIO.write(
                [genomes[key] for key in missing_keys],
                str(missing_fasta), "fasta"
            )

            print("REUSED_GENOMES:", len(covered), flush=True)
            print("REUSED_PROTEINS:", n_reused, flush=True)
            print("GENOMES_REQUIRING_ORF_PREDICTION:",
                  len(missing_keys), flush=True)

            if missing_keys:
                new_faa = tmp / "new_proteins.faa"
                new_map = tmp / "new_protein_to_genome.tsv"
                helper.make_proteins(
                    missing_fasta, new_faa, new_map, tmp
                )
                table = pd.read_csv(new_map, sep="\t", dtype=str)
                parents = dict(zip(table["protein_id"], table["contig_id"]))
                for rec in SeqIO.parse(str(new_faa), "fasta"):
                    n_new += 1
                    gid = parents[rec.id]
                    covered.add(normalize(gid))
                    write_protein(
                        rec, gid, "new_prodigal_meta", n_reused + n_new
                    )

            no_orfs = sorted(set(genomes) - covered)
            pd.DataFrame({
                "genome_id": [genomes[key].id for key in no_orfs]
            }).to_csv(tmp / "genomes_without_orfs.csv", index=False)

        # Remove reproducible intermediates after successful combination.
        for name in [
            "missing_genomes.fasta", "new_proteins.faa",
            "new_protein_to_genome.tsv"
        ]:
            path = tmp / name
            if path.exists():
                path.unlink()

        (tmp / "reference_orf_manifest.json").write_text(
            json.dumps({
                "selected_genomes": len(genomes),
                "reused_proteins": n_reused,
                "new_proteins": n_new,
                "genomes_without_orfs": len(no_orfs),
                "new_prediction_mode": "Prodigal meta",
                "excluded_accession": "JAEILC010000038",
            }, indent=2),
            encoding="utf-8"
        )
        tmp.rename(DEST)

    print("TOTAL_REFERENCE_PROTEINS:", n_reused + n_new)
    print("GENOMES_WITHOUT_ORFS:", len(no_orfs))
    print("OUTPUT:", DEST)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
