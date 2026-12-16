from pathlib import Path
from Bio import SeqIO
import subprocess
import tempfile
import shutil

BASE = Path("/home/xiaozhen/PhaTCL-Inference")

INPUT_FASTA = BASE / "data/reference/train_genomes.fasta"

OUTPUT_DIR = BASE / "data/reference/prodigal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FAA = OUTPUT_DIR / "train_proteins.faa"
OUTPUT_MAP = OUTPUT_DIR / "protein_to_genome.tsv"

protein_count = 0
genome_count = 0

with open(OUTPUT_FAA, "w") as faa_out, \
     open(OUTPUT_MAP, "w") as map_out:

    map_out.write("protein_id\tgenome_id\n")

    for record in SeqIO.parse(INPUT_FASTA, "fasta"):

        genome_id = record.id
        genome_count += 1

        with tempfile.TemporaryDirectory() as tmp:

            tmp = Path(tmp)

            genome_fasta = tmp / "genome.fasta"
            protein_faa = tmp / "proteins.faa"

            SeqIO.write(record, genome_fasta, "fasta")

            subprocess.run(
                [
                    "prodigal",
                    "-i", str(genome_fasta),
                    "-a", str(protein_faa),
                    "-p", "meta",
                    "-q"
                ],
                check=True
            )

            if not protein_faa.exists():
                continue

            for protein in SeqIO.parse(protein_faa, "fasta"):

                protein_count += 1

                new_id = f"REFP_{protein_count:09d}"

                faa_out.write(
                    f">{new_id}\n{str(protein.seq)}\n"
                )

                map_out.write(
                    f"{new_id}\t{genome_id}\n"
                )

        if genome_count % 100 == 0:
            print(
                f"Processed {genome_count} genomes, "
                f"{protein_count} proteins",
                flush=True
            )

print("Finished.")
print("Genomes:", genome_count)
print("Proteins:", protein_count)
print("Protein FASTA:", OUTPUT_FAA)
print("Mapping:", OUTPUT_MAP)