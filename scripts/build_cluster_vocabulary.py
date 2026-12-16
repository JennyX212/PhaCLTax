from pathlib import Path
import pandas as pd
from Bio import SeqIO

BASE = Path("/home/xiaozhen/PhaTCL-Inference")

CLUSTER_FILE = (
    BASE / "data/reference/mmseqs/train_ref_cluster.tsv"
)

REP_FASTA = (
    BASE / "data/reference/mmseqs/train_ref_rep_seq.fasta"
)

PROTEIN_FASTA = (
    BASE / "data/reference/prodigal/train_proteins.faa"
)

OUTPUT_DIR = BASE / "data/reference/clusters"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# Step 1. 读取 MMseqs2 聚类结果
# =====================================================

df = pd.read_csv(
    CLUSTER_FILE,
    sep="\t",
    header=None,
    names=["cluster_id", "protein_id"],
    dtype=str
)

print("Cluster membership rows:", len(df))


# =====================================================
# Step 2. 检查每条蛋白质是否只属于一个簇
# =====================================================

duplicated = df["protein_id"].duplicated().sum()

assert duplicated == 0, (
    f"Found {duplicated} duplicated protein IDs"
)


# =====================================================
# Step 3. 检查原始蛋白质与聚类成员一致
# =====================================================

protein_ids = [
    rec.id
    for rec in SeqIO.parse(PROTEIN_FASTA, "fasta")
]

assert len(protein_ids) == len(set(protein_ids)), (
    "Duplicate protein IDs in reference FASTA"
)

clustered_ids = set(df["protein_id"])
original_ids = set(protein_ids)

missing = original_ids - clustered_ids
extra = clustered_ids - original_ids

assert len(missing) == 0, (
    f"Missing proteins: {len(missing)}"
)

assert len(extra) == 0, (
    f"Unknown proteins: {len(extra)}"
)

print("Reference proteins:", len(original_ids))
print("Missing proteins:", len(missing))
print("Extra proteins:", len(extra))


# =====================================================
# Step 4. 构建固定 Cluster Vocabulary
# =====================================================

cluster_ids = sorted(df["cluster_id"].unique())

vocab = pd.DataFrame({
    "cluster_index": range(len(cluster_ids)),
    "cluster_id": cluster_ids
})

vocab.to_csv(
    OUTPUT_DIR / "cluster_vocab.tsv",
    sep="\t",
    index=False
)

print("Total clusters:", len(vocab))


# =====================================================
# Step 5. 检查代表序列与 Cluster ID 一致
# =====================================================

rep_ids = {
    rec.id
    for rec in SeqIO.parse(REP_FASTA, "fasta")
}

assert rep_ids == set(cluster_ids), (
    "Representative protein IDs do not match cluster IDs"
)

print("Representative sequences:", len(rep_ids))


# =====================================================
# Step 6. 保存参考蛋白质到 Cluster 的映射
# =====================================================

df = df[["protein_id", "cluster_id"]]

df.to_csv(
    OUTPUT_DIR / "reference_protein_to_cluster.tsv",
    sep="\t",
    index=False
)


# =====================================================
# Step 7. 保存 Cluster Index 映射
# =====================================================

cluster_to_index = dict(
    zip(vocab["cluster_id"], vocab["cluster_index"])
)

df["cluster_index"] = df["cluster_id"].map(
    cluster_to_index
)

df.to_csv(
    OUTPUT_DIR / "reference_protein_to_cluster_index.tsv",
    sep="\t",
    index=False
)


print("\nFinished!")
print("Vocabulary:", OUTPUT_DIR / "cluster_vocab.tsv")
print("Protein mapping:", OUTPUT_DIR / "reference_protein_to_cluster.tsv")
print("Total clusters:", len(cluster_ids))