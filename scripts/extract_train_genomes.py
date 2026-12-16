from pathlib import Path
from Bio import SeqIO

PROJECT = Path(__file__).resolve().parents[1]

SOURCE_FASTA = PROJECT / "data/genomes/sequence_2784.fasta"

TRAIN_IDS = PROJECT / "data/splits/genome_disjoint/train_ids.txt"
TEST_IDS = PROJECT / "data/splits/genome_disjoint/test_ids.txt"

OUTPUT = Path(
    PROJECT / "data/reference/train_genomes.fasta"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def load_ids(path):
    with open(path) as f:
        return [
            line.strip()
            for line in f
            if line.strip()
        ]


train_ids = load_ids(TRAIN_IDS)
test_ids = load_ids(TEST_IDS)

train_set = set(train_ids)
test_set = set(test_ids)

# 检查重复 ID
assert len(train_ids) == len(train_set), "训练集存在重复 ID"
assert len(test_ids) == len(test_set), "测试集存在重复 ID"

# 检查是否存在交集
overlap = train_set & test_set

assert len(overlap) == 0, (
    f"Train/Test genome overlap: {len(overlap)}"
)

print("Train genomes:", len(train_set))
print("Test genomes:", len(test_set))
print("Overlap:", len(overlap))


# 提取完整基因组
records = []

for rec in SeqIO.parse(SOURCE_FASTA, "fasta"):

    if rec.id in train_set:
        records.append(rec)


found_ids = {rec.id for rec in records}

# 检查是否全部找到
missing = train_set - found_ids

assert len(missing) == 0, (
    f"Missing training genomes: {len(missing)}"
)

assert len(records) == len(train_set), (
    "FASTA 中存在重复的训练基因组 ID"
)

# 保存
SeqIO.write(records, OUTPUT, "fasta")

print("Saved:", OUTPUT)
print("Extracted genomes:", len(records))