#!/usr/bin/env bash
set -euo pipefail

BASE="/home/xiaozhen/PhaTCL-Inference"
OUT="${BASE}/data/family_expansion/mapping/10000/train"
DB="${BASE}/data/family_expansion/reference/search_db/train_proteins_db"

if [[ ! -f "${OUT}/query_db.dbtype" || ! -f "${DB}.dbtype" ]]; then
    echo "ERROR: Query or reference database missing."
    exit 1
fi

if [[ -e "${OUT}/search_hits.tsv" ]]; then
    echo "ERROR: search_hits.tsv already exists."
    exit 1
fi

mmseqs search \
    "${OUT}/query_db" \
    "${DB}" \
    "${OUT}/search_result" \
    "${OUT}/tmp" \
    --min-seq-id 0.2 \
    -c 0.5 \
    --cov-mode 0 \
    --threads 16

mmseqs convertalis \
    "${OUT}/query_db" \
    "${DB}" \
    "${OUT}/search_result" \
    "${OUT}/search_hits.tsv.partial" \
    --format-output query,target,fident,alnlen,evalue,bits \
    --threads 16

if [[ ! -s "${OUT}/search_hits.tsv.partial" ]]; then
    echo "ERROR: Empty search hit table."
    exit 1
fi

mv "${OUT}/search_hits.tsv.partial" "${OUT}/search_hits.tsv"

echo "STATUS: PASS"
df -h "${OUT}"
