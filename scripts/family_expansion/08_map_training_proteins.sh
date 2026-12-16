#!/usr/bin/env bash
set -euo pipefail

BASE="/home/xiaozhen/PhaTCL-Inference"
REF="${BASE}/data/family_expansion/reference"
INPUT="${REF}/orfs/train_proteins.faa"
DB="${REF}/search_db/train_proteins_db"
OUT="${BASE}/data/family_expansion/mapping/10000/train"
THREADS=16

if [[ ! -s "${INPUT}" || ! -s "${DB}.dbtype" ]]; then
    echo "ERROR: Query proteins or reference database missing."
    exit 1
fi

if [[ -e "${OUT}" ]]; then
    echo "ERROR: Mapping output directory already exists."
    exit 1
fi

mkdir -p "${OUT}"

mmseqs createdb \
    "${INPUT}" \
    "${OUT}/query_db"

mmseqs search \
    "${OUT}/query_db" \
    "${DB}" \
    "${OUT}/search_result" \
    "${OUT}/tmp" \
    --min-seq-id 0.2 \
    -c 0.5 \
    --cov-mode 0 \
    --threads "${THREADS}"

mmseqs convertalis \
    "${OUT}/query_db" \
    "${DB}" \
    "${OUT}/search_result" \
    "${OUT}/search_hits.tsv" \
    --format-output query,target,fident,alnlen,evalue,bits \
    --threads "${THREADS}"

if [[ ! -f "${OUT}/search_hits.tsv" ]]; then
    echo "ERROR: Search hit table missing."
    exit 1
fi

echo "SEARCH_HITS: ${OUT}/search_hits.tsv"
echo "STATUS: PASS"
