#!/usr/bin/env bash
set -euo pipefail

BASE="/home/xiaozhen/PhaTCL-Inference"
REF="${BASE}/data/family_expansion/reference"

INPUT="${REF}/prodigal/train_proteins.faa"
OUTDIR="${REF}/mmseqs"
PREFIX="${OUTDIR}/train_ref"
TMP="${REF}/tmp/mmseqs_cluster"
DBDIR="${REF}/search_db"
DB="${DBDIR}/train_proteins_db"

THREADS=16

command -v mmseqs >/dev/null

if [[ ! -s "${INPUT}" ]]; then
    echo "ERROR: Reference protein FASTA not found."
    exit 1
fi

mkdir -p "${OUTDIR}" "${REF}/tmp" "${DBDIR}"

shopt -s nullglob
existing=( "${PREFIX}"* "${DB}"* )
shopt -u nullglob

if (( ${#existing[@]} > 0 )); then
    echo "ERROR: Existing outputs detected; refusing to overwrite."
    printf '%s\n' "${existing[@]}"
    exit 1
fi

if [[ -e "${TMP}" ]]; then
    echo "ERROR: Clustering temporary directory already exists."
    exit 1
fi

echo "===== CLUSTER FULL-GENOME REFERENCE PROTEINS ====="

mmseqs easy-cluster \
    "${INPUT}" \
    "${PREFIX}" \
    "${TMP}" \
    --min-seq-id 0.2 \
    -c 0.5 \
    --cov-mode 0 \
    --threads "${THREADS}"

for file in \
    "${PREFIX}_cluster.tsv" \
    "${PREFIX}_rep_seq.fasta" \
    "${PREFIX}_all_seqs.fasta"
do
    if [[ ! -s "${file}" ]]; then
        echo "ERROR: Missing cluster output: ${file}"
        exit 1
    fi
done

echo "===== BUILD SEARCH DATABASE ====="

# Search against all reference proteins, not only cluster representatives.
mmseqs createdb "${INPUT}" "${DB}"

if [[ ! -s "${DB}.dbtype" ]]; then
    echo "ERROR: Search database creation failed."
    exit 1
fi

echo "CLUSTER_MEMBERSHIP: ${PREFIX}_cluster.tsv"
echo "SEARCH_DATABASE: ${DB}"
echo "STATUS: PASS"
