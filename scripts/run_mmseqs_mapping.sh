#!/usr/bin/env bash
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORIGINAL="$PROJECT/data/contigs"
REFERENCE="$PROJECT/data/reference/search_db/train_proteins_db"

cd "$PROJECT"

for length in 2000 5000 10000; do
    for split in final_train test; do

        echo "========================================"
        echo "Processing ${length} bp / ${split}"
        echo "========================================"

        input_faa="$ORIGINAL/$length/$split/proteins.faa"
        output_dir="$PROJECT/data/contigs/$length/$split"

        mkdir -p "$output_dir"

        mmseqs createdb \
            "$input_faa" \
            "$output_dir/query_db"

        mmseqs search \
            "$output_dir/query_db" \
            "$REFERENCE" \
            "$output_dir/search_result" \
            "$output_dir/tmp" \
            --min-seq-id 0.2 \
            -c 0.5 \
            --cov-mode 0 \
            --threads 16

        mmseqs convertalis \
            "$output_dir/query_db" \
            "$REFERENCE" \
            "$output_dir/search_result" \
            "$output_dir/search_hits.tsv" \
            --format-output "query,target,fident,alnlen,evalue,bits"

        echo "Finished: ${length} bp / ${split}"

    done
done

echo "All MMseqs2 mappings completed."