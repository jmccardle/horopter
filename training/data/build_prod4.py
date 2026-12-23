# SPDX-License-Identifier: MIT
"""Next trunk data, not trained yet: build_prod3.py's streams with the label fixes of audit_fixes.py.

    python training/data/check_v2_data.py assemble --split stratified --tag v3s --bench bench.jsonl
    python training/data/build_prod4.py --bench bench.jsonl --sharc sharc_train.json
    python training/check_prod4.py --prod $HOROPTER_DATA/data/v3/prod4     # label checks

Outputs data/v3/prod4/ and data/v3/e64/ (pool "e64"); prod3 is untouched. See training/recipes/prod4.md."""
import build_prod3

if __name__ == "__main__":
    build_prod3.main(audit=True)
