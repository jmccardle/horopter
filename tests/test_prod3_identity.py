# SPDX-License-Identifier: MIT
"""Rebuild data/v3/prod3 and compare it with a reference build. Skipped unless the (unshipped) inputs are given:
HOROPTER_PROD3_REF (reference prod3 dir), HOROPTER_BENCH (E37 bench.jsonl), HOROPTER_SHARC (sharc_train.json)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ENV = ("HOROPTER_PROD3_REF", "HOROPTER_BENCH", "HOROPTER_SHARC")


@pytest.mark.skipif(not all(os.environ.get(k) for k in ENV), reason="prod3 reference inputs not set")
def test_prod3_byte_identical(tmp_path):
    script = Path(__file__).resolve().parents[1] / "training/check_prod3.py"
    r = subprocess.run([sys.executable, str(script), "--reference", os.environ["HOROPTER_PROD3_REF"], "--bench",
                        os.environ["HOROPTER_BENCH"], "--sharc", os.environ["HOROPTER_SHARC"], "--work", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
