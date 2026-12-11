"""Runs the Node card checks when a Node runtime is available (skipped otherwise).

The checks load the real bundled card into a Node VM with a minimal DOM stand-in; this is not a real
browser validation. See tests/card_runtime/card_checks.js.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="no Node runtime on this machine")
def test_bundled_card_runtime_checks():
    result = subprocess.run(
        ["node", str(ROOT / "tests/card_runtime/card_checks.js"), str(ROOT)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-1000:]
