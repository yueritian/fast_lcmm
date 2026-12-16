"""Distribution encoding and saved-fit provenance checks."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replication"))
from encoding_provenance import previous_bytes
from release_source import verify_fitting_reference


def test_python_package_is_ascii():
    for path in (ROOT / "src/fast_lcmm").rglob("*.py"):
        data = path.read_bytes()
        assert data.isascii(), path
        compile(data, str(path), "exec")


def test_previous_fits_use_verified_sources():
    for name in ("CURRENT_RELEASE_SOURCE.json",
                 "evidence/release_1_2_1_20261202/RELEASE_SOURCE.json",
                 "evidence/release_1_2_2_20261211/RELEASE_SOURCE.json"):
        manifest = json.loads((ROOT / "replication" / name).read_bytes())
        result = verify_fitting_reference(manifest["engine_sha256"], ROOT)
        assert result["numerical_fitting_sources_match"]
        assert result["encoding_differences"]


def test_different_source_is_not_an_encoding_change():
    path = "src/fast_lcmm/_fit.py"
    with pytest.raises(ValueError, match="checksum"):
        previous_bytes(path, (ROOT / path).read_bytes() + b"changed = True", ROOT)
