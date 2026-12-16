"""Synthetic checks only. Never start R or access SICdb."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication"))
from prepare_sicdb_reference import prepare_data


def test_timing_input_scaling():
    row = np.arange(1872)
    data = pd.DataFrame(dict(ID=row % 50, Time=row // 50,
                             log_creatinine=np.sin(row), log_lactate=np.cos(row)))
    columns = ["log_lactate", "log_creatinine"]
    stats = data[columns].agg(["mean", "std"]).rename(index={"std": "sd"}).to_dict()
    result = prepare_data(data, stats)
    assert result.ID.is_monotonic_increasing
    np.testing.assert_allclose(result.Time01, result.Time / 72)
    np.testing.assert_allclose(result[columns].mean(), [0, 0], atol=1e-14)
    np.testing.assert_allclose(result[columns].std(), [1, 1])
    with pytest.raises(ValueError, match="50-stay"):
        prepare_data(data.iloc[1:], stats)
    stats["log_lactate"]["mean"] += 0.001
    with pytest.raises(ValueError, match="scaling"):
        prepare_data(data, stats)
