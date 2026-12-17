"""Fast contract checks for the isolated F02.4 benchmark, without timing thresholds."""

import pytest

from benchmarks.mapping_scale import START, analytics, populate, reads
from quantlab.infrastructure.registry import Registry


def test_scale_fixture_uses_real_identities_and_equivalent_projections(tmp_path):
    fixture = populate(tmp_path, 5)
    counts = fixture["check"]["counts"]
    assert counts["strategies"] == 5
    assert counts["windows"] == 140
    assert counts["signals"] == counts["reports"] == counts["evaluations"] == 500
    assert reads(tmp_path, 5, 1)["known_500"]["n"] == 1
    summary = analytics(tmp_path, 500, 1)
    assert summary["days"] == 1 and summary["parquet_bytes"] > 0
    with pytest.raises(FileExistsError):
        populate(tmp_path, 5)
    store = Registry(tmp_path)
    assert store.windows("scale", "1m", START, START + 1, 1, 0)[0]["evaluations"] == 5
