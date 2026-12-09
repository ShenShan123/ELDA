from types import SimpleNamespace

from scripts.run_sourcenet_v61_free_run_pilot import _build_cell_output_sources


def test_materializes_every_liberty_output_as_a_distinct_source():
    pin_specs = {
        "DFF_X1": SimpleNamespace(outputs=["Q", "QN"]),
        "HA_X1": SimpleNamespace(outputs=["S", "CO"]),
        "INV_X1": SimpleNamespace(outputs=["ZN"]),
    }
    sources, by_cell = _build_cell_output_sources(
        ["DFF_X1", "HA_X1", "INV_X1"], pin_specs
    )

    assert [source["pin"] for source in sources] == ["Q", "QN", "S", "CO", "ZN"]
    assert by_cell == {0: [0, 1], 1: [2, 3], 2: [4]}
    assert all(source["budget"] == 0 for source in sources)


def test_unknown_output_fallback_still_preserves_cell_coverage():
    sources, by_cell = _build_cell_output_sources(["UNKNOWN"], {})

    assert by_cell == {0: [0]}
    assert sources[0]["pin"] == "__UNKNOWN__"
