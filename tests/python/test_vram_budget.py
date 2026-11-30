"""The VRAM budget (Day 59, docs/gpu-memory.md): with num_pages=0 the KV pool takes the free memory
measured once the model is loaded, less the headroom, and the engine still generates correctly.
Its own module: this engine takes most of the GPU, so no other may be loaded beside it."""

import pytest

import neuroserve
from test_bindings import MODEL_DIR, needs_model, reference

MIB = 1 << 20


@pytest.fixture(scope="module")
def auto_engine():
    engine = neuroserve.Engine(str(MODEL_DIR), num_pages=0, vram_headroom_mib=512)
    yield engine
    del engine


@needs_model
def test_the_kv_pool_is_sized_from_the_free_memory(auto_engine):
    b = auto_engine.vram_budget()
    assert b["auto_sized"] and b["headroom_bytes"] == 512 * MIB
    assert b["page_bytes"] == 16 * 32 * 1024 and b["tokens_per_page"] == 16
    assert b["kv_pages"] >= 64, "not even one full sequence"
    assert b["kv_bytes"] == (b["kv_pages"] + 1) * b["page_bytes"]  # the pad page too
    # The pool takes what is free less the headroom and an allowance of 2 MiB for each of its 32
    # allocations (the driver's rounding), to within a page.
    rounding = 32 * 2 * MIB
    assert b["free_before_kv_bytes"] - b["headroom_bytes"] - rounding - b["page_bytes"] < b["kv_bytes"]
    assert b["kv_bytes"] <= b["free_before_kv_bytes"] - b["headroom_bytes"] - rounding
    # So what is left after the pool is at least the headroom, and not much more.
    assert b["headroom_bytes"] <= b["free_after_kv_bytes"] < b["headroom_bytes"] + rounding + 8 * MIB
    assert b["weights_bytes"] > 2000 * MIB and b["workspace_bytes"] > 0
    assert "KV pool sized from the free memory" in b["table"] and f"{b['kv_pages']} pages" in b["table"]
    assert auto_engine.kv_stats()["total_pages"] == b["kv_pages"]
    assert auto_engine.memory()["owners"]["kv"]["external_bytes"] == b["kv_bytes"]


@needs_model
def test_an_auto_sized_engine_generates_correctly(auto_engine):
    for i in range(3):
        prompt, expected = reference(i)
        assert auto_engine.run(prompt, len(expected)).tokens == expected, f"reference {i}"


def test_negative_sizes_are_refused():
    with pytest.raises(ValueError, match="num_pages"):
        neuroserve.Engine("/nonexistent", num_pages=-1)
    with pytest.raises(ValueError, match="vram_headroom_mib"):
        neuroserve.Engine("/nonexistent", vram_headroom_mib=-1)
