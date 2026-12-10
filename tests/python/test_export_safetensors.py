"""scripts/export_safetensors.py (Day 64): the safetensors file it writes holds the engine's bytes
unchanged, under the same names and shapes. No GPU, no torch: the file is parsed by hand."""

import importlib.util
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("export_safetensors", ROOT / "scripts" / "export_safetensors.py")
export_safetensors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_safetensors)


def _engine_dir(tmp_path):
    a = bytes(range(16))            # 2 x 4 f16
    b = b"\xaa\xbb" * 3             # 3 f16
    c = b"\x01\x02\x03\x04" * 2     # 2 f32
    weights = tmp_path / "engine"
    weights.mkdir()
    # Stored out of name order, with b first, to check offsets are honoured.
    (weights / "weights.bin").write_bytes(b + a + c)
    index = [
        {"name": "model.a.weight", "shape": [2, 4], "dtype": "f16", "offset": 6, "nbytes": 16},
        {"name": "model.b.weight", "shape": [3], "dtype": "f16", "offset": 0, "nbytes": 6},
        {"name": "model.c.weight", "shape": [2], "dtype": "f32", "offset": 22, "nbytes": 8},
    ]
    (weights / "index.json").write_text(json.dumps(index), encoding="utf-8")
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (hf / "tokenizer.json").write_text("{}", encoding="utf-8")
    return weights, hf, {"model.a.weight": a, "model.b.weight": b, "model.c.weight": c}


def test_tensors_keep_their_bytes_names_and_shapes(tmp_path):
    weights, hf, expected = _engine_dir(tmp_path)
    out = tmp_path / "out"
    target = export_safetensors.export(weights, hf, out)
    data = target.read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    assert n % 8 == 0
    header = json.loads(data[8 : 8 + n])
    body = data[8 + n :]
    assert header["model.a.weight"]["shape"] == [2, 4] and header["model.a.weight"]["dtype"] == "F16"
    assert header["model.c.weight"]["dtype"] == "F32"
    for name, raw in expected.items():
        lo, hi = header[name]["data_offsets"]
        assert body[lo:hi] == raw, name
    assert len(body) == sum(len(r) for r in expected.values())
    assert (out / "config.json").exists() and (out / "tokenizer.json").exists()
    assert not (out / "generation_config.json").exists()  # absent in the source: skipped


def test_a_size_that_does_not_match_the_shape_is_refused(tmp_path):
    index = [{"name": "x", "shape": [3], "dtype": "f16", "offset": 0, "nbytes": 4}]
    try:
        export_safetensors.build_header(index)
    except ValueError as e:
        assert "x" in str(e)
    else:
        raise AssertionError("expected ValueError")
