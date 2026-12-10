"""Writes the engine's weights as a Hugging Face checkpoint (Day 64, docs/comparison.md).

    python3 scripts/export_safetensors.py ~/models/llama-3.2-1b-instruct-fp16 \\
        ~/models/llama-3.2-1b-instruct ~/models/llama-3.2-1b-instruct-fp16-hf

cuda-llm-engine keeps its weights as one weights.bin and an index.json naming each tensor (Hugging
Face names), its shape, dtype, offset and size. This copies those bytes unchanged into a
model.safetensors, and the tokenizer and config files from the Hugging Face directory beside it, so
another server (vLLM) loads exactly the weights NeuroServe serves. Pure Python, no torch: a
safetensors file is an 8-byte little-endian header length, a JSON header, then the raw tensors.
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

_DTYPES = {"f16": ("F16", 2), "bf16": ("BF16", 2), "f32": ("F32", 4)}
_COPY = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json")
_CHUNK = 64 << 20


def build_header(index: list[dict]) -> tuple[dict, list[dict]]:
    """The safetensors header for these tensors, packed in index order, and that order."""
    header: dict = {"__metadata__": {"format": "pt", "source": "neuroserve weights.bin"}}
    offset = 0
    ordered = sorted(index, key=lambda t: t["offset"])
    for t in ordered:
        if t["dtype"] not in _DTYPES:
            raise ValueError(f"{t['name']}: unsupported dtype {t['dtype']!r}")
        name, size = _DTYPES[t["dtype"]]
        expected = size
        for d in t["shape"]:
            expected *= d
        if expected != t["nbytes"]:
            raise ValueError(f"{t['name']}: {t['nbytes']} bytes for shape {t['shape']} of {t['dtype']}")
        header[t["name"]] = {"dtype": name, "shape": t["shape"], "data_offsets": [offset, offset + t["nbytes"]]}
        offset += t["nbytes"]
    return header, ordered


def export(weights_dir: Path, hf_dir: Path, out_dir: Path) -> Path:
    index = json.loads((weights_dir / "index.json").read_text(encoding="utf-8"))
    header, ordered = build_header(index)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)  # pad the header to 8 bytes, as the format recommends
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "model.safetensors"
    with (weights_dir / "weights.bin").open("rb") as src, target.open("wb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for t in ordered:
            src.seek(t["offset"])
            left = t["nbytes"]
            while left:
                chunk = src.read(min(left, _CHUNK))
                if not chunk:
                    raise ValueError(f"{t['name']}: weights.bin ends early")
                dst.write(chunk)
                left -= len(chunk)
    for name in _COPY:
        if (hf_dir / name).exists():
            shutil.copy2(hf_dir / name, out_dir / name)
    return target


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("usage: python3 scripts/export_safetensors.py WEIGHTS_DIR HF_DIR OUT_DIR", file=sys.stderr)
        return 2
    target = export(Path(argv[1]).expanduser(), Path(argv[2]).expanduser(), Path(argv[3]).expanduser())
    tensors = len(json.loads((Path(argv[1]).expanduser() / "index.json").read_text(encoding="utf-8")))
    print(f"wrote {target} ({target.stat().st_size / 2**30:.2f} GiB, {tensors} tensors)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
