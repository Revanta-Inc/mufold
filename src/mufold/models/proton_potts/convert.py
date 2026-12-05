"""Convert a Proton-Potts checkpoint without importing PyTorch."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from mufold.convert.torchzip import read_torch_zip
from mufold.models.proton_potts.weights import FILENAME, REVISION, SHA256, SOURCE, validate_weights


def convert(source: str | Path = SOURCE, output: str | Path = Path("weights/proton_potts") / FILENAME) -> Path:
    source, output = Path(source), Path(output)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Released checkpoint SHA-256 mismatch: {digest} != {SHA256}")
    params = read_torch_zip(source, lambda checkpoint: checkpoint["model"])
    validate_weights(params)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.astype(np.float32) for k, v in params.items()},
        str(output),
        metadata={"source_sha256": digest, "revision": REVISION, "vocabulary": "v6"},
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=Path("weights/proton_potts") / FILENAME)
    args = parser.parse_args()
    print(convert(args.source, args.output))


if __name__ == "__main__":
    main()
