"""Convert released AlphaFold2 NumPy parameters to safetensors."""

import argparse
import base64
import hashlib
import io
import tarfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np

from mufold.convert.dump import write_safetensors

__all__ = ["PARAMS_MD5", "PARAMS_URL", "convert_params"]

PARAMS_URL = "https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar"
# GCS `x-goog-hash: md5=...` of the object above.
PARAMS_MD5 = "XMWaVh6AYBhilI/zbGsECw=="

# SHA-256 of each member npz, recorded on first conversion (2026-09-24).
MEMBER_SHA256: dict[str, str] = {
    "params_model_1.npz": ("f95e453e6a290ddf317ba1c9698d53fa110cf007ea979b0eae43e6ad38b4e364"),
    "params_model_1_multimer_v3.npz": ("611da8fc7478928f68de12e8b226260ef1f4ce62bcc29b008572e52f4f212959"),
    "params_model_1_ptm.npz": ("5e564f79af5bcd54ccef6e2a6bb0ff01015d01650ebc41d4575e35f0de9ecc84"),
    "params_model_2.npz": ("4da37ed3b71f08d935f913dfab0133977cd0d76ad37cd9333ff294d7fae43f87"),
    "params_model_2_multimer_v3.npz": ("51362b0844382ae0f5720c59b81dd13a43eea40fbf9995dd2573bdab88865378"),
    "params_model_2_ptm.npz": ("23645d9a82c4af2ed54cd48a7b3c1c2575dc6aa9fe931adb4d7203ca5f0dc398"),
    "params_model_3.npz": ("3cc4584dc0b0d1bdd1f7af14bd0692d00df3aa0e738d0d1b314821ad7eee4ffe"),
    "params_model_3_multimer_v3.npz": ("46d9bcad288edc7ad5a6362ee8e5f84307a69712e00e6c36b1ef9daf96ebc9ce"),
    "params_model_3_ptm.npz": ("b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415"),
    "params_model_4.npz": ("b0a78b7e18661abc6097a905f48505004e6e3993c5dc41fb6820acf56e9c1d12"),
    "params_model_4_multimer_v3.npz": ("59bdabd2d69c07fe26b37882d544acbd1b9f89f196828f4220da49e0610b572c"),
    "params_model_4_ptm.npz": ("07d0e285ad1406ce3d91a2f6633a8ce9ee99155a53d24ee7783f8fd1e89f5d3a"),
    "params_model_5.npz": ("5d261ec6e18ba87784541f5ce113570018b3338df61ae577661b6232358d47e7"),
    "params_model_5_multimer_v3.npz": ("917742be5a105d6b80f13f1f13f20459f27ec3fdcd34ea088b359f4502d6177f"),
    "params_model_5_ptm.npz": ("2f8d0bd193e7d6e837958ba92acdc3f02b23b61bf841fa043fc076ee0e1996a5"),
}


class _Digesting(io.RawIOBase):
    """A read-only stream that hashes every byte read through it."""

    def __init__(self, raw: BinaryIO) -> None:
        self.raw = raw
        self.md5 = hashlib.md5(usedforsecurity=False)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: memoryview) -> int:  # ty: ignore[incompatible-method-override]
        data = self.raw.read(len(buffer))
        self.md5.update(data)
        buffer[: len(data)] = data
        return len(data)


def _members(stream: BinaryIO) -> Iterator[tuple[str, bytes]]:
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for member in tar:
            handle = tar.extractfile(member)
            if handle is not None:
                yield member.name, handle.read()


def convert_params(
    destination: Path, *, source: Path | str = PARAMS_URL, models: set[str] | None = None
) -> dict[str, str]:
    """Write `<destination>/params_<model>.safetensors` for every model in the release."""
    remote = str(source).startswith(("http://", "https://"))
    digests: dict[str, str] = {}
    with urllib.request.urlopen(str(source)) if remote else Path(source).open("rb") as raw:
        stream = _Digesting(raw)
        buffered = io.BufferedReader(stream, buffer_size=1 << 20)
        for name, data in _members(buffered):
            if not name.endswith(".npz"):
                continue
            digest = hashlib.sha256(data).hexdigest()
            digests[name] = digest
            expected = MEMBER_SHA256.get(name)
            if expected is not None and digest != expected:
                raise ValueError(f"{name} sha256 is {digest}, expected {expected}")
            model = name.removeprefix("params_").removesuffix(".npz")
            if models is not None and model not in models:
                continue
            with np.load(io.BytesIO(data)) as npz:
                tensors = {key: np.ascontiguousarray(npz[key]) for key in npz.files}
            write_safetensors(
                tensors,
                destination / f"params_{model}.safetensors",
                {
                    "format": "alphafold2-jax/v1",
                    "model": model,
                    "source_url": PARAMS_URL,
                    "source_member": name,
                    "source_sha256": digest,
                    "n_parameters": str(sum(a.size for a in tensors.values())),
                },
            )
            print(f"wrote params_{model}.safetensors ({len(tensors)} tensors)", flush=True)
        buffered.read()  # drain the tar's end-of-archive padding into the digest
    md5 = base64.b64encode(stream.md5.digest()).decode()
    if Path(str(source)).name == Path(PARAMS_URL).name and md5 != PARAMS_MD5:
        raise ValueError(f"archive md5 is {md5}, expected {PARAMS_MD5}")
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", default=PARAMS_URL, help="release tar (path or URL)")
    parser.add_argument("--model", action="append", help="convert only this model (repeatable)")
    args = parser.parse_args()
    digests = convert_params(args.destination, source=args.source, models=set(args.model) if args.model else None)
    for name, digest in sorted(digests.items()):
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
