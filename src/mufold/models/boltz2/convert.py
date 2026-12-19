"""Convert Boltz-2 checkpoints to safetensors."""

import argparse
from pathlib import Path

import numpy as np

from mufold.convert.dump import MAX_SHARD_BYTES, convert_torch_to_safetensors

__all__ = [
    "AFFINITY_PREFIXES",
    "BOLTZ2_AFF_SHA256",
    "BOLTZ2_CONF_SHA256",
    "convert_affinity",
    "convert_conf",
]

# Hugging Face's published SHA-256s (boltz-community/boltz-2, LFS oids).
BOLTZ2_CONF_SHA256 = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"
BOLTZ2_AFF_SHA256 = "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e"

AFFINITY_PREFIXES = ("affinity_module1.", "affinity_module2.")


def convert_conf(
    source: Path,
    destination: Path,
    *,
    expected_sha256: str | None = BOLTZ2_CONF_SHA256,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, np.ndarray]:
    """Write the structure + confidence weights (sharded when > ``max_shard_bytes``); returns them for reuse."""
    return convert_torch_to_safetensors(
        source,
        destination,
        lambda ckpt: ckpt["state_dict"],
        expected_sha256=expected_sha256,
        strip_prefix="",
        format_name="boltz2-jax/v1",
        max_shard_bytes=max_shard_bytes,
    )


def convert_affinity(
    source: Path,
    destination: Path,
    conf: dict[str, np.ndarray],
    *,
    expected_sha256: str | None = BOLTZ2_AFF_SHA256,
    max_shard_bytes: int = MAX_SHARD_BYTES,
) -> dict[str, np.ndarray]:
    """Write the two affinity heads, after checking every other tensor is conf's."""
    shared_count = 0

    def extract_heads(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        nonlocal shared_count
        heads = {k: v for k, v in tensors.items() if k.startswith(AFFINITY_PREFIXES)}
        rest = {k: v for k, v in tensors.items() if k not in heads}
        missing = sorted(rest.keys() - conf.keys())
        differ = sorted(k for k in rest.keys() & conf.keys() if not np.array_equal(rest[k], conf[k]))
        if missing or differ:
            raise ValueError(
                f"{source.name} is not the conf model plus affinity heads: "
                f"{len(missing)} keys absent from conf (e.g. {missing[:3]}), "
                f"{len(differ)} tensors differ (e.g. {differ[:3]})"
            )
        shared_count = len(rest)
        return heads

    return convert_torch_to_safetensors(
        source,
        destination,
        lambda ckpt: ckpt["state_dict"],
        expected_sha256=expected_sha256,
        strip_prefix="",
        format_name="boltz2-jax/v1",
        transform=extract_heads,
        metadata=lambda _t, _d: {"shared_with_conf": str(shared_count)},
        max_shard_bytes=max_shard_bytes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory holding boltz2_{conf,aff}.ckpt")
    parser.add_argument("destination", type=Path, help="output directory")
    parser.add_argument("--no-verify", action="store_true", help="skip the SHA-256 checks")
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=MAX_SHARD_BYTES,
        help="maximum bytes per shard (default 450 MiB)",
    )
    args = parser.parse_args()
    conf_sha = None if args.no_verify else BOLTZ2_CONF_SHA256
    aff_sha = None if args.no_verify else BOLTZ2_AFF_SHA256
    conf = convert_conf(
        args.cache / "boltz2_conf.ckpt",
        args.destination / "boltz2_conf.safetensors",
        expected_sha256=conf_sha,
        max_shard_bytes=args.max_shard_bytes,
    )
    print(f"conf: {len(conf)} tensors, {sum(a.size for a in conf.values()) / 1e6:.2f}M")
    heads = convert_affinity(
        args.cache / "boltz2_aff.ckpt",
        args.destination / "boltz2_affinity.safetensors",
        conf,
        expected_sha256=aff_sha,
        max_shard_bytes=args.max_shard_bytes,
    )
    print(f"affinity heads: {len(heads)} tensors, {sum(a.size for a in heads.values()) / 1e6:.2f}M")


if __name__ == "__main__":
    main()
