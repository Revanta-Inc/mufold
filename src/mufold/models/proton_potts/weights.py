from pathlib import Path

REVISION = "09682abfa7d20e0abcdeea0490b7a4b1c190aee3"
SHA256 = "a39872250c0b8eb4c0b4cb6472a6edad0d6f6134a50c28b611386e83c592fe7b"
SOURCE = Path("vendor/ProtonPottsMPNN/checkpoints/potts_v6_afdb_edge_his0.3_acid0.06/epoch-0125.ckpt")
FILENAME = "proton_potts_v6.safetensors"


def expected_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {}

    def linear(name: str, out: int, inp: int, bias: bool = True) -> None:
        shapes[f"{name}.weight"] = (out, inp)
        if bias:
            shapes[f"{name}.bias"] = (out,)

    def norm(name: str) -> None:
        shapes[f"{name}.weight"] = (128,)
        shapes[f"{name}.bias"] = (128,)

    graph = "graph_featurization_module"
    linear(f"{graph}.positional_embedding.embed_positional_features", 16, 66)
    linear(f"{graph}.edge_embedding", 128, 416, False)
    norm(f"{graph}.edge_norm")
    linear("W_e", 128, 128)
    shapes["W_s.weight"] = (30, 128)
    linear("W_out", 30, 128)
    linear("etab_out", 900, 128)
    for kind in ("encoder", "decoder"):
        for i in range(3):
            p = f"{kind}_layers.{i}"
            linear(f"{p}.W1", 128, 384 if kind == "encoder" else 512)
            for name in ("W2", "W3"):
                linear(f"{p}.{name}", 128, 128)
            norm(f"{p}.norm1")
            norm(f"{p}.norm2")
            linear(f"{p}.dense.W_in", 512, 128)
            linear(f"{p}.dense.W_out", 128, 512)
            if kind == "encoder":
                linear(f"{p}.W11", 128, 384)
                linear(f"{p}.W12", 128, 128)
                linear(f"{p}.W13", 128, 128)
                norm(f"{p}.norm3")
    return shapes


def validate_weights(params: dict) -> None:
    expected = expected_shapes()
    missing = sorted(expected.keys() - params.keys())
    unexpected = sorted(params.keys() - expected.keys())
    wrong = [
        f"{k}: {params[k].shape} != {shape}"
        for k, shape in expected.items()
        if k in params and params[k].shape != shape
    ]
    if missing or unexpected or wrong:
        raise ValueError(f"Checkpoint mismatch: missing={missing}; unexpected={unexpected}; shapes={wrong}")
