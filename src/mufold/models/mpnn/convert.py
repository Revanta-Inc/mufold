"""Convert ProteinMPNN, LigandMPNN, and packing checkpoints without importing PyTorch."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from mufold.convert.torchzip import read_torch_zip
from mufold.models.mpnn.alphabet import LEGACY_ALPHABET, RESTYPE_ALPHABET

__all__ = ["convert_legacy_checkpoint", "legacy_to_foundry"]

LEGACY_ORDER = (
    "Ca-Ca",
    "N-N",
    "C-C",
    "O-O",
    "Cb-Cb",
    "Ca-N",
    "Ca-C",
    "Ca-O",
    "Ca-Cb",
    "N-C",
    "N-O",
    "N-Cb",
    "Cb-C",
    "Cb-O",
    "O-C",
    "N-Ca",
    "C-Ca",
    "O-Ca",
    "Cb-Ca",
    "C-N",
    "O-N",
    "Cb-N",
    "C-Cb",
    "O-Cb",
    "C-O",
)
NEW_ORDER = tuple(f"{a}-{b}" for a in ("N", "Ca", "C", "O", "Cb") for b in ("N", "Ca", "C", "O", "Cb"))


def _rename(key: str) -> str:
    prefixes = (
        (
            "features.embeddings.linear.",
            "graph_featurization_module.positional_embedding.embed_positional_features.",
        ),
        ("features.edge_embedding.", "graph_featurization_module.edge_embedding."),
        ("features.norm_edges.", "graph_featurization_module.edge_norm."),
        ("context_encoder_layers.", "protein_ligand_context_encoder_layers."),
        ("y_context_encoder_layers.", "ligand_context_encoder_layers."),
        ("features.node_project_down.", "graph_featurization_module.node_embedding."),
        ("features.norm_nodes.", "graph_featurization_module.node_norm."),
        ("features.type_linear.", "graph_featurization_module.embed_atom_type_features."),
        ("features.y_nodes.", "graph_featurization_module.ligand_subgraph_node_embedding."),
        ("features.y_edges.", "graph_featurization_module.ligand_subgraph_edge_embedding."),
        ("features.norm_y_edges.", "graph_featurization_module.ligand_subgraph_edge_norm."),
        ("features.norm_y_nodes.", "graph_featurization_module.ligand_subgraph_node_norm."),
        ("W_v.", "W_protein_to_ligand_edges_embed."),
        ("W_c.", "W_protein_encoding_embed."),
        ("W_nodes_y.", "W_ligand_nodes_embed."),
        ("W_edges_y.", "W_ligand_edges_embed."),
        ("V_C.", "W_final_context_embed."),
        ("V_C_norm.", "final_context_norm."),
    )
    for old, new in prefixes:
        if key.startswith(old):
            return new + key[len(old) :]
    return key


def legacy_to_foundry(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    converted = {_rename(name): value.copy() for name, value in weights.items()}
    for key in (
        "graph_featurization_module.embed_atom_type_features.weight",
        "graph_featurization_module.ligand_subgraph_node_embedding.weight",
    ):
        if key in converted:
            converted[key] = np.concatenate((converted[key][:, :119], converted[key][:, 120:]), axis=1)
    key = "graph_featurization_module.edge_embedding.weight"
    weight = converted[key]
    order = [LEGACY_ORDER.index(pair) for pair in NEW_ORDER]
    converted[key] = np.concatenate(
        (
            weight[:, :16],
            weight[:, 16:].reshape(weight.shape[0], 25, 16)[:, order].reshape(weight.shape[0], 400),
        ),
        axis=1,
    )
    order = [LEGACY_ALPHABET.index(aa) for aa in RESTYPE_ALPHABET]
    for key in ("W_s.weight", "W_out.weight", "W_out.bias"):
        converted[key] = converted[key][order]
    return converted


def convert_legacy_checkpoint(source: str | Path, target: str | Path) -> None:
    """Read a torch zip without torch and write foundry-name safetensors."""
    source = Path(source)
    target = Path(target)
    legacy = read_torch_zip(source, lambda checkpoint: checkpoint["model_state_dict"])
    converted = legacy_to_foundry(legacy)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(converted, str(target), metadata={"source": source.name})


def main() -> None:
    presets = {
        "protein": ("vendor/ProteinMPNN/vanilla_model_weights/v_48_020.pt", "protein_mpnn_v_48_020", None),
        "soluble": ("vendor/ProteinMPNN/soluble_model_weights/v_48_020.pt", "soluble_mpnn_v_48_020", None),
        "ligand": ("weights/mpnn/ligandmpnn_v_32_010_25.pt", "ligand_mpnn_v_32_010_25", None),
        "ca": ("vendor/ProteinMPNN/ca_model_weights/v_48_020.pt", "ca_protein_mpnn_v_48_020", 123),
        "packer": ("weights/mpnn/ligandmpnn_sc_v_32_002_16.pt", "ligandmpnn_sc_v_32_002_16", 215),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["all", *presets], nargs="?", default="all")
    parser.add_argument("--source", type=Path, help="Override the selected model's input checkpoint")
    parser.add_argument("--output", type=Path, help="Override the selected model's output safetensors path")
    args = parser.parse_args()
    if args.model == "all" and (args.source is not None or args.output is not None):
        parser.error("--source and --output require a single model")
    for name in presets if args.model == "all" else [args.model]:
        default_source, stem, count = presets[name]
        source = args.source or Path(default_source)
        target = args.output or Path("weights/mpnn") / f"{stem}.safetensors"
        if count is None:
            convert_legacy_checkpoint(source, target)
        else:
            params = read_torch_zip(source, lambda checkpoint: checkpoint["model_state_dict"])
            if len(params) != count:
                raise ValueError(f"expected {count} {name} tensors, got {len(params)}")
            target.parent.mkdir(parents=True, exist_ok=True)
            save_file(params, str(target), metadata={"source": source.name})
        print(target)


if __name__ == "__main__":
    main()
