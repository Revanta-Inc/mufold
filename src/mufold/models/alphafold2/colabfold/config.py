import dataclasses
from collections.abc import Mapping
from typing import Literal

import numpy as np

from mufold.models.alphafold2.config import Config, is_multimer
from mufold.models.alphafold2.config import model_config as deepmind_config

__all__ = [
    "DEFAULT_MSA",
    "MsaLimits",
    "compiled_model",
    "fuse_params",
    "model_config",
    "model_type",
    "msa_limits",
]

type ModelType = Literal["alphafold2_ptm", "alphafold2_multimer_v3"]

# batch.run(): (max_seq, max_extra_seq) defaults per model type.
DEFAULT_MSA: dict[str, tuple[int, int]] = {
    "alphafold2_ptm": (512, 5120),
    "alphafold2_multimer_v3": (508, 2048),
}
_TRIMUL_SCOPES = (
    "evoformer_iteration",
    "extra_msa_stack",
    "template_embedding/single_template_embedding/template_embedding_iteration",
    "template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state",
)


def model_type(name: str) -> ModelType:
    if name.endswith("_multimer_v3"):
        return "alphafold2_multimer_v3"
    if name.endswith("_ptm"):
        return "alphafold2_ptm"
    raise ValueError(f"the ColabFold profile covers model_N_ptm and model_N_multimer_v3, not {name!r}")


def compiled_model(name: str, *, use_templates: bool = False) -> str:
    number = int(name.split("_")[1])
    if model_type(name) == "alphafold2_multimer_v3":
        return "model_3_multimer_v3"
    if use_templates and number in (1, 2):
        return "model_1_ptm"
    return "model_3_ptm"


def model_config(
    name: str,
    *,
    use_templates: bool = False,
    max_seq: int | None = None,
    max_extra_seq: int | None = None,
    recycling_steps: int | None = None,
    calc_extra_ptm: bool = False,
    use_bfloat16: bool = True,
) -> Config:
    compiled = compiled_model(name, use_templates=use_templates)
    data = deepmind_config(compiled).to_dict()
    model = data["model"]
    evo = model["embeddings_and_evoformer"]
    for which in ("incoming", "outgoing"):
        evo["evoformer"][f"triangle_multiplication_{which}"]["fuse_projection_weights"] = True
        if is_multimer(compiled) or compiled == "model_1_ptm":
            pair_stack = evo["template"]["template_pair_stack"]
            pair_stack[f"triangle_multiplication_{which}"]["fuse_projection_weights"] = True
    model["global_config"]["bfloat16"] = bool(use_bfloat16)
    model["global_config"]["bfloat16_output"] = False
    heads = model["heads"]
    if not calc_extra_ptm:
        heads["distogram"]["weight"] = 0.0
    heads["masked_msa"]["weight"] = 0.0
    heads["experimentally_resolved"]["weight"] = 0.0
    default_seq, default_extra = DEFAULT_MSA[model_type(name)]
    max_seq = default_seq if max_seq is None else max_seq
    max_extra_seq = default_extra if max_extra_seq is None else max_extra_seq
    if is_multimer(compiled):
        evo["num_msa"] = max_seq
        evo["num_extra_msa"] = max_extra_seq
    else:
        data["data"]["eval"]["max_msa_clusters"] = max_seq
        data["data"]["common"]["max_extra_msa"] = max_extra_seq
    if recycling_steps is not None:
        from mufold.nn.recycling import resolve_recycling_steps

        recycling_steps = resolve_recycling_steps(recycling_steps, default=model["num_recycle"])
        model["num_recycle"] = recycling_steps
        if not is_multimer(compiled):
            data["data"]["common"]["num_recycle"] = recycling_steps
    if not is_multimer(compiled):
        data["data"]["eval"]["num_ensemble"] = 1
    return Config(data)


@dataclasses.dataclass(frozen=True)
class MsaLimits:
    max_seq: int
    max_extra_seq: int
    pad_seq: int


def msa_limits(
    name: str,
    *,
    single_sequence: bool,
    use_templates: bool = False,
    num_seqs: int | None = None,
    max_msa: tuple[int, int] | None = None,
    num_chains: int = 1,
) -> MsaLimits:
    kind = model_type(name)
    max_seq, max_extra_seq = max_msa if max_msa is not None else DEFAULT_MSA[kind]
    if single_sequence:
        rows = 1
        if num_chains > 1 and kind != "alphafold2_multimer_v3":
            rows += num_chains
        if use_templates:
            rows += 4
        max_seq = min(rows, max_seq)
        max_extra_seq = max(min(rows - max_seq, max_extra_seq), 1)
        return MsaLimits(max_seq, max_extra_seq, max_seq)
    pad_seq = max_seq
    if num_seqs is not None:
        rows = num_seqs + (4 if use_templates else 0)
        max_seq = min(rows, max_seq)
        max_extra_seq = max(min(rows - max_seq, max_extra_seq), 1)
    return MsaLimits(max_seq, max_extra_seq, pad_seq)


def fuse_params(flat: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`utils.flat_params_to_haiku(fuse=True)` on flat Haiku names."""
    out = dict(flat)
    for scope in _TRIMUL_SCOPES:
        for which in ("incoming", "outgoing"):
            prefix = f"alphafold/alphafold_iteration/evoformer/{scope}/triangle_multiplication_{which}"
            if f"{prefix}/center_layer_norm//scale" not in out:
                continue
            for part in ("gate", "projection"):
                for param in ("bias", "weights"):
                    left = out.pop(f"{prefix}/left_{part}//{param}")
                    right = out.pop(f"{prefix}/right_{part}//{param}")
                    out[f"{prefix}/{part}//{param}"] = np.concatenate([left, right], axis=-1)
            for param in ("scale", "offset"):
                out[f"{prefix}/center_norm//{param}"] = out.pop(f"{prefix}/center_layer_norm//{param}")
                out[f"{prefix}/left_norm_input//{param}"] = out.pop(f"{prefix}/layer_norm_input//{param}")
    return out
