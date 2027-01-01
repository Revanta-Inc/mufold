import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from mufold.models.esmc.model import EsmcModel, EsmcOutput
from mufold.nn.precision import Precision, default_precision

__all__ = ["lm_hidden_states"]


def lm_hidden_states(
    esmc: EsmcModel,
    lm_input_ids: Int[Array, " lm_len"],
    lm_sequence_id: Int[Array, " lm_len"],
    token_lm_index: Int[Array, " n_token"],
    *,
    remat: bool = False,
    soft_tokens: Float[Array, "lm_len vocab"] | None = None,
    position_ids: Int[Array, " lm_len"] | None = None,
    precision: Precision | None = None,
) -> Float[Array, "n_token n_layers_plus_1 d_model"]:
    """Pack each chain with its own BOS and EOS. Padding has sequence ID -1, and attention stays within each chain."""
    if soft_tokens is None:
        input_ids, inputs_embeds = lm_input_ids[None], None
    else:
        table = esmc.embed.weight
        embeds = jnp.matmul(
            soft_tokens.astype(jnp.float32), table.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
        )
        if precision != "fp32":
            embeds = embeds.astype(table.dtype)
        input_ids, inputs_embeds = None, embeds[None]
    esmc_precision: Precision | None = (
        "fp32" if precision == "fp32" else (precision if default_precision(non_mlx="fp32") == "bf16" else None)
    )
    out = esmc(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        sequence_id=lm_sequence_id[None],
        output_hidden_states=True,
        remat=remat,
        position_ids=position_ids,
        precision=esmc_precision,
    )
    assert isinstance(out, EsmcOutput)
    assert out.hidden_states is not None
    states = out.hidden_states[:, 0]  # [n_layers + 1, lm_len, d_model]
    gathered = states[:, jnp.maximum(token_lm_index, 0)]  # [n_layers + 1, n_token, d_model]
    gathered = jnp.where((token_lm_index >= 0)[None, :, None], gathered, jnp.zeros((), gathered.dtype))
    return gathered.transpose(1, 0, 2)
