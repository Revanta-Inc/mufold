import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from mufold.models.esmc.model import EsmcModel, EsmcOutput
from mufold.nn.kernels import stage_backend_available
from mufold.nn.precision import Precision

__all__ = ["lm_hidden_states"]


def lm_hidden_states(
    esmc: EsmcModel,
    lm_input_ids: Int[Array, " lm_len"],
    lm_sequence_id: Int[Array, " lm_len"],
    token_lm_index: Int[Array, " n_token"],
    *,
    remat: bool = False,
    soft_tokens: Float[Array, "lm_len vocab"] | None = None,
    precision: Precision | None = None,
) -> Float[Array, "n_token n_layers_plus_1 d_model"]:
    """Pack each chain with its own BOS and EOS. Padding has sequence ID -1, and attention stays within each chain."""
    if soft_tokens is None:
        input_ids, inputs_embeds = lm_input_ids[None], None
    else:
        table = esmc.embed.weight
        embeds = jnp.matmul(
            soft_tokens.astype(jnp.float32), table.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST
        ).astype(table.dtype)
        input_ids, inputs_embeds = None, embeds[None]
    out = esmc(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        sequence_id=lm_sequence_id[None],
        output_hidden_states=True,
        remat=remat,
        precision=precision if stage_backend_available() else None,
    )
    assert isinstance(out, EsmcOutput)
    assert out.hidden_states is not None
    states = out.hidden_states[:, 0]  # [n_layers + 1, lm_len, d_model]
    gathered = states[:, jnp.maximum(token_lm_index, 0)]  # [n_layers + 1, n_token, d_model]
    gathered = jnp.where((token_lm_index >= 0)[None, :, None], gathered, jnp.zeros((), gathered.dtype))
    return gathered.transpose(1, 0, 2)
