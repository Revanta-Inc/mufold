from dataclasses import replace

import jax
import jax.numpy as jnp

from mufold.design import (
    EvaluationOptions,
    GradientPolicy,
    OutputCapabilities,
    OutputLoss,
    OutputRequirements,
    StructureDesignLoss,
    StructureOutput,
)


def output_for(logits, length):
    n = logits.shape[0]
    return StructureOutput(
        logits,
        jnp.linspace(2, 22, logits.shape[-1]),
        jnp.full((n, 20), 0.05),
        jnp.arange(n),
        (jnp.arange(n) >= length).astype(int),
        jnp.ones(n, bool),
        jnp.arange(length),
        jnp.arange(length, n),
    )


def confidence_output(n=25, binder_length=8):
    logits = jax.random.normal(jax.random.key(1), (n, n, 64))
    pde_logits = jax.random.normal(jax.random.key(5), (n, n, 64))
    pde_logits = pde_logits + jnp.swapaxes(pde_logits, 0, 1)
    bins = jnp.arange(0.25, 32, 0.5)
    return replace(
        output_for(logits, binder_length),
        plddt_token=jax.random.uniform(jax.random.key(2), (n,)),
        pae=(jax.nn.softmax(logits, -1) * bins).sum(-1),
        pae_logits=logits,
        pae_bins=bins,
        pde=(jax.nn.softmax(pde_logits, -1) * bins).sum(-1),
        asym_id=jnp.where(jnp.arange(n) < binder_length, 0, 1 + jnp.arange(n) % 2),
    )


class TinyAdapter(StructureDesignLoss):
    output_loss: OutputLoss
    weights: jax.Array

    def __init__(self, terms, *, evaluation=None, gradients=None):
        self.output_loss = terms
        self.weights = jnp.linspace(-1, 1, 20)
        self.evaluation = EvaluationOptions() if evaluation is None else evaluation
        self.gradients = GradientPolicy() if gradients is None else gradients
        self.validate_requirements()

    @property
    def design_length(self):
        return 2

    @property
    def capabilities(self):
        return OutputCapabilities(OutputRequirements(distogram=True, backbone=True, coordinates=True, plddt_token=True))

    def trunk(self, sequence, *, key):
        full = jnp.full((5, 20), 0.05).at[jnp.array([2, 0])].set(sequence)
        return full, full @ self.weights + jax.random.normal(key)

    def sample(self, state, *, key):
        _, s = self.gradients.sampling_inputs(state)
        return self.gradients.coordinates(s.mean() + jax.random.normal(key, (self.num_samples, 20, 3)))

    def output(self, state, coordinates, *, requirements):
        full, s = state
        xyz = None if coordinates is None else self.gradients.coordinates(coordinates)
        plddt = None
        if requirements.confidence:
            assert xyz is not None
            plddt = jax.nn.sigmoid(s + xyz.mean())
        return StructureOutput(
            distogram_logits=(s[:, None, None] + s[None, :, None]) * jnp.arange(4),
            distogram_bins=jnp.array([2.0, 7.0, 15.0, 25.0]),
            full_sequence=full,
            residue_idx=jnp.arange(5),
            asym_id=jnp.array([0, 1, 0, 1, 0]),
            token_mask=jnp.array([1, 1, 1, 1, 0], bool),
            binder_rows=jnp.array([2, 0]),
            target_rows=jnp.array([1, 3]),
            structure_coordinates=xyz,
            structure_mask=None if xyz is None else jnp.repeat(jnp.arange(5) < 4, 4),
            backbone_coordinates=None if xyz is None else xyz.reshape(5, 4, 3),
            backbone_mask=None if xyz is None else jnp.repeat((jnp.arange(5) < 4)[:, None], 4, axis=1),
            plddt_token=plddt,
        )


def inputs(batch=3):
    x = jax.nn.softmax(jax.random.normal(jax.random.key(3), (batch, 2, 20)) * 0.1, -1)
    return x, jax.random.split(jax.random.key(4), batch)


ONE_SAMPLE = EvaluationOptions(num_samples=1, batch_size=None)


class ConfidentAdapter(TinyAdapter):
    """TinyAdapter with PAE and distogram boundaries. ``trunks`` counts traced folding passes."""

    trunks = 0

    @property
    def capabilities(self):
        return OutputCapabilities(
            OutputRequirements(
                distogram=True, backbone=True, coordinates=True, plddt_token=True, pae=True, pae_logits=True
            )
        )

    def trunk(self, sequence, *, key):
        ConfidentAdapter.trunks += 1
        return super().trunk(sequence, key=key)

    def output(self, state, coordinates, *, requirements):
        out = super().output(state, coordinates, requirements=requirements)
        # Confidence varies by sample, so aggregation over samples is visible.
        s = state[1] + (0.0 if coordinates is None else coordinates.mean())
        logits = (s[:, None, None] + s[None, :, None]) * jnp.linspace(-0.5, 0.5, 8)
        bins = jnp.linspace(0.5, 31.5, 8)
        return replace(
            out,
            pae=(jax.nn.softmax(logits, axis=-1) * bins).sum(-1),
            pae_logits=logits,
            pae_bins=bins,
            distogram_boundaries=jnp.array([4.0, 10.0, 22.0]),
        )


def patch_fast_bo_solver(monkeypatch) -> None:
    """Use compact surrogate/Gibbs sizes and L<=16 padding bucket so BO tests run fast on CPU."""
    from mufold.design.bo import optimizer as bo_optimizer

    for name, val in (
        ("_D_MAX", 3),
        ("_R_EPISTASIS", 3),
        ("_LML_STEPS", 4),
        ("_LML_INIT_STEPS", 6),
        ("_N_RESTARTS", 2),
        ("_N_GIBBS_SWEEPS", 3),
        ("_N_MC_SAMPLES", 16),
        ("_N_SCOUTS", 64),
        ("_N_HV_PROBES", 64),
        ("_MC_FEATURES", 64),
        ("pad_length_bucket", lambda L: 16 if L <= 16 else ((L + 15) // 16) * 16),
    ):
        monkeypatch.setattr(bo_optimizer, name, val)


def fast_bo_config(**overrides):
    from mufold.design import BOConfig

    return BOConfig(**{"T_max": 32, "verify_final": False} | overrides)
