"""Numerical parity tests against upstream SimpleFold2, E1, ESMC, and atomworks fixtures.

Fixtures are captured locally into ``tests/fixtures/`` (gitignored); tests skip cleanly when absent.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert.load import is_parameter, state_dict_key
from mufold.job import DNA, RNA, Assembly, Bond, Ligand, Modification, Protein
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.simplefold2.confidence.head import ConfidenceHead
from mufold.models.simplefold2.confidence.metrics import (
    compute_gpde,
    compute_has_clash,
    compute_interface_confidence,
    compute_ligand_iptm,
    compute_ranking_score,
    probs_to_expected_error,
)
from mufold.models.simplefold2.config import (
    ConfidenceHeadConfig,
    E1Config,
    RoPEConfig,
    TrunkConfig,
)
from mufold.models.simplefold2.data.featurize import aggregate_chirality_to_tokens, features_for_job
from mufold.models.simplefold2.inference import prepare
from mufold.models.simplefold2.model.e1 import E1Model, E1Tokenizer
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.models.simplefold2.model.layers import (
    AdaLNOutputModule,
    DiTBlock,
    EfficientSelfAttentionLayer,
    FourierEncoding,
    NDimRoPE,
    RMSNorm,
    SwiGLUFeedForward,
    TransformerBlock,
)
from mufold.models.simplefold2.model.plm import _esmc_81_layers
from mufold.models.simplefold2.model.sampler import SamplerConfig, karras_sigmas, sample_with_noise
from mufold.models.simplefold2.tests._tiny import tiny_model_config

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> dict[str, np.ndarray]:
    path = FIXTURES / f"{name}.npz"
    if not path.is_file():
        pytest.skip(f"missing reference fixture {path.name}")
    return dict(np.load(path))


def _load_weights_from_npz(module, data: dict[str, np.ndarray], *, prefix: str = "w:"):
    weights = {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}
    params, static = eqx.partition(module, is_parameter)
    used: set[str] = set()

    def _fill(path, leaf):
        if leaf is None:
            return None
        key = state_dict_key(path)
        assert key in weights, f"missing weight key {key!r}"
        used.add(key)
        arr = weights[key]
        assert tuple(arr.shape) == tuple(leaf.shape), f"shape mismatch for {key}: {arr.shape} vs {leaf.shape}"
        return jnp.asarray(arr, dtype=leaf.dtype)

    loaded_params = jax.tree_util.tree_map_with_path(_fill, params)
    extra = set(weights) - used
    assert not extra, f"unused fixture weight keys: {sorted(extra)[:10]}"
    return eqx.combine(loaded_params, static)


def _assert_close(got, ref, *, atol: float, rtol: float = 1e-4) -> None:
    got_np = np.asarray(got, dtype=np.float32)
    ref_np = np.asarray(ref, dtype=np.float32)
    assert got_np.shape == ref_np.shape
    assert float(np.abs(ref_np).max()) > 1e-3, "vacuous fixture (near-zero reference output)"
    np.testing.assert_allclose(got_np, ref_np, atol=atol, rtol=rtol)


@pytest.mark.parity
def test_fourier_encoding_parity():
    """Observed max abs diff: ~2e-7 (fp32)."""
    d = _load_fixture("fourier_raw")
    mod = _load_weights_from_npz(FourierEncoding(in_dim=3, num_freqs=16, max_period=20.0), d)
    _assert_close(mod(jnp.asarray(d["pos"])), d["out"], atol=1e-5)

    dt = _load_fixture("fourier_time")
    mod_t = _load_weights_from_npz(
        FourierEncoding(in_dim=1, num_freqs=16, max_period=10.0, embed_mlp=False, embed_dim=32, key=jax.random.key(0)),
        dt,
    )
    _assert_close(mod_t(jnp.asarray(dt["pos"])), dt["out"], atol=1e-5)


@pytest.mark.parity
def test_ndim_rope_parity():
    """Observed max abs diff: ~2e-6 (fp32)."""
    d = _load_fixture("ndim_rope")
    mod = _load_weights_from_npz(NDimRoPE(64, 4, 4, [2000.0, 10.0, 10.0, 10.0]), d)
    q_rot, k_rot = mod(jnp.asarray(d["xq"]), jnp.asarray(d["xk"]), jnp.asarray(d["pos"]))
    _assert_close(q_rot, d["q_rot"], atol=1e-5)
    _assert_close(k_rot, d["k_rot"], atol=1e-5)


@pytest.mark.parity
def test_rmsnorm_and_swiglu_parity():
    """Observed max abs diff: ~2e-6 (fp32)."""
    d = _load_fixture("rmsnorm")
    rn = _load_weights_from_npz(RMSNorm(16), d)
    _assert_close(rn(jnp.asarray(d["x"])), d["out"], atol=1e-5)

    ds = _load_fixture("swiglu")
    ff = _load_weights_from_npz(SwiGLUFeedForward(32, 128, multiple_of=16, bias=True, key=jax.random.key(0)), ds)
    _assert_close(ff(jnp.asarray(ds["x"])), ds["out"], atol=1e-5)


@pytest.mark.parity
def test_self_attention_global_and_local_parity():
    """Tests both global SDPA and gathered-window local attention with non-divisible length (15 vs n_queries=4)."""
    d = _load_fixture("self_attn")
    rope = NDimRoPE(32, 2, 4, [2000.0, 10.0, 10.0, 10.0])
    sa = _load_weights_from_npz(
        EfficientSelfAttentionLayer(
            32, 2, qkv_bias=True, proj_bias=False, qk_norm=True, pos_embedder=rope, key=jax.random.key(0)
        ),
        d,
    )
    x = jnp.asarray(d["x"])
    pos = jnp.asarray(d["pos"])
    _assert_close(sa(x, pos=pos), d["out_global"], atol=1e-5)
    _assert_close(sa(x, pos=pos, local_window=(4, 8)), d["out_local"], atol=1e-5)


@pytest.mark.parity
def test_blocks_and_output_module_parity():
    rope = RoPEConfig(embed_dim=32, num_heads=2, num_axes=4, base=(2000.0, 10.0, 10.0, 10.0))
    cfg = TrunkConfig(depth=1, hidden_size=32, num_heads=2, mlp_ratio=4.0, is_dit=True, rope=rope, multiple_of=256)

    d_dit = _load_fixture("dit_block")
    dit = _load_weights_from_npz(DiTBlock(cfg, key=jax.random.key(0)), d_dit)
    _assert_close(
        dit(jnp.asarray(d_dit["x"]), jnp.asarray(d_dit["c"]), pos=jnp.asarray(d_dit["pos"])), d_dit["out"], atol=1e-5
    )

    d_tb = _load_fixture("transformer_block")
    tb = _load_weights_from_npz(TransformerBlock(cfg, key=jax.random.key(0)), d_tb)
    _assert_close(tb(jnp.asarray(d_tb["x"]), pos=jnp.asarray(d_tb["pos"])), d_tb["out"], atol=1e-5)

    d_om = _load_fixture("adaln_output")
    om = _load_weights_from_npz(AdaLNOutputModule(16, 3, 32, key=jax.random.key(0)), d_om)
    _assert_close(om(jnp.asarray(d_om["x"]), jnp.asarray(d_om["c"])), d_om["out"], atol=1e-5)


@pytest.mark.parity
def test_flow_transformer_and_sampler_parity():
    """Full denoiser (no self-cond + with self-cond, stacked vs unstacked) and 4-step EDM flow sampler."""
    d = _load_fixture("flow_transformer")
    cfg = tiny_model_config(multiple_of=256, bond_dim=16)
    model = _load_weights_from_npz(BioMoleculeFlowTransformer(cfg, key=jax.random.key(0)), d)
    feats = {k[2:]: jnp.asarray(v) for k, v in d.items() if k.startswith("f:")}
    esm_layers = (jnp.asarray(d["esm_0"]), jnp.asarray(d["esm_1"]))
    noised_pos = jnp.asarray(d["noised_pos"])
    sc_pos = jnp.asarray(d["sc_pos"])
    t = jnp.asarray(d["t"])

    out_nosc = model(noised_pos, t, feats, esm_layers=esm_layers)
    _assert_close(out_nosc["latent"], d["out_nosc_latent"], atol=1e-4)
    _assert_close(out_nosc["flow_latent"], d["out_nosc_flow"], atol=1e-4)
    _assert_close(out_nosc["predict_velocity"], d["out_nosc_vel"], atol=1e-4)

    out_sc = model(noised_pos, t, feats, latent=out_nosc["latent"], res_feat=out_nosc["res_feat"], self_cond_pos=sc_pos)
    _assert_close(out_sc["flow_latent"], d["out_sc_flow"], atol=1e-4)
    _assert_close(out_sc["predict_velocity"], d["out_sc_vel"], atol=1e-4)

    # Stacked (lax.scan) model matches unstacked model.
    stacked = prepare(model)
    out_stacked = stacked(noised_pos, t, feats, esm_layers=esm_layers)
    _assert_close(out_stacked["predict_velocity"], d["out_nosc_vel"], atol=1e-4)

    # 4-step sampler parity with identical noise tensors.
    ds = _load_fixture("sampler")
    np.testing.assert_allclose(np.asarray(karras_sigmas(4)), ds["sigmas"], atol=1e-5, rtol=1e-5)
    enc_lat, res_feat = stacked.encode(feats, esm_layers=esm_layers)
    sampled = sample_with_noise(
        stacked,
        enc_lat,
        res_feat,
        feats,
        jnp.asarray(ds["init_noise"]),
        jnp.asarray(ds["step_noises"]),
        sampler=SamplerConfig(num_steps=4, use_self_cond=True),
    )
    _assert_close(sampled, ds["denoised_coords"], atol=1e-3, rtol=1e-3)


@pytest.mark.parity
def test_confidence_head_and_metrics_parity():
    d = _load_fixture("confidence_head")
    cfg = ConfidenceHeadConfig(
        hidden_size=32,
        pair_rank=16,
        depth=2,
        num_heads=2,
        mlp_ratio=2.0,
        multiple_of=256,
        rope=RoPEConfig(embed_dim=32, num_heads=2, num_axes=4, base=(2000.0, 10.0, 10.0, 10.0)),
        max_atoms_per_token=8,
    )
    head = _load_weights_from_npz(ConfidenceHead(cfg, key=jax.random.key(0)), d)
    out = head(
        jnp.asarray(d["s_trunk"]),
        jnp.asarray(d["flow_latent"]),
        jnp.asarray(d["x"]),
        token_rep_atom_idxs=jnp.asarray(d["token_rep_atom_idxs"]),
        atom_to_token_map=jnp.asarray(d["atom_to_token_map"]),
        atom_to_tokatom_idx=jnp.asarray(d["atom_to_tokatom_idx"]),
        residue_index=jnp.asarray(d["residue_index"]),
        entity_id=jnp.asarray(d["entity_id"]),
        asym_id=jnp.asarray(d["asym_id"]),
        sym_id=jnp.asarray(d["sym_id"]),
        kernel="xla",
    )
    for k in ("pae_logits", "pde_logits", "distogram_logits", "plddt_logits", "plddt"):
        _assert_close(out[k], d[k], atol=1e-4)

    dm = _load_fixture("confidence_metrics")
    gpde, pde, contact_probs = compute_gpde(dm["pde_logits"], dm["distogram_logits"])
    pae = probs_to_expected_error(
        np.exp(dm["pae_logits"] - dm["pae_logits"].max(-1, keepdims=True))
        / np.exp(dm["pae_logits"] - dm["pae_logits"].max(-1, keepdims=True)).sum(-1, keepdims=True),
        0.0,
        32.0,
        64,
    )
    has_clash = compute_has_clash(dm["x"], dm["asym"][dm["a2t"]], (~dm["is_ligand"])[dm["a2t"]])
    ranking = compute_ranking_score(
        dm["pae_logits"],
        dm["has_frame"],
        dm["asym"],
        has_clash=has_clash,
        disorder=float(dm["disorder"][0]),
        is_ligand=dm["is_ligand"],
    )
    iplddt, ipde = compute_interface_confidence(
        dm["plddt"] * 100.0, pde, contact_probs, dm["x"][dm["rep"]], dm["asym"], dm["a2t"], dm["is_ligand"]
    )
    lig = compute_ligand_iptm(ranking.chain_pair_iptm, ranking.chain_ids, ranking.chain_is_ligand)

    np.testing.assert_allclose(gpde, float(dm["gpde"][0]), atol=1e-5)
    np.testing.assert_allclose(pde, dm["pde"], atol=1e-5)
    np.testing.assert_allclose(pae, dm["pae"], atol=1e-5)
    assert bool(has_clash) == bool(dm["has_clash"][0] > 0)
    np.testing.assert_allclose(ranking.ptm, float(dm["ptm"][0]), atol=1e-5)
    assert ranking.iptm is not None
    np.testing.assert_allclose(ranking.iptm, float(dm["iptm"][0]), atol=1e-5)
    np.testing.assert_allclose(ranking.ranking_score, float(dm["ranking_score"][0]), atol=1e-5)
    np.testing.assert_allclose(ranking.chain_ptm, dm["chain_ptm"], atol=1e-5)
    np.testing.assert_allclose(ranking.chain_pair_iptm, dm["chain_pair_iptm"], atol=1e-5)
    np.testing.assert_allclose(iplddt, float(dm["complex_iplddt"][0]), atol=1e-4)
    np.testing.assert_allclose(ipde, float(dm["complex_ipde"][0]), atol=1e-4)
    for k_id, v_ref in zip(dm["lig_iptm_keys"], dm["lig_iptm_vals"], strict=True):
        np.testing.assert_allclose(lig[int(k_id)], float(v_ref), atol=1e-5)


@pytest.mark.parity
def test_e1_tokenizer_and_model_parity():
    """E1BatchPreparer tokenization + 6-layer E1Model (within-seq + global block-causal layers, stacked & unstacked)."""
    d = _load_fixture("e1_model")
    tok = E1Tokenizer()
    batch, qmasks = tok.prepare_batch(["MKT,MKS,MKAY", "ACDEF"])
    for k in ("input_ids", "within_seq_position_ids", "global_position_ids", "sequence_ids"):
        np.testing.assert_array_equal(batch[k], d[k])
    np.testing.assert_array_equal(np.stack(qmasks), d["query_mask"])

    cfg = E1Config(
        vocab_size=34,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_num_sequences=16,
        max_num_positions_within_seq=64,
        max_num_positions_global=256,
        rope_theta_within_seq=10000.0,
        rope_theta_global=500000.0,
        global_attention_every_n_layers=3,
        rms_norm_eps=1e-5,
        clip_qkv=8.0,
        gated_mlp=True,
    )
    model = _load_weights_from_npz(E1Model(cfg, key=jax.random.key(0)), d)
    for candidate in (model, model.prestacked()):
        out = candidate(
            jnp.asarray(d["input_ids"]),
            jnp.asarray(d["within_seq_position_ids"]),
            jnp.asarray(d["global_position_ids"]),
            jnp.asarray(d["sequence_ids"]),
            precision="fp32",
        )
        # Mask out padded token positions where sequence_ids == -1 (unused by SimpleFold2).
        valid = d["sequence_ids"] >= 0
        _assert_close(np.asarray(out)[:, valid], d["hidden_states"][:, valid], atol=1e-4)


@pytest.mark.parity
def test_esmc_81_layer_alignment_parity():
    """Verify mufold's EsmcModel recombined as [hidden[1:-1], prenorm, last_hidden_state] matches esm SDK."""
    d = _load_fixture("esmc_layers")
    cfg = EsmcConfig(hidden_size=64, num_attention_heads=4, num_hidden_layers=4)
    esmc = EsmcModel(cfg, key=jax.random.key(0))

    # Map upstream esm nn.Sequential keys to mufold.models.esmc's fused attribute names.
    remap = {
        ".attn.layernorm_qkv.0.weight": ".attn.layernorm_qkv.layer_norm_weight",
        ".attn.layernorm_qkv.0.bias": ".attn.layernorm_qkv.layer_norm_bias",
        ".attn.layernorm_qkv.1.weight": ".attn.layernorm_qkv.weight",
        ".ffn.0.weight": ".ffn.layer_norm_weight",
        ".ffn.0.bias": ".ffn.layer_norm_bias",
        ".ffn.1.weight": ".ffn.fc1_weight",
        ".ffn.3.weight": ".ffn.fc2_weight",
    }
    remapped: dict[str, np.ndarray] = {}
    for k, v in d.items():
        if not k.startswith("w:"):
            continue
        nk = k[2:]
        if nk.startswith("sequence_head."):
            continue
        for old, new in remap.items():
            nk = nk.replace(old, new)
        remapped[f"w:{nk}"] = v

    esmc = _load_weights_from_npz(esmc, remapped)
    for candidate in (esmc, esmc.prestacked()):
        layers = _esmc_81_layers(candidate, ["MKTAY", "ACDEFGH"], precision="fp32")
        valid = d["input_ids"] != 1
        _assert_close(np.asarray(layers)[:, valid], d["layers"][:, valid], atol=1e-4)


@pytest.mark.parity
@pytest.mark.parametrize(
    ("name", "job"),
    [
        ("data_monomer", Assembly([Protein("MKTAYIAK", ids="A")])),
        (
            "data_multimer_na",
            Assembly([Protein("MGAC", ids=["A", "B"]), DNA("ACGT", ids="C"), RNA("ACGU", ids="D")]),
        ),
        (
            "data_ligands",
            Assembly(
                [
                    Protein("MGAC", ids="A"),
                    Ligand("ATP", ids="B"),
                    Ligand("MG", ids="C"),
                    Ligand(smiles="CC(=O)O[C@H](C)C(=O)O", ids="D"),
                ]
            ),
        ),
        (
            "data_covalent_mod",
            Assembly(
                [
                    Protein("MGAC", ids=["A", "B"], modifications=[Modification(3, "SEP")]),
                    Ligand("ATP", ids="E"),
                ],
                bonds=[Bond(("A", 4, "SG"), ("E", 1, "C8"))],
            ),
        ),
    ],
)
def test_data_pipeline_parity(name: str, job: Assembly):
    ref = _load_fixture(name)
    got = features_for_job(job)
    f = got.features
    np.testing.assert_array_equal(got.atom_array.atom_name, ref["atom_name"])
    np.testing.assert_array_equal(got.atom_array.res_name, ref["res_name"])
    np.testing.assert_array_equal(got.atom_array.chain_id, ref["chain_id"])
    np.testing.assert_array_equal(got.atom_array.element, ref["element"])
    assert got.prot_seq == str(ref["prot_seq"])

    for k in (
        "asym_id",
        "entity_id",
        "sym_id",
        "residue_index",
        "is_protein",
        "is_dna",
        "is_rna",
        "is_ligand",
        "is_atomized",
        "is_atomized_atom_level",
        "atom_to_token_map",
        "ref_space_uid",
        "ref_mask",
        "resolved_atom_mask",
        "token_rep_atom_idxs",
        "max_num_tokens",
    ):
        np.testing.assert_array_equal(f[k], ref[f"f:{k}"], err_msg=k)

    np.testing.assert_array_equal(f["restype"], ref["f:restype"])
    np.testing.assert_array_equal(f["ref_element"], ref["f:ref_element"].argmax(-1))
    np.testing.assert_array_equal(f["ref_atom_name_chars"], ref["f:ref_atom_name_chars"].argmax(-1))

    ccd_mask = got.atom_array.res_name != "LIG1"
    np.testing.assert_allclose(f["ref_pos_angstrom"][ccd_mask], ref["f:ref_pos"][ccd_mask], atol=1e-4)

    ref_chiral = aggregate_chirality_to_tokens(
        ref["f:atom_to_token_map"],
        len(ref["f:asym_id"]),
        ref["f:is_ligand"],
        ref["f:chiral_atom_center_idxs"],
        ref["f:chiral_atom_is_r"],
    )
    np.testing.assert_array_equal(f["token_chiral_feats"], ref_chiral)

    got_lap = f["token_bonds_laplacian"]
    ref_lap = ref["f:token_bonds_laplacian"]
    np.testing.assert_allclose(got_lap @ got_lap.T, ref_lap @ ref_lap.T, atol=1e-3)
    np.testing.assert_array_equal(got.has_frame, ref["has_frame"])
    for cid in got.full_seqs:
        assert got.full_seqs[cid] == str(ref[f"seq:{cid}"])
        np.testing.assert_array_equal(got.seq_gather_idxs[cid], ref[f"gather:{cid}"])
        np.testing.assert_array_equal(got.seq_scatter_idxs[cid], ref[f"scatter:{cid}"])


COVERED_FIXTURES = {
    "adaln_output",
    "confidence_head",
    "confidence_metrics",
    "data_covalent_mod",
    "data_ligands",
    "data_monomer",
    "data_multimer_na",
    "dit_block",
    "e1_model",
    "esmc_layers",
    "flow_transformer",
    "fourier_raw",
    "fourier_time",
    "ndim_rope",
    "rmsnorm",
    "sampler",
    "self_attn",
    "swiglu",
    "transformer_block",
}


def test_every_fixture_has_a_runner():
    """Guard against captured fixtures going silently untested."""
    if not FIXTURES.is_dir():
        pytest.skip("no local fixtures directory")
    captured = {p.stem for p in FIXTURES.glob("*.npz")}
    assert captured <= COVERED_FIXTURES, f"untested fixtures: {sorted(captured - COVERED_FIXTURES)}"
