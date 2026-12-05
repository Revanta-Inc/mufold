from typing import Any

LM_LAYERS, LM_WIDTH = 3, 24
NUM_LOOPS, NUM_SAMPLES = 2, 2


def tiny_config(kind: str = "experimental", *, n_step: int = 4, column_mask_rate: float = 0.1) -> dict[str, Any]:
    config: dict[str, Any] = {
        "type": kind,
        "hidden_size": 32,
        "pairwise_hidden_size": 32,
        "single_inputs_size": 83,
        "sliding_window": 32,
        "folding_trunk_num_hidden_layers": 2,
        "num_loops": NUM_LOOPS,
        "num_diffusion_samples": NUM_SAMPLES,
        "lm_d_model": LM_WIDTH,
        "lm_num_layers": LM_LAYERS,
        "atom_encoder": {
            "hidden_size": 128,
            "output_dim": 32,
            "token_hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "expansion_ratio": 2,
        },
        "structure_head": {
            "diffusion_module": {
                "sigma_data": 16.0,
                "token_hidden_size": 64,
                "fourier_dim": 16,
                "token_num_blocks": 2,
                "token_num_heads": 4,
                "transition_multiplier": 2,
                "atom_encoder": {"hidden_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4},
                "c_z": 32,
                "c_s_inputs": 83,
            },
            "distogram_bins": 12,
            "gamma_0": 0.8,
            "gamma_min": 1.0,
            "noise_scale": 1.003,
            "step_scale": 1.5,
            "inference_s_max": 160.0,
            "inference_s_min": 4e-4,
            "inference_p": 7.0,
            "inference_num_steps": n_step,
        },
        "confidence_head": {
            "num_hidden_layers": 1,
            "num_plddt_bins": 10,
            "num_pde_bins": 8,
            "num_pae_bins": 8,
            "min_dist": 3.25,
            "max_dist": 50.75,
            "distogram_bins": 12,
        },
        "msa_encoder": {
            "enabled": True,
            "hidden_size": 16,
            "outer_hidden_size": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "head_width": 8,
            "max_depth": 8,
            "column_mask_rate": column_mask_rate,
            "overwrite": True,
        },
    }
    if kind == "release":
        config["parcae_num_coda_layers"] = 1
        config["lm_encoder"] = {
            "enabled": True,
            "num_hidden_layers": 1,
            "lm_dropout": 0.25,
            "per_loop_lm_dropout": True,
        }
    else:
        config["lm_dropout"] = 0.3
        config["force_lm_dropout_during_inference"] = True
    return config
