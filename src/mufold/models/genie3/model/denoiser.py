import equinox as eqx
import jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.genie3.config import Genie3Config
from mufold.models.genie3.model.embedders import V1PairFeatureNet, V1SingleFeatureNet, noisy_structure_frames
from mufold.models.genie3.model.latent import LatentTransformer
from mufold.models.genie3.model.structure import StructureNet

__all__ = ["V1Denoiser"]

type Feats = dict[str, Array]


class V1Denoiser(eqx.Module):
    single_feature_net: V1SingleFeatureNet
    pair_feature_net: V1PairFeatureNet
    pair_transform_net: LatentTransformer
    structure_net: StructureNet

    def __init__(self, cfg: Genie3Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 4)
        self.single_feature_net = V1SingleFeatureNet(cfg, key=keys[0])
        self.pair_feature_net = V1PairFeatureNet(cfg, key=keys[1])
        self.pair_transform_net = LatentTransformer(
            cfg.c_s,
            cfg.c_z,
            cfg.n_pair_transform_layer,
            cfg.c_z,
            cfg.pair_transition_n,
            cfg.ipa_c_hidden,
            cfg.ipa_no_heads,
            cfg.n_structure_transition_layer,
            cfg.n_global_token,
            key=keys[2],
        )
        self.structure_net = StructureNet(
            cfg.c_s,
            cfg.c_z,
            cfg.n_structure_layer,
            cfg.n_structure_block,
            cfg.ipa_c_hidden,
            cfg.ipa_no_heads,
            cfg.ipa_no_qk_points,
            cfg.ipa_no_v_points,
            cfg.n_structure_transition_layer,
            key=keys[3],
        )

    def __call__(self, feats: Feats, xl: Float[Array, "n 3"], t: Float[Array, ""]) -> Float[Array, "n 3"]:
        fi = noisy_structure_frames(feats, xl)
        si_init = self.single_feature_net(feats, t)
        zij_init = self.pair_feature_net(feats, fi, si_init)
        si, zij = self.pair_transform_net(si_init, zij_init, feats["token_mask"])
        # IPA uses the structural-frame mask and excludes tokens without a frame.
        return self.structure_net(feats["token_struct_frame_mask"], fi, si, zij)
