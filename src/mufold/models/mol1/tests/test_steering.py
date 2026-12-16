import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold import Assembly, Protein
from mufold.models.mol1.inference import predict, steered_predict
from mufold.models.mol1.model import Mol
from mufold.models.mol1.tests._fixtures import TINY
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.tests._tiny import needs_store
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.tests._steering import check_prediction


@needs_store
def test_pair_steering_at_the_resident_width():
    shape = eqx.filter_eval_shape(Mol, TINY, key=jax.random.key(0))
    rng = np.random.default_rng(10)
    model = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )
    job = features_for_job(Assembly((Protein("ACDE"),), name="steering"), rng=np.random.default_rng(0))
    check_prediction(
        predict,
        steered_predict,
        model,
        job,
        precision="fp32",
        kernel="xla",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        mc_dropout=False,
        msa_sampling=False,
    )
