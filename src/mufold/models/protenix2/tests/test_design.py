import jax
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.design import BinderTargetContact, BinderTargetPAE, PLDDTLoss
from mufold.design.optimizers import batch_value_and_grad
from mufold.design.validation import check_directional_derivatives, tangent_direction
from mufold.models.protenix2.data import features_for_job
from mufold.models.protenix2.design import ProtenixDesignLoss
from mufold.models.protenix2.design_features import ProtenixDesignFeatures
from mufold.models.protenix2.inference import prepare
from mufold.models.protenix2.tests._tiny import needs_store, tiny_model
from mufold.tests._helpers import BackboneLoss, soft_probabilities


@pytest.fixture(scope="module")
def job():
    target = Protein("MKTAYIAKQ", unpaired_msa=">q\nMKTAYIAKQ\n>a\nMKTAYLAKQ\n>b\nMRTAYIAK-\n")
    return features_for_job(Assembly((target, Protein("WWWG"), Ligand("ATP"))), ref_pos_augment=False)


@needs_store
def test_unused_atom_slots_index_a_token(job):
    features = ProtenixDesignFeatures(job, np.arange(9, 13))(soft_probabilities("AGCW"))
    assert not features["atom_mask"].all()
    assert features["atom_to_token_idx"].max() < job.n_token


@needs_store
@pytest.mark.parametrize(
    ("objective", "steps"),
    [
        # With 2 steps this loss is 2e5, and float32 cannot resolve the differences.
        pytest.param(BackboneLoss(), 12, id="structure"),
        # With 12 steps distances cross the confidence head's bins, and the differences jump.
        pytest.param(BinderTargetContact(contact_distance=20.0) + PLDDTLoss() + BinderTargetPAE(), 2, id="confidence"),
    ],
)
def test_gradient_on_the_active_backend_matches_finite_differences(job, objective, steps):
    with jax.default_device(None), jax.default_matmul_precision("highest"):
        loss = ProtenixDesignLoss(
            prepare(tiny_model.__wrapped__()),
            ProtenixDesignFeatures(job, np.arange(9, 13), straight_through=()),
            output_loss=objective,
            kernel="auto",
            trunk_precision="fp32",
            sampling_steps=steps,
            recycling_steps=1,
            stop_recycling_gradient=False,
            coordinate_gradients=True,
        )
        x, keys = soft_probabilities("AGCW")[None], jax.random.split(jax.random.key(2), 1)
        gradient = batch_value_and_grad(loss, x, keys)[1]
        check_directional_derivatives(
            lambda p: batch_value_and_grad(loss, p, keys)[0][0][0],
            x,
            gradient,
            tangent_direction(gradient),
            epsilons=(0.01,),
            rtol=0.005,
        )
