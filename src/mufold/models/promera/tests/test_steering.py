import pytest

from mufold import Assembly, Protein
from mufold.models.promera.data.ccd import component_store
from mufold.models.promera.inference import predict, steered_predict
from mufold.models.promera.tests.test_design import model as model
from mufold.tests._steering import check_prediction


def test_pair_steering(model):
    try:
        component_store()
    except FileNotFoundError:
        pytest.skip("Promera's converted reference CCD store is required")
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa="")], name="steering")
    check_prediction(
        predict,
        steered_predict,
        model,
        job,
        precision="fp32",
        kernel="xla",
        recycling_steps=0,
        sampling_steps=2,
        num_samples=1,
    )
