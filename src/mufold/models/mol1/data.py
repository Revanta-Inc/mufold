from mufold.job import Assembly
from mufold.models.protenix2.data import (
    Chain,
    JobFeatures,
    chains_for_job,
    pad_features,
    unpad_features,
)
from mufold.models.protenix2.data.features import Rng
from mufold.models.protenix2.data.pipeline import features_for_job as _features_for_job

__all__ = [
    "Chain",
    "JobFeatures",
    "chains_for_job",
    "features_for_job",
    "pad_features",
    "unpad_features",
]


def features_for_job(
    job: Assembly,
    *,
    rng: Rng | None = None,
    msa_pair_as_unpair: bool = True,
    use_rna_msa: bool | None = None,
    use_templates: bool = True,
    ref_pos_augment: bool = True,
) -> JobFeatures:
    return _features_for_job(
        job,
        rng=rng,
        msa_pair_as_unpair=msa_pair_as_unpair,
        use_rna_msa=use_rna_msa,
        use_templates=use_templates,
        ref_pos_augment=ref_pos_augment,
        conformer_namespace="mol1",
    )
