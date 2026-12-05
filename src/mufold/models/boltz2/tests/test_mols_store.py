import pytest

from mufold.models.boltz2.data.mols import MolStore


def test_the_old_directory_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="directory"):
        MolStore.open(tmp_path)
