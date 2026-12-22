import numpy as np
import pytest

from mufold import AtomArray
from mufold.design.conditions import Motif, MotifScaffolding, Place, Range, Span, sample_layout


@pytest.mark.parametrize(("total", "fits"), [(Range(2, 5), True), (Range(80, 80), False), (Range(0, 2), False)])
def test_total_length_is_enforced_without_gaps(total, fits):
    motif = Motif(AtomArray(3), (Span("A", 1, 3),))
    condition = MotifScaffolding((motif,), (Place(0),), total_length=total)
    if fits:
        assert sample_layout(condition, np.random.default_rng(0)) == [Place(0)]
    else:
        with pytest.raises(ValueError, match="total_length"):
            sample_layout(condition, np.random.default_rng(0))
