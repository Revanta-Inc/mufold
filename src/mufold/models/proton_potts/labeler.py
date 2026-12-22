from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import tensorferry as tf
from tensorferry.cache import CacheLike

from mufold import AtomArray
from mufold.models.proton_potts.alphabet import TITRATABLE
from mufold.models.proton_potts.label_features import FeatureTable, titratable_features
from mufold.models.proton_potts.label_weights import CATEGORIES, FILENAME, KINDS, N_FOLDS, OPERATING_POINTS
from mufold.weights import checkpoint_path

NODE_FIELDS = ("feature", "threshold", "left", "right", "value", "cat_mask", "roots")


class TreeEnsemble(NamedTuple):
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    cat_mask: np.ndarray  # bit set of category codes that go left, or 0 for a numeric split
    roots: np.ndarray
    bias: float
    logistic: bool
    columns: tuple[str, ...]  # model inputs: the categorical columns first
    n_categorical: int
    medians: np.ndarray  # imputation values of the numeric columns

    @classmethod
    def load(cls, arrays: dict[str, np.ndarray], prefix: str) -> "TreeEnsemble":
        bias, logistic = arrays[prefix + "link"]
        return cls(
            **{field: arrays[prefix + field] for field in NODE_FIELDS},
            bias=float(bias),
            logistic=bool(logistic),
            columns=tuple(bytes(arrays[prefix + "columns"]).decode().split("\n")),
            n_categorical=int(arrays[prefix + "n_categorical"][0]),
            medians=arrays[prefix + "medians"],
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Probability of the protonated state for each row of the encoded matrix ``x`` [S,F]."""
        x = x.astype(np.float32).astype(np.float64)  # XGBoost and scikit-learn round their inputs to float32
        node = np.repeat(self.roots[:, None], len(x), axis=1)
        while True:
            xv = x[np.arange(len(x))[None, :], self.feature[node]]
            bits = self.cat_mask[node]
            code = np.clip(xv, 0, 31).astype(np.uint32)
            left = np.where(bits != 0, (bits >> code) & 1 == 1, xv <= self.threshold[node])
            following = np.where(left, self.left[node], self.right[node])
            if np.array_equal(following, node):
                break
            node = following
        margin = self.value[node].sum(0) + self.bias
        return 1.0 / (1.0 + np.exp(-margin)) if self.logistic else margin


def encode(table: FeatureTable, model: TreeEnsemble) -> np.ndarray:
    """Model input matrix [S,F]: categorical codes pinned to the training categories, then median-imputed numerics."""
    cols = []
    for i, name in enumerate(model.columns):
        values = table.columns[name]
        if i < model.n_categorical:
            categories = CATEGORIES[name]
            cols.append([categories.index(v) if v in categories else len(categories) - 1 for v in values])
        else:
            cols.append(np.where(np.isnan(values), model.medians[i - model.n_categorical], values))
    return np.stack(cols, axis=1).astype(np.float64)


class LabelCall(NamedTuple):
    chain: str
    res_id: int
    ins_code: str
    res_name: str
    p_protonated: float
    sd: float  # disagreement between the five fold models
    token: str


def discretize(p: float, sd: float, metal: bool, stem: str, sd_cut: float, prob_thr: float) -> str:
    """The two-cut rule: out of domain or disputed -> ``-A``; else ``-P`` above the cut, else neutral."""
    if metal or sd > sd_cut:
        return f"{stem}-A"
    return f"{stem}-P" if p >= prob_thr else f"{stem}-{'S' if stem == 'HIS' else 'D'}"


@dataclass(frozen=True)
class ProtonLabeler:
    folds: dict[str, tuple[TreeEnsemble, ...]]
    # (sd_cut, prob_thr) per kind; recalibrate other prevalences with ``dataclasses.replace``
    operating_points: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(OPERATING_POINTS))

    @classmethod
    def from_checkpoint(cls, path: str | Path | None = None, *, cache: CacheLike = None) -> "ProtonLabeler":
        return cls.from_checkpoint_async(path, cache=cache).result()

    @classmethod
    def from_checkpoint_async(
        cls, path: str | Path | None = None, *, cache: CacheLike = None
    ) -> tf.Pending["ProtonLabeler"]:
        arrays = tf.load_arrays(checkpoint_path(path, "proton_potts", FILENAME), cache=cache)
        return arrays.then(
            lambda loaded: cls(
                {k: tuple(TreeEnsemble.load(loaded, f"{k}.{f}.") for f in range(N_FOLDS)) for k in KINDS}
            )
        )

    def score(self, table: FeatureTable) -> tuple[np.ndarray, np.ndarray]:
        p = np.stack([m.predict(encode(table, m)) for m in self.folds[table.kind]])
        return p.mean(0), p.std(0)

    def label(self, atoms: AtomArray) -> list[LabelCall]:
        calls = []
        for kind, table in titratable_features(atoms).items():
            p, sd = self.score(table)
            sd_cut, prob_thr = self.operating_points[kind]
            for i, name in enumerate(table.res_name):
                token = discretize(p[i], sd[i], table.columns["metal_adjacent"][i] > 0, str(name), sd_cut, prob_thr)
                ids = (str(table.chain[i]), int(table.res_id[i]), str(table.ins_code[i]))
                calls.append(LabelCall(*ids, str(name), float(p[i]), float(sd[i]), token))
        return sorted(calls, key=lambda c: c[:3])

    def annotate(self, atoms: AtomArray) -> AtomArray:
        """Copy of ``atoms`` with a per-atom ``protonation_label`` annotation, as ``from_atom_array`` reads.

        Residues whose titratable atoms are missing keep their plain name as the label.
        """
        tokens = {c[:4]: c.token for c in self.label(atoms)}
        residues = zip(
            (str(c).strip() or "A" for c in atoms.chain_id), atoms.res_id, atoms.ins_code, atoms.res_name, strict=True
        )
        labeled = atoms.copy()
        labeled.set_annotation(
            "protonation_label",
            np.array(
                [tokens.get((c, int(r), str(i), str(n)), n if n in TITRATABLE else "") for c, r, i, n in residues],
                "U5",
            ),
        )
        return labeled


def load_labeler(path: str | Path | None = None, *, cache: CacheLike = None) -> tf.Pending[ProtonLabeler]:
    """Start loading the ProtonLabeler checkpoint."""
    return ProtonLabeler.from_checkpoint_async(path, cache=cache)
