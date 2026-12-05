"""Export protonation-labeler ensembles as arrays of decision trees."""

import argparse
import hashlib
import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from mufold.models.proton_potts.label_weights import CATEGORIES, FILENAME, KINDS, N_FOLDS, REVISION, SHA256, SOURCE_DIR

Node = tuple[int, float, int, int, float, int]  # feature, threshold, left, right, value, categorical mask


def _flatten(trees: list[list[Node]]) -> dict[str, np.ndarray]:
    """Concatenate trees (local child indices, ``-1`` for none) into flat arrays whose leaves loop to themselves."""
    rows, roots = [], []
    for tree in trees:
        base = len(rows)
        roots.append(base)
        for i, (feature, threshold, left, right, value, mask) in enumerate(tree):
            leaf = left < 0
            rows.append((feature, threshold, base + (i if leaf else left), base + (i if leaf else right), value, mask))
    names = ("feature", "threshold", "left", "right", "value", "cat_mask")
    dtypes = (np.int32, np.float64, np.int32, np.int32, np.float64, np.uint32)
    return {"roots": np.asarray(roots, np.int32)} | {
        name: np.asarray(col, dtype) for name, col, dtype in zip(names, zip(*rows, strict=True), dtypes, strict=True)
    }


def _forest(estimator: Any) -> tuple[list[list[Node]], list[float]]:
    """Mean of the trees' class-1 probabilities, as leaf values that sum to it."""
    if list(estimator.classes_) != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], got {list(estimator.classes_)}")
    trees = []
    for member in estimator.estimators_:
        t = member.tree_
        proba = t.value[:, 0, 1] / t.value[:, 0].sum(1) / len(estimator.estimators_)
        trees.append(
            [
                (
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                    float(proba[i]),
                    0,
                )
                for i in range(t.node_count)
            ]
        )
    return trees, [0.0, 0.0]  # bias, logistic link


def _xgboost(estimator: Any) -> tuple[list[list[Node]], list[float]]:
    params = estimator.get_params()
    if params["objective"] != "binary:logistic" or params.get("enable_categorical"):
        raise ValueError("Only binary:logistic XGBoost models without native categorical splits are supported")
    learner = json.loads(estimator.get_booster().save_raw(raw_format="json"))["learner"]
    base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
    trees = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        if any(int(x) for x in t["split_type"]):
            raise ValueError("XGBoost categorical splits are not supported")
        # XGBoost tests ``x < cut`` in float32 and the JSON holds shortest-round-trip decimals, so round the
        # cut to float32 and step down one ulp: float32 inputs then satisfy ``x <= threshold`` exactly
        cuts = np.asarray(t["split_conditions"], np.float32)
        below = np.nextafter(cuts, np.float32(-np.inf))
        trees.append(
            [
                (
                    int(t["split_indices"][i]),
                    float(below[i]),
                    int(t["left_children"][i]),
                    int(t["right_children"][i]),
                    float(cuts[i]),
                    0,
                )
                for i in range(int(t["tree_param"]["num_nodes"]))  # leaf nodes keep their weight in the cut slot
            ]
        )
    return trees, [float(np.log(base_score / (1.0 - base_score))), 1.0]


def _lightgbm_tree(node: dict, nodes: list[Node]) -> int:
    index = len(nodes)
    nodes.append((0, 0.0, -1, -1, float(node.get("leaf_value", 0.0)), 0))
    if "leaf_value" in node:
        return index
    if node.get("missing_type") == "Zero":
        raise ValueError("LightGBM zero-as-missing splits are not supported")
    left, right = _lightgbm_tree(node["left_child"], nodes), _lightgbm_tree(node["right_child"], nodes)
    categorical = node["decision_type"] == "=="
    mask = sum(1 << int(c) for c in str(node["threshold"]).split("||")) if categorical else 0
    nodes[index] = (
        int(node["split_feature"]),
        0.0 if categorical else float(node["threshold"]),
        left,
        right,
        0.0,
        mask,
    )
    return index


def _lightgbm(estimator: Any) -> tuple[list[list[Node]], list[float]]:
    if estimator.get_params().get("objective") not in (None, "binary"):
        raise ValueError("Only binary LightGBM models are supported")
    if estimator.booster_.pandas_categorical != [list(v) for v in CATEGORIES.values()]:
        raise ValueError("LightGBM categories differ from the pinned training categories")
    trees: list[list[Node]] = []
    for info in estimator.booster_.dump_model()["tree_info"]:
        trees.append([])
        _lightgbm_tree(info["tree_structure"], trees[-1])
    return trees, [0.0, 1.0]


FAMILIES = {
    "ExtraTreesClassifier": _forest,
    "RandomForestClassifier": _forest,
    "XGBClassifier": _xgboost,
    "LGBMClassifier": _lightgbm,
}


def _convert_model(blob: dict) -> dict[str, np.ndarray]:
    automl = blob["model"]
    transformer = automl._transformer
    cat, num = list(transformer._cat_columns), list(transformer._num_columns)
    if cat != list(CATEGORIES):
        raise ValueError(f"Unexpected categorical columns {cat}")
    imputer = transformer.transformer.transformers_[0]
    if list(imputer[2]) != num or not set(cat + num) <= set(blob["feature_columns"]):
        raise ValueError("Transformer columns do not match the predictor's feature columns")
    estimator = automl.model._model
    if (family := FAMILIES.get(type(estimator).__name__)) is None:
        raise ValueError(f"Unsupported estimator {type(estimator).__name__}")
    trees, link = family(estimator)
    return _flatten(trees) | {
        "link": np.asarray(link, np.float64),
        "medians": np.asarray(imputer[1].statistics_, np.float64),
        "columns": np.frombuffer("\n".join(cat + num).encode(), np.uint8).copy(),
        "n_categorical": np.asarray([len(cat)], np.int32),
    }


def _verified(source: Path, relative: str) -> bytes:
    data = (source / relative).read_bytes()
    if (actual := hashlib.sha256(data).hexdigest()) != SHA256[relative]:
        raise ValueError(f"{relative}: SHA-256 mismatch {actual} != {SHA256[relative]}")
    return data


def convert(source: str | Path = SOURCE_DIR, output: str | Path = Path("weights/proton_potts") / FILENAME) -> Path:
    source, output = Path(source), Path(output)
    warnings.filterwarnings("ignore")
    tensors: dict[str, np.ndarray] = {}
    for kind in KINDS:
        for fold in range(N_FOLDS):
            blob = pickle.loads(_verified(source, f"{kind}/fold{fold + 1}.pkl"))
            tensors |= {f"{kind}.{fold}.{key}": value for key, value in _convert_model(blob).items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata={"revision": REVISION, "format": "tree-ensemble-v2"})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(SOURCE_DIR))
    parser.add_argument("--output", type=Path, default=Path("weights/proton_potts") / FILENAME)
    print(convert(**vars(parser.parse_args())))
