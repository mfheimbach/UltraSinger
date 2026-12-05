"""Gradient-boosted regression trees as plain numpy arrays (no pickle: loading never runs code); the same
layout as modules.Pitcher.pitch_context's model (after MrDix's fork, MIT), for any number of features and
outputs. A node with feature -1 is a leaf adding its value; otherwise a row goes left when its feature is
at most the threshold (missing: missing_left). Output k = baseline[k] + the leaves of its trees."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from dataclasses import dataclass, field

import numpy as np

KIND = "ultrasinger-ng-trees"
FORMAT = 1


@dataclass
class Trees:
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    missing_left: np.ndarray
    value: np.ndarray
    tree_root: np.ndarray
    tree_output: np.ndarray
    baseline: np.ndarray
    names: tuple = ()
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.feature = np.asarray(self.feature, np.int32)
        self.threshold = np.asarray(self.threshold, float)
        self.left, self.right = np.asarray(self.left, np.int32), np.asarray(self.right, np.int32)
        self.missing_left = np.asarray(self.missing_left, bool)
        self.value = np.asarray(self.value, float)
        self.tree_root, self.tree_output = np.asarray(self.tree_root, np.int32), np.asarray(self.tree_output, np.int32)
        self.baseline = np.asarray(self.baseline, float)
        n = len(self.feature)
        inner = self.feature >= 0
        idx = np.arange(n)
        if any(len(a) != n for a in (self.threshold, self.left, self.right, self.missing_left, self.value)):
            raise ValueError("node arrays differ in length")
        if len(self.tree_root) != len(self.tree_output) or self.tree_output.max(initial=0) >= len(self.baseline):
            raise ValueError("tree arrays do not fit")
        if self.names and self.feature.max(initial=-1) >= len(self.names):
            raise ValueError("a node asks for a feature that does not exist")
        for child in (self.left, self.right):
            if (child[inner] <= idx[inner]).any() or (child[inner] >= n).any():
                raise ValueError("a node leads outside of its tree")
        depth = np.zeros(n, int)
        for parent in np.flatnonzero(inner):
            depth[self.left[parent]] = max(depth[self.left[parent]], depth[parent] + 1)
            depth[self.right[parent]] = max(depth[self.right[parent]], depth[parent] + 1)
        self.depth = int(depth.max(initial=0))

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        out = np.empty((len(x), len(self.baseline)))
        groups = [np.flatnonzero(self.tree_output == k) for k in range(len(self.baseline))]
        for a in range(0, len(x), 256):
            xs = x[a:a + 256]
            rows = np.arange(len(xs))[:, None]
            node = np.broadcast_to(self.tree_root, (len(xs), len(self.tree_root))).copy()
            for _ in range(self.depth):
                f = self.feature[node]
                inner = f >= 0
                if not inner.any():
                    break
                v = xs[rows, np.maximum(f, 0)]
                go_left = np.where(np.isnan(v), self.missing_left[node], v <= self.threshold[node])
                node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)
            leaves = self.value[node]
            for k, trees in enumerate(groups):
                out[a:a + len(xs), k] = self.baseline[k] + leaves[:, trees].sum(axis=1)
        return out


def from_sklearn(regressors: list, names: tuple, check: np.ndarray) -> Trees:
    """The trees of fitted HistGradientBoostingRegressors (one per output); the export must predict what
    scikit-learn predicts."""
    parts = {k: [] for k in ("feature", "threshold", "left", "right", "missing_left", "value")}
    roots, outputs, baseline, total = [], [], [], 0
    for output, reg in enumerate(regressors):
        baseline.append(float(np.ravel(reg._baseline_prediction)[0]))
        for iteration in reg._predictors:
            for predictor in iteration:
                nodes = predictor.nodes
                leaf = nodes["is_leaf"].astype(bool)
                parts["feature"].append(np.where(leaf, -1, nodes["feature_idx"].astype(np.int64)))
                parts["threshold"].append(np.where(leaf, 0.0, nodes["num_threshold"]))
                parts["left"].append(np.where(leaf, 0, nodes["left"].astype(np.int64) + total))
                parts["right"].append(np.where(leaf, 0, nodes["right"].astype(np.int64) + total))
                parts["missing_left"].append(nodes["missing_go_to_left"].astype(bool) & ~leaf)
                parts["value"].append(np.where(leaf, nodes["value"], 0.0))
                roots.append(total)
                outputs.append(output)
                total += len(nodes)
    model = Trees(**{k: np.concatenate(v) for k, v in parts.items()}, tree_root=np.array(roots),
                  tree_output=np.array(outputs), baseline=np.array(baseline), names=tuple(names))
    s = check[:2000]
    if not np.allclose(model.predict(s), np.column_stack([r.predict(s) for r in regressors]), rtol=0, atol=1e-8):
        raise RuntimeError("the exported trees do not predict what scikit-learn predicts")
    return model


def save(models: dict[str, Trees], path: str, info: dict | None = None) -> None:
    """Several named tree sets in one .npz (written through a temporary file, then put in place)."""
    arrays = {"kind": np.array(KIND), "format": np.array(FORMAT), "parts": np.array(sorted(models)),
              "info": np.array(json.dumps(info or {}))}
    for name, m in models.items():
        for k in ("feature", "threshold", "left", "right", "missing_left", "value", "tree_root", "tree_output", "baseline"):
            arrays[f"{name}.{k}"] = getattr(m, k)
        arrays[f"{name}.names"] = np.array(m.names)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".part")
    with os.fdopen(handle, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def load(path: str) -> tuple[dict[str, Trees], dict]:
    """The tree sets of a file and its info; ValueError for a file that is none (no pickle is ever read)."""
    try:
        with zipfile.ZipFile(path):
            pass
        with np.load(path, allow_pickle=False) as z:
            if str(z["kind"]) != KIND or int(z["format"]) != FORMAT:
                raise ValueError("not a trees file of this format")
            out = {}
            for name in [str(x) for x in z["parts"]]:
                g = {k: z[f"{name}.{k}"] for k in ("feature", "threshold", "left", "right", "missing_left", "value",
                                                     "tree_root", "tree_output", "baseline")}
                out[name] = Trees(**g, names=tuple(str(x) for x in z[f"{name}.names"]))
            info = json.loads(str(z["info"]))
        return out, info
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{path} is not a model file ({e!r})") from e
