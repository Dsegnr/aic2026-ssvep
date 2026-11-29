"""Fixed official interface and one globally frozen fusion, no learned state."""
from pathlib import Path
import ast
import hashlib
import pickle
import numpy as np
from uniform_fusion_math_v43 import blend


def classical_api(path):
    from classical_math_v41 import scores
    tree = ast.parse(Path(path).read_text())
    functions = {'Restricted', 'epoch_raw', 'parse', 'actual_predict'}
    constants = {'CHANNELS', 'SUBJECTS'}
    nodes = [n for n in tree.body if
             (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in functions) or
             (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in n.targets))]
    assert len(nodes) == 6
    namespace = {'np': np, 'pickle': pickle, 'scores': scores}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<frozen_v41_interface>', 'exec'), namespace)
    return namespace


def extract_function(path, name, extras=None):
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1
    namespace = {'np': np}
    namespace.update(extras or {})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<bound_' + name + '>', 'exec'), namespace)
    return namespace[name]


def fingerprint(raw):
    x = raw.astype(np.float64)
    x = x - x.mean(-1, keepdims=True)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return hashlib.sha256(np.round(x, 7).tobytes()).hexdigest()


def fused_scores(zero, neural_seeds, ecca):
    assert zero.shape == (12, 48, 8) and neural_seeds.shape == (3, 576, 8) and ecca.shape == (6, 48, 8)
    assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in (zero, neural_seeds, ecca))
    neural = neural_seeds.mean(0, dtype=np.float32).reshape(12, 48, 8)
    final = zero.copy()
    final[:6] = blend(neural[:6], ecca, .125)
    assert np.array_equal(final[6:], zero[6:])
    return final, neural
