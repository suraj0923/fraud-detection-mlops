"""Population stability index on model inputs. Needs no labels."""
import numpy as np

from models import matrix
from simulate import FEATURES

PSI_LIMIT = .2  # rule of thumb


def baseline(rows):
    x = matrix(rows)
    out = {}
    for i, name in enumerate(FEATURES):
        edges = np.unique(np.quantile(x[:, i], np.linspace(0, 1, 11))[1:-1])
        out[name] = dict(edges=edges.tolist(), share=_share(x[:, i], edges))
    return out


def _share(values, edges):
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return (counts / len(values)).tolist()


def psi(base, rows):
    x = matrix(rows)
    scores = {}
    for i, name in enumerate(FEATURES):
        e = np.clip(base[name]["share"], 1e-4, None)
        a = np.clip(_share(x[:, i], base[name]["edges"]), 1e-4, None)
        scores[name] = round(float(np.sum((a - e) * np.log(a / e))), 4)
    return scores
