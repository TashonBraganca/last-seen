"""Market ranking, paired identity bootstrap, and auditable re-ranking."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from scipy import sparse
from torch.nn import functional as F

from market import AGES

BOOTSTRAP_SEED = 413
BOOTSTRAP_DRAWS = 2000


def unit(x):
    return F.normalize(x.float(), dim=-1)


def retrieval(gallery_feature, query_feature, query, gallery, rerank=None):
    """Return per-query AP and rank-1 as fractions. Drop same identity/camera."""
    q = unit(query_feature).cuda()
    g = unit(gallery_feature).cuda()
    qid, qcam = torch.as_tensor(query.pid, device="cuda"), torch.as_tensor(query.camera, device="cuda")
    gid = torch.as_tensor(gallery.pid, device="cuda")
    gcam = torch.as_tensor(gallery.camera, device="cuda")
    rows = []
    for first in range(0, len(query), 128):
        section = slice(first, first + 128)
        sim = q[section] @ g.T
        if rerank is not None:
            sim = rerank(first, sim)
        same = qid[section, None] == gid
        invalid = same & (qcam[section, None] == gcam)
        rows.append(score_rows(sim, same & ~invalid, invalid).cpu().numpy())
    result = np.concatenate(rows)
    assert np.isfinite(result).all(), "Every query needs a cross-camera positive"
    return result


def score_rows(sim, positive, invalid):
    valid_positive = positive & ~invalid
    order = sim.masked_fill(invalid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    ranked = valid_positive.gather(1, order)
    cumulative = ranked.cumsum(1)
    rank = torch.arange(1, ranked.shape[1] + 1, device=ranked.device, dtype=torch.float32)
    ap = (ranked * (cumulative / rank)).sum(1) / cumulative[:, -1]
    hit = ranked[:, 0].float().masked_fill(cumulative[:, -1] == 0, float("nan"))
    return torch.stack((ap, hit), dim=1)


@lru_cache(maxsize=32)
def identity_draws(n):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAP_DRAWS).astype(np.float32)


def summarize_values(values, pids, names):
    if not len(values):
        return {"n_queries": 0, "n_ids": 0, **{name: None for name in names}}
    unique, index = np.unique(pids, return_inverse=True)
    counts = np.bincount(index)
    sums = np.column_stack([np.bincount(index, weights=column) for column in values.T])
    means = 100 * values.mean(axis=0)
    ci = None
    if len(unique) >= 20:
        samples = identity_draws(len(unique))
        draws = 100 * (samples @ sums) / (samples @ counts)[:, None]
        ci = np.quantile(draws, (0.025, 0.975), axis=0)
    result = {"n_queries": len(values), "n_ids": len(unique)}
    for i, name in enumerate(names):
        result[name] = float(means[i])
        result[name + "_ci95"] = None if ci is None else ci[:, i].tolist()
    return result


def summarize_reid(values, pids, attr, comparator=None):
    ages = np.asarray([attr.get(pid, (0,))[0] for pid in pids])
    good = np.isfinite(values).all(axis=1)
    names = ("mAP", "rank1")
    metrics = {"all": summarize_values(values[good], pids[good], names)}
    for number, name in AGES:
        subset = good & (ages == number)
        metrics[name] = summarize_values(values[subset], pids[subset], names)
    if comparator is not None:
        metrics["paired_gain"] = summarize_reid(values - comparator, pids, attr)
    return metrics


def multi_query(q, query, supporting, support):
    """Pool all clean crops of the same identity and camera."""
    groups = defaultdict(list)
    for index, key in enumerate(zip(query.pid, query.camera)):
        groups[key].append(q[index])
    for index, key in enumerate(zip(support.pid, support.camera)):
        groups[key].append(supporting[index])
    averages = {key: unit(torch.stack(group).float().mean(0))
                for key, group in groups.items()}
    pooled = torch.stack([averages[key] for key in zip(query.pid, query.camera)])
    count = np.asarray([len(groups[key]) for key in zip(query.pid, query.camera)])
    return pooled, count


def sighting_expansion(q, g, query, gallery, weight, top_k, remove_camera=False):
    """Use top-k oracle confirmation, remove the confirmed item from both arms."""
    q, g = unit(q).cuda(), unit(g).cuda()
    qid = torch.as_tensor(query.pid, device="cuda")
    qcam = torch.as_tensor(query.camera, device="cuda")
    gid = torch.as_tensor(gallery.pid, device="cuda")
    gcam = torch.as_tensor(gallery.camera, device="cuda")
    baseline, expanded, confirmed_at = [], [], []
    for first in range(0, len(query), 128):
        row = slice(first, first + 128)
        sim = q[row] @ g.T
        same = qid[row, None] == gid
        invalid = same & (qcam[row, None] == gcam)
        positive = same & ~invalid
        top = sim.masked_fill(invalid, -torch.inf).topk(top_k, dim=1).indices
        hits = positive.gather(1, top)
        nearest = hits.to(torch.int32).argmax(1)
        valid = hits.any(1)
        confirmed = top.gather(1, nearest[:, None]).squeeze(1)
        remove = invalid.clone()
        if remove_camera:
            remove |= valid[:, None] & (gcam == gcam[confirmed, None])
        else:
            row_ids = torch.arange(len(valid), device="cuda")[valid]
            remove[row_ids, confirmed[valid]] = True
        updated = torch.where(valid[:, None], unit((1 - weight) * q[row] + weight * g[confirmed]), q[row])
        before = score_rows(sim, positive, remove)
        after = score_rows(updated @ g.T, positive, remove)
        baseline.append(before.cpu().numpy())
        expanded.append(after.cpu().numpy())
        confirmed_at.append(torch.where(valid, nearest + 1, 0).cpu().numpy())
    return np.concatenate(expanded), np.concatenate(baseline), np.concatenate(confirmed_at)


def rerank_graph(features, k1, k2):
    """Build Zhong's reciprocal neighbours in bounded blocks, then sparse weights."""
    x = unit(features).cuda()
    n = len(x)
    if not (1 <= k2 <= k1 < n):
        raise ValueError((k1, k2, n))
    all_neighbors, furthest = [], []
    for first in range(0, n, 256):
        sim = x[first:first + 256] @ x.T
        all_neighbors.append(sim.topk(k1 + 1, dim=1).indices.int().cpu().numpy())
        furthest.append((2 - 2 * sim.min(dim=1).values).clamp_min(1e-6).square().cpu().numpy())
    initial = np.concatenate(all_neighbors)
    furthest = np.concatenate(furthest)
    assert (initial[:, 0] == np.arange(n)).mean() > 0.98, "Unexpected identical features"
    # Include self for exact duplicates as in the original reciprocal construction.
    for i in np.flatnonzero(initial[:, 0] != np.arange(n)):
        position = np.where(initial[i] == i)[0]
        if len(position):
            initial[i, [0, position[0]]] = initial[i, [position[0], 0]]
        else:
            initial[i, 1:] = initial[i, :-1]
            initial[i, 0] = i
    smaller = int(np.around(k1 / 2)) + 1

    def reciprocal(index, size):
        forward = initial[index, :size]
        backward = initial[forward, :size]
        return forward[(backward == index).any(axis=1)]

    vectors = x.cpu().numpy()
    inds, weights, offsets = [], [], [0]
    for i in range(n):
        original = reciprocal(i, k1 + 1)
        expansion = [original]
        for candidate in original:
            neighbour_set = reciprocal(candidate, smaller)
            if np.isin(neighbour_set, original).sum() > 2 * len(neighbour_set) / 3:
                expansion.append(neighbour_set)
        indices = np.unique(np.concatenate(expansion))
        dist = np.clip(2 - 2 * (vectors[indices] @ vectors[i]), 0, None) ** 2 / furthest[i]
        weight = np.exp(-dist)
        inds.extend(indices)
        weights.extend(weight / weight.sum())
        offsets.append(len(inds))
    matrix = sparse.csr_matrix((np.asarray(weights, np.float32), inds, offsets), shape=(n, n))
    if k2 > 1:
        avg = sparse.csr_matrix((np.full(n * k2, 1 / k2, dtype=np.float32),
                                 initial[:, :k2].ravel(), np.arange(n + 1) * k2), shape=(n, n))
        matrix = (avg @ matrix).tocsr()
    return matrix, furthest


def jaccard_scorer(matrix, furthest, n_query, original_weight):
    """Compute the original sparse Jaccard distance for the rows ranked next."""
    inverted = matrix.tocsc()
    n_gallery = matrix.shape[0] - n_query

    def score(first, sim):
        intersections = np.zeros((len(sim), n_gallery), dtype=np.float32)
        for j in range(len(sim)):
            index = first + j
            p, q = matrix.indptr[index:index + 2]
            for column, value in zip(matrix.indices[p:q], matrix.data[p:q]):
                a, b = inverted.indptr[column:column + 2]
                rows = inverted.indices[a:b]
                start = np.searchsorted(rows, n_query)
                gallery_rows = rows[start:] - n_query
                intersections[j, gallery_rows] += np.minimum(value, inverted.data[a+start:b])
        intersections = torch.as_tensor(intersections, device=sim.device)
        jaccard = 1 - intersections / (2 - intersections)
        scale = torch.as_tensor(furthest[first:first + len(sim)], device=sim.device)[:, None]
        original = (2 - 2 * sim).clamp_min(0).square() / scale
        return -(jaccard * (1 - original_weight) + original * original_weight)

    return score

