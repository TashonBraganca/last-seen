"""Scoring, six-arm linear algebra, Market-1501 ranking, and paired identity bootstrap."""
import numpy as np
import torch
import torch.nn.functional as F

BOOTSTRAP_SEED = 413
BOOTSTRAP_DRAWS = 2000


def unit(x, eps=1e-8):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def compute_rank_metrics_from_sim(sim, q_pids, q_cams, g_pids, g_cams):
    """Exact Market-1501 protocol: exclude same pid & same cam; compute AP, Rank-1, Hit@10."""
    invalid = (g_pids[None, :] == q_pids[:, None]) & (g_cams[None, :] == q_cams[:, None])
    pos = (g_pids[None, :] == q_pids[:, None]) & (~invalid)
    sim_m = sim.masked_fill(invalid, float("-inf"))
    order = torch.argsort(sim_m, dim=1, descending=True, stable=True)
    m = torch.gather(pos, 1, order).float()
    npos = m.sum(dim=1)
    assert (npos > 0).all(), "Query without any valid cross-camera positive"
    cum = m.cumsum(dim=1)
    ranks = torch.arange(1, m.shape[1] + 1, device=sim.device, dtype=torch.float32)
    ap = ((cum / ranks) * m).sum(dim=1) / npos
    hit1 = m[:, 0]
    hit10 = (m[:, :10].sum(dim=1) > 0).float()
    return ap.cpu().numpy(), hit1.cpu().numpy(), hit10.cpu().numpy()


@torch.no_grad()
def evaluate_cosine(q_feat, g_feat, q_pids, q_cams, g_pids, g_cams, batch=256):
    """Evaluate cosine similarity between unit-normalized q_feat and g_feat."""
    dev = q_feat.device
    q = unit(q_feat.float())
    g = unit(g_feat.float())
    qp = torch.as_tensor(q_pids, device=dev)
    qc = torch.as_tensor(q_cams, device=dev)
    gp = torch.as_tensor(g_pids, device=dev)
    gc = torch.as_tensor(g_cams, device=dev)
    nq = len(q_pids)
    AP = np.zeros(nq, np.float32)
    R1 = np.zeros(nq, np.float32)
    H10 = np.zeros(nq, np.float32)
    score_var_sum = 0.0
    n_blocks = 0
    for s in range(0, nq, batch):
        e = min(nq, s + batch)
        sim = q[s:e] @ g.T
        assert torch.isfinite(sim).all(), "Non-finite similarity scores detected"
        score_var_sum += float(sim.var().item())
        n_blocks += 1
        ap, r1, h10 = compute_rank_metrics_from_sim(sim, qp[s:e], qc[s:e], gp, gc)
        AP[s:e], R1[s:e], H10[s:e] = ap, r1, h10
    return {
        "AP": AP,
        "rank1": R1,
        "hit10": H10,
        "mAP": float(AP.mean() * 100.0),
        "rank1_pct": float(R1.mean() * 100.0),
        "hit10_pct": float(H10.mean() * 100.0),
        "score_var": score_var_sum / max(1, n_blocks),
    }


def fit_global_covariance(fit_views):
    """Fit global view-deviation covariance Sigma_global = (1 / (N*M)) sum C_i^T C_i.

    fit_views: float32 tensor (N, M, D) of unit-normalized view embeddings.
    Returns eigenvalues (desc, D,) and eigenvectors (D, D) where columns are eigenvectors.
    """
    N, M, D = fit_views.shape
    dev = fit_views.device
    # Accumulate in float64 for numerical accuracy
    cov = torch.zeros((D, D), dtype=torch.float64, device=dev)
    for s in range(0, N, 256):
        v = fit_views[s:s + 256].double()  # (B, M, D)
        c = v - v.mean(dim=1, keepdim=True)
        c_flat = c.reshape(-1, D)
        cov += c_flat.T @ c_flat
    cov /= float(N * M)
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp_min(0.0).float()
    evecs = evecs[:, idx].float()
    return evals, evecs


def apply_global_projector(x, evals, evecs, lam, k=None):
    """Apply P = (I + lam * Sigma_k)^(-1/2) to x (N, D) and return L2-normalized vectors."""
    if lam <= 0.0:
        return unit(x.float())
    xf = x.float()
    if k is not None and k < len(evals):
        U = evecs[:, :k]
        ev = evals[:k]
        scale = 1.0 - torch.rsqrt(1.0 + lam * ev)  # (k,)
        proj = xf @ U  # (N, k)
        out = xf - (proj * scale[None, :]) @ U.T
    else:
        scale = torch.rsqrt(1.0 + lam * evals)  # (D,)
        out = ((xf @ evecs) * scale[None, :]) @ evecs.T
    return unit(out)


def compute_local_subspaces(views, max_k=31):
    """Compute top-k singular vectors and eigenvalues of Sigma_q = (1/M) C_q^T C_q per query.

    views: float32 tensor (N_q, M, D) on GPU/CPU.
    Returns U_all (N_q, k, D) and eig_all (N_q, k).
    """
    N, M, D = views.shape
    k = min(max_k, M - 1, D)
    U_list, eig_list = [], []
    for s in range(0, N, 256):
        v = views[s:s + 256].float()
        c = v - v.mean(dim=1, keepdim=True)  # (B, M, D)
        # Thin SVD: c = U S Vh -> Vh[:, :k, :] are right singular vectors (B, k, D)
        _, S, Vh = torch.linalg.svd(c, full_matrices=False)
        U_list.append(Vh[:, :k, :].contiguous())
        eig_list.append(((S[:, :k] ** 2) / float(M)).contiguous())
    return torch.cat(U_list, dim=0), torch.cat(eig_list, dim=0)


@torch.no_grad()
def evaluate_local_qsnp(
    q_centered,
    g_centered,
    U_all,
    eig_all,
    lam,
    k,
    q_pids,
    q_cams,
    g_pids,
    g_cams,
    batch=128,
):
    """Evaluate A5 (query-specific covariance weighting) in exact O(dk) closed form.

    P_q = (I + lam * U_k diag(eig_k) U_k^T)^(-1/2)
    gamma_j = (lam * eig_j) / (1 + lam * eig_j)
    s(q, g) = (q^T g - sum_j gamma_j (u_j^T q)(u_j^T g))
              / sqrt((||q||^2 - sum_j gamma_j (u_j^T q)^2) * (||g||^2 - sum_j gamma_j (u_j^T g)^2))
    """
    dev = q_centered.device
    q = unit(q_centered.float())  # ||q||^2 = 1
    g = unit(g_centered.float())  # ||g||^2 = 1
    qp = torch.as_tensor(q_pids, device=dev)
    qc = torch.as_tensor(q_cams, device=dev)
    gp = torch.as_tensor(g_pids, device=dev)
    gc = torch.as_tensor(g_cams, device=dev)
    nq = len(q_pids)
    AP = np.zeros(nq, np.float32)
    R1 = np.zeros(nq, np.float32)
    H10 = np.zeros(nq, np.float32)
    score_var_sum = 0.0
    n_blocks = 0

    for s in range(0, nq, batch):
        e = min(nq, s + batch)
        qb = q[s:e]  # (B, D)
        if lam <= 0.0 or k <= 0:
            sim = qb @ g.T
        else:
            Uk = U_all[s:e, :k, :].to(dev)  # (B, k, D)
            ek = eig_all[s:e, :k].to(dev)   # (B, k)
            gamma = (lam * ek) / (1.0 + lam * ek)  # (B, k)

            # uq: (B, k), ug: (B, k, N_g)
            uq = torch.einsum("bkd,bd->bk", Uk, qb)
            ug = torch.einsum("bkd,gd->bkg", Uk, g)

            base_dot = qb @ g.T  # (B, N_g)
            num = base_dot - torch.einsum("bk,bkg->bg", gamma * uq, ug)
            q_norm2 = (1.0 - (gamma * (uq ** 2)).sum(dim=1, keepdim=True)).clamp_min(1e-8)
            g_norm2 = (1.0 - torch.einsum("bk,bkg->bg", gamma, ug ** 2)).clamp_min(1e-8)
            sim = num * torch.rsqrt(q_norm2 * g_norm2)

        assert torch.isfinite(sim).all(), "Non-finite local Q-SNP similarity"
        score_var_sum += float(sim.var().item())
        n_blocks += 1
        ap, r1, h10 = compute_rank_metrics_from_sim(sim, qp[s:e], qc[s:e], gp, gc)
        AP[s:e], R1[s:e], H10[s:e] = ap, r1, h10

    return {
        "AP": AP,
        "rank1": R1,
        "hit10": H10,
        "mAP": float(AP.mean() * 100.0),
        "rank1_pct": float(R1.mean() * 100.0),
        "hit10_pct": float(H10.mean() * 100.0),
        "score_var": score_var_sum / max(1, n_blocks),
    }


def verify_closed_form_algebra():
    """Unit test: closed-form O(dk) A5 must match explicit matrix P_q within 1e-5."""
    rng = torch.Generator().manual_seed(42)
    B, M, D, Ng, k = 8, 32, 64, 50, 8
    lam = 100.0
    views = unit(torch.randn(B, M, D, generator=rng))
    qc = unit(torch.randn(B, D, generator=rng))
    gc = unit(torch.randn(Ng, D, generator=rng))
    U_all, eig_all = compute_local_subspaces(views, max_k=k)

    # Closed-form
    gamma = (lam * eig_all) / (1.0 + lam * eig_all)
    uq = torch.einsum("bkd,bd->bk", U_all, qc)
    ug = torch.einsum("bkd,gd->bkg", U_all, gc)
    num = (qc @ gc.T) - torch.einsum("bk,bkg->bg", gamma * uq, ug)
    qn2 = 1.0 - (gamma * (uq ** 2)).sum(dim=1, keepdim=True)
    gn2 = 1.0 - torch.einsum("bk,bkg->bg", gamma, ug ** 2)
    sim_cf = num * torch.rsqrt(qn2 * gn2)

    # Explicit dense matrix P_q
    sim_ex = torch.zeros_like(sim_cf)
    I = torch.eye(D)
    for i in range(B):
        Uk = U_all[i]  # (k, D)
        ek = eig_all[i]
        Sig = Uk.T @ torch.diag(ek) @ Uk
        ev, V = torch.linalg.eigh(I + lam * Sig)
        P = V @ torch.diag(torch.rsqrt(ev)) @ V.T
        pq = unit(qc[i] @ P)
        pg = unit(gc @ P)
        sim_ex[i] = pq @ pg.T

    max_err = float((sim_cf - sim_ex).abs().max().item())
    # Also check lam=0 equals base cosine
    sim_zero = qc @ gc.T
    g0 = torch.zeros_like(gamma)
    num0 = (qc @ gc.T) - torch.einsum("bk,bkg->bg", g0 * uq, ug)
    err_zero = float((num0 - sim_zero).abs().max().item())
    assert max_err < 1e-5, f"Closed-form algebra mismatch: {max_err}"
    assert err_zero < 1e-6, f"Zero-lambda mismatch: {err_zero}"
    return {"max_abs_err_vs_explicit": max_err, "max_abs_err_lam0": err_zero}


def identity_bootstrap(values, pids, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS):
    """Paired bootstrap 95% CI over query identities (matches bakeoff/metrics.py)."""
    vals = np.asarray(values, dtype=np.float64)
    pids = np.asarray(pids)
    unique, inv = np.unique(pids, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    sums = np.bincount(inv, weights=vals)
    point = float(100.0 * vals.mean())
    if len(unique) < 20:
        return {"mean": point, "ci95": None, "n_queries": int(len(vals)), "n_ids": int(len(unique))}
    rng = np.random.default_rng(seed)
    n = len(unique)
    samples = rng.multinomial(n, np.full(n, 1.0 / n), size=draws).astype(np.float64)
    boot = 100.0 * (samples @ sums) / (samples @ counts)
    lo, hi = np.quantile(boot, (0.025, 0.975))
    return {
        "mean": point,
        "ci95": [float(lo), float(hi)],
        "n_queries": int(len(vals)),
        "n_ids": int(n),
    }


def paired_delta_bootstrap(vals_b, vals_a, pids, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS):
    return identity_bootstrap(np.asarray(vals_b) - np.asarray(vals_a), pids, seed=seed, draws=draws)
