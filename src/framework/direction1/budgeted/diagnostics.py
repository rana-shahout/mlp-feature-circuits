"""Post-freeze diagnostics on FIT, linear selection and assessment arrays, in that order.

Each feature matrix has shape (n, d), each oracle matrix (n, 12), L1 before L2.
Fit thresholds only on FIT. Use selection to choose feature identities and penalties.
No teacher targets or downstream nonlinear programs.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

GRID = (1e-2, 1e-4, 1e-6, 1e-8)
THRESHOLD_ROWS = 8192


def _linear(z, y, oracle):
    # Same centered, standardized columns and unpenalized bias in both families.
    targets = [np.column_stack((label, bits)).astype(np.float64)
               for label, bits in zip(y, oracle, strict=True)]
    train = np.array(z[0], dtype=np.float64, order="C", copy=True)
    mu = train.mean(axis=0)
    train -= mu
    scale = np.sqrt(np.einsum("ij,ij->j", train, train) / len(train))
    scale[scale < 1e-12] = 1.
    train /= scale
    val, assess = [(a - mu) / scale for a in z[1:]]
    n, d = train.shape
    spectrum, basis = np.linalg.eigh(train.T @ train / n)
    spectrum = np.maximum(spectrum, 0.)
    bias = targets[0].mean(axis=0)
    rhs = basis.T @ (train.T @ (targets[0] - bias) / n)
    ridge, logistic = [], []
    ridge_path, logistic_path = [], []
    start = np.zeros(d + 1)
    ok = True
    for alpha in GRID:
        weights = basis @ (rhs / (spectrum[:, None] + alpha))
        pred = val @ weights + bias
        acc = ((pred > .5) == targets[1]).mean(0)
        mse = np.square(pred - targets[1]).mean(0)
        ridge_path.append(dict(alpha=alpha, validation=acc.tolist(), mse=mse.tolist()))
        ridge.append([(-a, loss, j) for a, loss, j in zip(acc, mse, range(len(acc)))])
        # Covariance preconditioning changes coordinates only, not the penalty.
        diag = np.sqrt(.25 * spectrum + alpha)
        transform = basis / diag
        initial = np.r_[(basis.T @ start[:-1]) * diag, start[-1]]

        def objective(params):
            w = transform @ params[:-1]
            logits = train @ w + params[-1]
            errors = expit(logits) - targets[0][:, 0]
            value = (np.logaddexp(0., logits) - targets[0][:, 0] * logits).mean()
            grad = transform.T @ (train.T @ errors / n + alpha * w)
            return value + .5 * alpha * (w @ w), np.r_[grad, errors.mean()]

        result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                          options=dict(maxiter=1000, ftol=1e-13, gtol=1e-8))
        start = np.r_[transform @ result.x[:-1], result.x[-1]]
        score = val @ start[:-1] + start[-1]
        accuracy = float(np.mean((score > 0) == y[1]))
        ce = float(np.mean(np.logaddexp(0., score) - score * y[1]))
        residual = float(np.abs(result.jac).max())
        passed = bool(result.success and residual <= 1e-5)
        ok &= passed
        logistic_path.append(dict(alpha=alpha, validation=accuracy, ce=ce, iterations=int(result.nit),
                                  gradient=residual, converged=passed, message=str(result.message)))
        logistic.append((not passed, -accuracy, ce, len(logistic), start))

    choices = [min(range(len(GRID)), key=lambda i: ridge[i][j]) for j in range(len(bias))]
    penalties = np.array([GRID[i] for i in choices])
    weights = basis @ (rhs / (spectrum[:, None] + penalties))
    accuracy = (((assess @ weights + bias) > .5) == targets[2]).mean(0)
    _, _, _, index, params = min(logistic)
    score = assess @ params[:-1] + params[-1]
    fresh_logistic = (logistic_path[index]["converged"] and
                      logistic_path[index]["validation"] > ridge_path[choices[0]]["validation"][0])
    return dict(ridge=float(accuracy[0]), ridge_ok=True,
                fresh=float(np.mean((score > 0) == y[2]) if fresh_logistic else accuracy[0]),
                fresh_route="logistic" if fresh_logistic else "ridge", distributed=accuracy[1:].tolist(), linear_ok=bool(ok),
                logistic=float(np.mean((score > 0) == y[2])), logistic_ok=logistic_path[index]["converged"],
                ridge_alpha=float(penalties[0]), distributed_alpha=penalties[1:].tolist(),
                logistic_alpha=GRID[index], ridge_path=ridge_path, logistic_path=logistic_path)


def _threshold(column, targets):
    """Maximize FIT correct count at distinct value boundaries, allowing either sign."""
    order = np.argsort(column, kind="stable")
    sorted_x = column[order].astype(float)
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_x)) + 1, len(column)]
    # Moving a sample from predicted 1 to predicted 0 gains 1 - 2*y.
    gains = np.vstack([np.zeros(targets.shape[1]), (1 - 2 * targets[order].astype(float)).cumsum(0)])
    correct = gains[boundaries] + targets.sum(0)
    j = np.arange(targets.shape[1])
    low, high = correct.argmin(0), correct.argmax(0)
    invert = len(column) - correct[low, j] > correct[high, j]
    cut = boundaries[np.where(invert, low, high)]
    left = sorted_x[np.maximum(cut - 1, 0)]
    right = sorted_x[np.minimum(cut, len(column)-1)]
    threshold = np.where(cut == 0, np.nextafter(right, -np.inf),
                         np.where(cut == len(column), left, (left + right) / 2))
    return threshold, invert


def _coverage(validation, assessment, corr, distributed):
    features = validation.argmax(0)
    best = assessment[features, np.arange(len(features))]
    rows, cols = linear_sum_assignment(-validation)
    assigned = assessment[rows, cols]
    counts = {f"count{t}": int((best >= t / 100).sum()) for t in (90, 95, 99)}
    counts.update({f"matched_count{t}": int((assigned >= t / 100).sum()) for t in (90, 95, 99)})
    return dict(mean=float(best.mean()), worst=float(best.min()), best=best.tolist(),
                feature=features.tolist(), matched=float(assigned.mean()), matched_pairs=np.column_stack(
                    (rows, cols)).tolist(), matched_accuracy=assigned.tolist(),
                distributed=float(np.mean(distributed)), correlation=float(corr.max(0).mean()),
                worst_correlation=float(corr.max(0).min()), **counts)


def _alignment(z, oracle, distributed):
    train = z[0][:THRESHOLD_ROWS]
    bits = oracle[0][:THRESHOLD_ROWS]
    cuts, inverse = map(np.stack, zip(*[_threshold(col, bits) for col in train.T]))
    scores = []
    for values, truth in zip(z[1:], oracle[1:], strict=True):
        scores.append(np.stack([(((col[:, None].astype(float) > t) ^ inv) == truth).mean(0)
                                for col, t, inv in zip(values.T, cuts, inverse, strict=True)]))
    a = z[2] - np.mean(z[2], axis=0, dtype=float)
    b = oracle[2] - np.mean(oracle[2], axis=0, dtype=float)
    denom = np.outer(np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0))
    corr = np.divide(np.abs(a.T @ b), denom, out=np.zeros_like(denom), where=denom > 0).clip(0, 1)
    out = dict(correlation=corr.tolist(), threshold_accuracy=scores[1].tolist(),
               threshold_selection=scores[0].tolist(), thresholds=cuts.tolist(),
               inverted=inverse.tolist(), threshold_rows=len(bits))
    for level, s in (("l1", slice(0, 9)), ("l2", slice(9, 12))):
        out[level] = _coverage(scores[0][:, s], scores[1][:, s], corr[:, s], distributed[s])
    return out


def evaluate(z, y, oracle, native, reconstruction, x, discrete=False):
    """Return JSON-ready diagnostics. Undefined constant-column correlations score zero."""
    if not (len(z) == len(y) == len(oracle) == len(x) == 3):
        raise ValueError("Expected FIT, selection, assessment")
    for a, label, bits in zip(z, y, oracle, strict=True):
        if (a.shape != (len(label), z[0].shape[1]) or label.shape != (len(a),)
                or bits.shape != (len(a), 12) or not np.isfinite(a).all()
                or not np.isin(label, [0, 1]).all() or not np.isin(bits, [0, 1]).all()):
            raise ValueError("Malformed inputs")
    out = _linear(z, y, oracle)
    out.update(_alignment(z, oracle, out["distributed"]))
    active = z[2] != 0
    l0 = active.sum(1)
    usage = active.mean(0)
    out.update(l0=float(l0.mean()), l0_histogram=np.bincount(l0, minlength=len(usage)+1).tolist(),
               dead=float(np.mean(usage == 0)), utilization=usage.tolist(),
               native=None, reconstruction_mse=None, ceiling=None)
    if native is not None:
        logits = native[2]
        if logits.shape != (len(l0), 2) or not np.isfinite(logits).all():
            raise ValueError("Expected two finite class scores")
        out["native"] = float(np.mean(logits.argmax(1) == y[2]))
    if reconstruction is not None:
        if reconstruction[2].shape != x[2].shape or not np.isfinite(reconstruction[2]).all():
            raise ValueError("Malformed reconstruction")
        out["reconstruction_mse"] = float(np.square(reconstruction[2].astype(float) - x[2]).mean())
    if discrete:
        _, inv, counts = np.unique(z[2], axis=0, return_inverse=True, return_counts=True)
        ones = np.bincount(inv.ravel(), weights=y[2])
        errors = np.minimum(ones, counts - ones)
        out.update(ceiling=float(1 - errors.sum() / len(l0)), groups=len(counts),
                   repeated=int((counts > 1).sum()), conflicting=int((errors > 0).sum()))
    return out
