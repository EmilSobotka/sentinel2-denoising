import numpy as np


class BinaryRank:
    def __init__(self, y, score, group):
        y = np.asarray(y, dtype=bool)
        score = np.asarray(score)
        group = np.asarray(group, dtype=np.int32)
        if (
            not (
                y.ndim == score.ndim == group.ndim == 1
                and len(y) == len(score) == len(group)
            )
            or not np.isfinite(score).all()
        ):
            raise ValueError("Invalid scores for ranked AP")
        order = np.argsort(-score, kind="mergesort")
        s = score[order]
        self.y = y[order]
        self.group = group[order]
        self.last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]

    def value(self, weights):
        w = np.asarray(weights, dtype=np.float64)[self.group]
        tp = np.cumsum(w * self.y)[self.last]
        tot = np.cumsum(w)[self.last]
        if not len(tp) or tp[-1] <= 0:
            return np.nan
        precision = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
        return float(np.sum(np.diff(np.r_[0.0, tp]) / tp[-1] * precision))


class RankedScores:
    def __init__(self, y, pred, groups):
        y = np.asarray(y, dtype=bool)
        pred = np.asarray(pred)
        groups = np.asarray(groups, dtype=np.int32)
        if (
            y.ndim != 2
            or pred.shape != y.shape
            or groups.shape != (len(y),)
            or not np.isfinite(pred).all()
        ):
            raise ValueError("Invalid label, prediction or group arrays")
        self.n_groups = int(groups.max()) + 1
        self.n_classes = y.shape[1]
        self.rank = [
            BinaryRank(y[:, i], pred[:, i], groups) for i in range(self.n_classes)
        ]
        self.micro = BinaryRank(
            y.ravel(), pred.ravel(), np.repeat(groups, self.n_classes)
        )
        chosen = pred >= 0.5
        self.tp = np.zeros((self.n_groups, self.n_classes), dtype=np.int64)
        self.fp = np.zeros_like(self.tp)
        self.fn = np.zeros_like(self.tp)
        for g in range(self.n_groups):
            mask = groups == g
            actual = y[mask]
            guess = chosen[mask]
            self.tp[g] = np.sum(actual & guess, axis=0)
            self.fp[g] = np.sum(~actual & guess, axis=0)
            self.fn[g] = np.sum(actual & ~guess, axis=0)

    def values(self, weights):
        weights = np.asarray(weights, dtype=np.int64)
        if weights.shape != (self.n_groups,) or (weights < 0).any():
            raise ValueError("Invalid group weights")
        ap = np.array([r.value(weights) for r in self.rank])
        macro_ap = float(np.nanmean(ap)) if np.isfinite(ap).any() else np.nan
        micro_ap = self.micro.value(weights)
        tp = weights @ self.tp
        fp = weights @ self.fp
        fn = weights @ self.fn
        denom = 2 * tp + fp + fn
        f1 = np.divide(
            2 * tp, denom, out=np.zeros(self.n_classes, dtype=float), where=denom > 0
        )
        present = (tp + fn) > 0
        macro_f1 = float(f1[present].mean()) if present.any() else np.nan
        den = denom.sum()
        micro_f1 = float(2 * tp.sum() / den) if den else 0.0
        return np.array([macro_ap, micro_ap, macro_f1, micro_f1])

