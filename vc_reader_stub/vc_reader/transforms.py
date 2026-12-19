import torch


class Normalize:
    def __init__(self, mode, nonzero=False, masked=False, eps=1e-6):
        if mode != "zscore" or masked:
            raise NotImplementedError(f"stub supports zscore (nonzero True/False, unmasked) only, got {mode}, masked={masked}")
        self.nonzero, self.eps = bool(nonzero), float(eps)

    def batch(self, x, targets=None):
        if isinstance(x, dict):
            raise NotImplementedError("masked path not supported by the stub")
        xf = x.to(torch.float64)
        out = torch.empty_like(xf)
        for b in range(xf.shape[0]):                     # normalize_crop runs per crop
            v = xf[b]
            m = (v != 0) if self.nonzero else torch.ones_like(v, dtype=torch.bool)
            cnt = int(m.sum())
            if cnt == 0:
                out[b] = 0.0
                continue
            sel = v[m]
            mean = sel.mean()
            std = torch.sqrt(((sel - mean) ** 2).mean())   # population std, ddof = 0
            div = torch.clamp(std, min=self.eps)
            o = (v - mean) / div
            if self.nonzero:
                o = torch.where(m, o, torch.zeros_like(o))
            out[b] = o
        return out.to(torch.float32)


class Image:   # only referenced by the masked path (not used by zscore_nonzero)
    def __init__(self, *a, **k):
        pass


class ValidMask:
    def __init__(self, *a, **k):
        pass
