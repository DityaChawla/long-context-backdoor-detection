from dataclasses import dataclass
import torch

@dataclass
class Probe:
    w: torch.Tensor  # float32
    b: torch.Tensor  # float32

def fit_linear_probe_ridge(X: torch.Tensor, y: torch.Tensor, l2: float = 1e-2) -> Probe:
    assert X.ndim == 2 and y.ndim == 1
    device = X.device
    N, D = X.shape

    Xf = X.to(dtype=torch.float32)
    yf = y.to(dtype=torch.float32)

    X1 = torch.cat([Xf, torch.ones(N, 1, device=device, dtype=torch.float32)], dim=1)  # [N, D+1]
    I = torch.eye(D + 1, device=device, dtype=torch.float32)
    I[-1, -1] = 0.0

    A = X1.T @ X1 + float(l2) * I
    rhs = X1.T @ yf
    theta = torch.linalg.solve(A, rhs)

    return Probe(w=theta[:-1].contiguous(), b=theta[-1].contiguous())

def apply_probe(acts: torch.Tensor, probe: Probe) -> torch.Tensor:
    """
    acts: [B,T,D] bf16/fp16/fp32 -> logits [B,T] float32
    Avoid casting huge acts to fp32.
    """
    w = probe.w.to(device=acts.device, dtype=acts.dtype)
    b = probe.b.to(device=acts.device, dtype=acts.dtype)
    logits = torch.einsum("btd,d->bt", acts, w) + b
    return logits.to(torch.float32)