import argparse
import time
import cv2
import imageio
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim



def strength_gate(E: torch.Tensor, A: torch.Tensor, q: float = 0.7):
    """
    """
    mask = (E > 0)
    vals = A[mask]
    if vals.numel() < 10:
        return E  #
    thr = torch.quantile(vals, q)
    return (E * (A >= thr).float())

def mutual_topk_edges(A: torch.Tensor, k: int, include_self: bool = False):
    """
    Mutual top-k: E = topk(A) AND topk(A)^T  (0/1)
    """
    n = A.size(0)
    k = int(max(1, min(k, n)))
    X = A.clone()
    if not include_self:
        X.fill_diagonal_(-1e9)
    idx = torch.topk(X, k=k, dim=1, largest=True).indices  # (n,k)
    E = torch.zeros_like(A)
    E.scatter_(1, idx, 1.0)
    if include_self:
        E.fill_diagonal_(1.0)
    E = E * E.t()  # mutual AND
    return E
def stable_break_loss_v2(
    Z1: torch.Tensor, Z2: torch.Tensor,
    A1: torch.Tensor, A2: torch.Tensor,
    tau: float = 0.1,
    k: int | None = None,
    q_gate: float = 0.85,          # strong-edge gate quantile
    w_stable: float = 0.1,        #
    w_break: float = 1.0,
    break_mode: str = "push",     # "push" or "hinge"
    margin: float = 0.05,         # hinge
    eps: float = 1e-6,
):
    """
      total_loss, stats(dict)
    """
    n = A1.size(0)
    if k is None:

        k = min(max(8, int(n ** 0.5)), 40)

    # ---- 1) Construct more "credible" E1/E2 (mutual topk)----
    #
    E1 = mutual_topk_edges(A1, k, include_self=False)
    E2 = mutual_topk_edges(A2, k, include_self=False)

    # ---- 2) stable / break ----
    #(1 - E1) * (1 - E2)：
    E_stable = E1 * E2  +(1 - E1) * (1 - E2)    #即 A 和 B 都为 1 时，结果才为 1。增加都为0的情况
    E_break  = E1 + E2 - 2.0 * E_stable  # XOR in {0,1} 即 A 和 B 只在一个为 1 时，结果才为 1。

    # E_break = E1 ^ E2
    # E_stable = E1 & E2

    # masks
    # E_break = (E1 ^ E2).float()  #
    # E_stable = (E1 & E2).float()  #


    # The stable edge also requires both A1 and A2 to be strong
    # (performing quantile screening on their respective stable edge sets)
    E_stable = strength_gate(E_stable, A1, q=q_gate)
    E_stable = strength_gate(E_stable, A2, q=q_gate)

    # E_break = strength_gate(E_break, torch.max(A1, A2), q=q_gate)

    # ---- 4) Similarity Map (using cosine, relatively stable)----
    Z1n = F.normalize(Z1, dim=1)
    Z2n = F.normalize(Z2, dim=1)
    S1 = (Z1n @ Z1n.t()) / max(tau, 1e-6)
    S2 = (Z2n @ Z2n.t()) / max(tau, 1e-6)
    diff = (S1 - S2).abs()

    # ---- 5)Stable: Only press diff on the "trustworthy stable edge" ----
    denom_stable = E_stable.sum() + eps
    loss_stable = (diff * E_stable).sum() / denom_stable

    # ---- 6) Break: Two modes (choose one)----
    denom_break = E_break.sum() + eps
    if break_mode == "push":
        loss_break = (diff * E_break).sum() / denom_break
    elif break_mode == "hinge":
        loss_break = (F.relu(margin - diff) * E_break).sum() / denom_break
    else:
        raise ValueError("break_mode must be 'push' or 'hinge'")

    total = w_stable * loss_stable + w_break * loss_break

    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_stable": float(loss_stable.detach().cpu()),
        "loss_break": float(loss_break.detach().cpu()),
        "stable_edges": int((E_stable > 0).sum().item()),
        "break_edges": int((E_break > 0).sum().item()),
        "diff_stable": float(diff[E_stable > 0].mean().detach().cpu()) if (E_stable > 0).any() else 0.0,
        "diff_break":  float(diff[E_break > 0].mean().detach().cpu())  if (E_break > 0).any()  else 0.0,
        "k": int(k),
        "tau": float(tau),
        "q_gate": float(q_gate),
    }
    return total, stats



#During the training phase, we no longer only learn to maintain the structure of T1/T2,
# but explicitly align the internal structure of the same superpixel between T1 and T2 (unchanged should be consistent, and changes will naturally produce residuals).
def pairwise_sim(z: torch.Tensor, tau: float = 0.2):
    """
    z: (N,D)
   Return the structurally similar matrix S: (N, N)
    """
    z = F.normalize(z, p=2, dim=1)
    S = (z @ z.T)/tau
    #Remove diagonal self similarity to avoid trivial influence:
    S = S - torch.eye(S.size(0), device=S.device) * 1e9
    return S
def CrossTimeStructureLoss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2, p: int = 0):
    """
    """
    S1 = pairwise_sim(z1, tau=tau)
    S2 = pairwise_sim(z2, tau=tau)
    if p == 1:
        return F.l1_loss(S1, S2)
    else:
        return F.mse_loss(S1, S2)



def CrossTimeChangeLoss(
    z1, z2, adj_t1, adj_t2,
    tau=0.1,
    p_strong=0.05,
    use_weight=True,
    deg_w=0.5,
    margin=0.15,          # change margin
    lam_stable=1,
    lam_node=0.01,     #default：0.001
    eps=1e-8,
    nameda=0.1
):
    # pairwise similarities
    S1 = pairwise_sim(z1, tau=tau)   # (N,N)
    S2 = pairwise_sim(z2, tau=tau)
    diff = (S1 - S2).abs()#diff:属于0到2

    # strong-edge threshold by quantile (shared)
    #Adj_t1 belongs to the range of 0 to 1, indicating the weight of the connecting edge：
    # thr = torch.quantile(((adj_t1 + adj_t2) * 0.5).reshape(-1), 1 - p_strong).detach()
    # Need to meet both requirements simultaneously：
    E1 = (adj_t1 >= nameda)        #
    E2 = (adj_t2 >= nameda)        #


    # masks
    M_change = (E1 ^ E2).float()  #As long as one of the conditions is met, assign the truth logic 1
    M_stable = (E1 & E2).float()  #If two conditions need to be met simultaneously, assign the truth logic 1

    # change mask (+ degradation)
    if use_weight:
        R_deg = ((adj_t1 - adj_t2) / (adj_t1 + eps)).clamp(0.0, 1.0)
        M_deg = E1.float() * R_deg
        M_change = M_change + deg_w * M_deg
    else:
        M_change = M_change

    # ---- losses ----
    # change: push diff >= margin  (minimize hinge)
    # hinge = F.relu(margin - diff) #diff非常小，会一直惩罚
    # loss_change = (hinge * M_change).sum() /M_change.sum().clamp_min(1.0)
    # loss_change = -(diff * M_change).sum() / (M_change.sum().clamp_min(1.0))
    # loss_change = (diff * M_change).sum() /M_change.sum().clamp_min(1.0)



    # stable: minimize diff on stable edges
    loss_stable = (diff * (M_stable)).sum() / (M_stable).sum().clamp_min(1.0)
    # loss_stable = (diff * M_stable).sum()

    # node anchor from stable edges
    #Stable training to avoid model collapse：
    w_node = M_stable.sum(dim=1)
    w_node = w_node / (w_node.sum().clamp_min(1e-6))
    w_node = w_node.clamp(max=3.0)
    d_node = (z1 - z2).pow(2).sum(dim=1)
    loss_node = (d_node * w_node).sum()


    loss = loss_stable+lam_node * loss_node


    # optional debug numbers to print
    with torch.no_grad():
        stats = {
            # "loss_change": float(loss_change),
            "loss_stable": float(loss_stable),
            "loss_node": float(loss_node),
            "M_change_den": float(M_change.sum()),
            "M_stable_den": float(M_stable.sum()),
            "diff_mean": float(diff.mean()),
            "diff_max": float(diff.max()),
        }
    return loss, stats




