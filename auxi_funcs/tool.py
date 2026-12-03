import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
def build_superpixel_embeddings_from_image(
    img: np.ndarray,
    Cosup: np.ndarray,
    num_sp: int = None,
    stats: tuple = ("mean",),
    eps: float = 1e-12
) -> np.ndarray:
    """
    从原始图像像素直接得到超像素级表征 g_i（不依赖网络，适合作为baseline）。

    Args:
        img: (H, W, C) float/uint8 均可
        Cosup: (H, W) 超像素标签，默认是 1..N（你的代码是 i+1）
        num_sp: 超像素数量N；若None则用 Cosup.max()
        stats: 聚合统计量，可选 ("mean","std","min","max") 任意组合
        eps: 防止除零

    Returns:
        G: (N, D) 超像素级 embedding，其中 D = C * len(stats)
           第 i 行对应 label=i+1 的超像素。
    """
    if img.ndim != 3:
        raise ValueError(f"img must be (H,W,C), got shape={img.shape}")
    if Cosup.ndim != 2:
        raise ValueError(f"Cosup must be (H,W), got shape={Cosup.shape}")
    if img.shape[:2] != Cosup.shape:
        raise ValueError("img and Cosup spatial shapes must match")

    H, W, C = img.shape
    N = int(num_sp) if num_sp is not None else int(Cosup.max())

    # 统一转 float32，避免 uint8 溢出
    img_f = img.astype(np.float32, copy=False)

    # 输出维度
    stat_fns = []
    for s in stats:
        s = s.lower()
        if s == "mean":
            stat_fns.append(("mean", lambda x: x.mean(axis=0)))
        elif s == "std":
            stat_fns.append(("std", lambda x: x.std(axis=0)))
        elif s == "min":
            stat_fns.append(("min", lambda x: x.min(axis=0)))
        elif s == "max":
            stat_fns.append(("max", lambda x: x.max(axis=0)))
        else:
            raise ValueError(f"Unsupported stat '{s}'. Use mean/std/min/max.")
    D = C * len(stat_fns)

    G = np.zeros((N, D), dtype=np.float32)

    # 逐超像素聚合
    for sp_id in range(1, N + 1):
        mask = (Cosup == sp_id)
        pix = img_f[mask]  # (n_i, C)
        if pix.size == 0:
            # 极端情况：该label不存在
            continue

        feats = []
        for _, fn in stat_fns:
            feats.append(fn(pix))
        g = np.concatenate(feats, axis=0)  # (D,)
        G[sp_id - 1] = g

    # 可选：全局标准化，避免尺度差异影响kNN
    mu = G.mean(axis=0, keepdims=True)
    sigma = G.std(axis=0, keepdims=True)
    G = (G - mu) / (sigma + eps)

    return G


def build_superpixel_embeddings_from_node_features(
    node_feat_list,
    Cosup: np.ndarray,
    num_sp: int = None,
    pooling: str = "mean",
    l2_normalize: bool = True,
    eps: float = 1e-12
) -> np.ndarray:
    """
    从“每个超像素内部的节点特征（例如SUGCN输出feat）”聚合得到超像素级表征 g_i（推荐）。

    适配你当前 validate_model / 推理循环的输出形式：
      - 你对每个超像素 i 都会得到 feat_t1 或 feat_t2, shape (n_i, d)
      - 这里 node_feat_list[i] = feat_i 的 numpy 数组

    Args:
        node_feat_list: list长度=N，每个元素是 (n_i, d) 的 numpy 数组
        Cosup: (H, W) 超像素标签，仅用于确定N（也可不依赖）
        num_sp: 超像素数量N；若None则用 len(node_feat_list) 或 Cosup.max()
        pooling: "mean" | "median" | "max"
        l2_normalize: 是否对每个 g_i 做 L2 归一化（推荐，做kNN更稳）
        eps: 数值稳定

    Returns:
        G: (N, d) 超像素级 embedding
    """
    if num_sp is None:
        if node_feat_list is not None:
            N = len(node_feat_list)
        else:
            N = int(Cosup.max())
    else:
        N = int(num_sp)

    if node_feat_list is None or len(node_feat_list) != N:
        raise ValueError(f"node_feat_list must be length N={N}, got {None if node_feat_list is None else len(node_feat_list)}")

    # 推断 d
    d = int(node_feat_list[0].shape[1])
    G = np.zeros((N, d), dtype=np.float32)

    pooling = pooling.lower()
    for i in range(N):
        X = node_feat_list[i]
        if X is None or X.size == 0:
            continue
        X = X.astype(np.float32, copy=False)

        if pooling == "mean":
            g = X.mean(axis=0)
        elif pooling == "median":
            g = np.median(X, axis=0)
        elif pooling == "max":
            g = X.max(axis=0)
        else:
            raise ValueError("pooling must be one of: mean, median, max")

        if l2_normalize:
            norm = np.linalg.norm(g) + eps
            g = g / norm

        G[i] = g

    return G


#
# G_t1 = build_superpixel_embeddings_from_node_features(feat_list_t1, Cosup, pooling="mean")
# G_t2 = build_superpixel_embeddings_from_node_features(feat_list_t2, Cosup, pooling="mean")

def build_contact_adjacency_from_labels(Cosup: np.ndarray, num_sp: int) -> np.ndarray:
    """
    基于超像素标签图Cosup，构建“共享边界接触邻接”矩阵 M (N×N, 0/1)。
    - Cosup: (H,W) 标签，通常为 1..N
    - num_sp: N
    返回:
      M: (N,N) float32, M[i,j]=1 表示 i 与 j 接触相邻（无向）
    """
    H, W = Cosup.shape
    N = int(num_sp)
    M = np.zeros((N, N), dtype=np.float32)

    # 右邻接（水平边界）
    a = Cosup[:, :-1]
    b = Cosup[:, 1:]
    mask = (a != b)
    if np.any(mask):
        u = a[mask].astype(np.int64) - 1
        v = b[mask].astype(np.int64) - 1
        M[u, v] = 1.0
        M[v, u] = 1.0

    # 下邻接（垂直边界）
    a = Cosup[:-1, :]
    b = Cosup[1:, :]
    mask = (a != b)
    if np.any(mask):
        u = a[mask].astype(np.int64) - 1
        v = b[mask].astype(np.int64) - 1
        M[u, v] = 1.0
        M[v, u] = 1.0

    # 去掉自环
    np.fill_diagonal(M, 0.0)
    return M

def build_knn_structure_graph(G: np.ndarray, M: np.ndarray, k: int) -> np.ndarray:
    """
    在候选邻接 M 的约束下，对每个节点 i 在其候选邻居集合中取 k 个最近邻，构建结构图 S (0/1)。
    - G: (N,d) 超像素embedding
    - M: (N,N) 候选邻接（接触邻接）
    - k: 近邻数（建议 20~60 或 sqrt(N)）
    返回:
      S: (N,N) float32, 0/1，有向kNN图（可选后面对称化）
    """
    N = G.shape[0]
    S = np.zeros((N, N), dtype=np.float32)

    # 预先计算两两距离（N不大时可行；N~2500仍可接受）
    # dist[i,j] = ||Gi - Gj||^2
    # 用 (a-b)^2 = a^2 + b^2 - 2ab 计算更快
    G2 = np.sum(G * G, axis=1, keepdims=True)  # (N,1)
    dist = G2 + G2.T - 2.0 * (G @ G.T)         # (N,N)
    dist = np.maximum(dist, 0.0)

    for i in range(N):
        cand = np.where(M[i] > 0)[0]  # 候选邻居索引
        if cand.size == 0:
            continue

        # 候选内取最近k个
        di = dist[i, cand]
        kk = min(k, cand.size)
        nn_idx = cand[np.argpartition(di, kk - 1)[:kk]]
        S[i, nn_idx] = 1.0

    np.fill_diagonal(S, 0.0)
    return S

def higher_order_expand_binary(S: np.ndarray, order: int = 3) -> np.ndarray:
    """
    高阶结构扩展：S + S^2 + ... + S^order，然后取 sign 得到 0/1 可达结构。
    - S: (N,N) 0/1
    返回:
      S_ho: (N,N) 0/1
    """
    N = S.shape[0]
    S0 = (S > 0).astype(np.float32)

    acc = S0.copy()
    power = S0.copy()
    for _ in range(2, order + 1):
        power = power @ S0
        acc = acc + power

    S_ho = (acc > 0).astype(np.float32)
    np.fill_diagonal(S_ho, 0.0)
    return S_ho

def compute_struct_change_score(S3_t1: np.ndarray, S3_t2: np.ndarray, normalize: bool = True, eps: float = 1e-12) -> np.ndarray:
    """
    结构变化分数：对每个 i 比较第 i 行结构邻域是否变化。
    - S3_t1, S3_t2: (N,N) 0/1
    返回:
      score_struct: (N,) float32
    """
    diff = np.abs(S3_t1 - S3_t2)  # (N,N)
    score = diff.sum(axis=1).astype(np.float32)  # L1行差

    if normalize:
        denom = (S3_t1.sum(axis=1) + S3_t2.sum(axis=1) + eps).astype(np.float32)
        score = score / denom

    return score


def fuse_feat_and_struct_scores(score_feat, score_struct, lam: float = 0.3):
    """
    score = (1-lam)*feat + lam*struct
    """
    score_feat = np.asarray(score_feat, dtype=np.float32)
    score_struct = np.asarray(score_struct, dtype=np.float32)

    # 归一化到同一尺度（很重要，否则融合会偏向某一项）
    def _minmax(x):
        mn, mx = float(x.min()), float(x.max())
        return (x - mn) / (mx - mn + 1e-12)

    sf = _minmax(score_feat)
    ss = _minmax(score_struct)

    return (1.0 - lam) * sf + lam * ss

def compute_hierarchical_change_score(
    H_t1: torch.Tensor,
    H_t2: torch.Tensor,
    mode: str = "l1"
) -> torch.Tensor:
    """
    计算层级结构传播后的变化分数（超像素级）

    Args:
        H_t1: (N, d_h) 超像素在 t1 的结构传播后表示
        H_t2: (N, d_h) 超像素在 t2 的结构传播后表示
        mode: "l1" 或 "l2"

    Returns:
        score: (N,) 每个超像素的变化强度
    """
    if mode == "l1":
        score = torch.mean(torch.abs(H_t1 - H_t2), dim=1)
    elif mode == "l2":
        score = torch.norm(H_t1 - H_t2, p=2, dim=1)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return score


#----------------------------四领域思路方法-----------------------------------#
def build_4neigh_pixel_edges_in_superpixel(Cosup, sp_id):
    # coords: list of (y,x)
    coords = np.argwhere(Cosup == sp_id)

    # 保险：确保 coords 是 (n,2)
    coords = np.asarray(coords)
    if coords.ndim != 2 or coords.shape[1] != 2:
        coords = coords.reshape(-1, 2)

    # 建立从 (y,x) 到局部索引的映射
    coord2idx = { (int(y), int(x)): i for i, (y, x) in enumerate(coords) }

    edges = []
    for i in range(coords.shape[0]):
        y = int(coords[i, 0])
        x = int(coords[i, 1])

        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            ny = y + dy
            nx = x + dx
            j = coord2idx.get((ny, nx), None)
            if j is not None:
                edges.append((i, j))

    return coords, np.asarray(edges, dtype=np.int64)


def build_relation_line_graph(edges_px: np.ndarray, num_nodes_sp: int):
    """
    把“像素对边”当成关系节点（edge->node），构建关系图的边（line graph）。
    两条关系边如果共享像素端点，则在关系图中相连。

    Parameters
    ----------
    edges_px : (m,2) int, 像素对 (u,v) with u<v, u/v 是超像素内部局部索引
    num_nodes_sp : int, 超像素内部像素节点数 n_sp

    Returns
    -------
    edge2pix : (m,2) int, 第e条关系节点对应的像素端点 (u,v)
    edge_index_R : (2, mR) int, 关系图边索引（无向，已双向展开）
                  其中节点编号是关系节点编号 e=0..m-1
    """
    m = edges_px.shape[0]
    if m == 0:
        return edges_px, np.zeros((2, 0), dtype=np.int64)

    # 建立 “像素端点 -> incident relation edges(关系节点编号列表)” 的倒排表
    incident = [[] for _ in range(num_nodes_sp)]
    for e, (u, v) in enumerate(edges_px):
        incident[u].append(e)
        incident[v].append(e)

    # 如果两条关系共享端点，则连边
    rel_edges = set()
    for v in range(num_nodes_sp):
        inc = incident[v]
        L = len(inc)
        if L <= 1:
            continue
        # 完全连接该端点关联的所有关系节点
        for a in range(L):
            ea = inc[a]
            for b in range(a + 1, L):
                eb = inc[b]
                rel_edges.add((ea, eb))
                rel_edges.add((eb, ea))  # 双向

    if len(rel_edges) == 0:
        edge_index_R = np.zeros((2, 0), dtype=np.int64)
    else:
        rel_edges = np.array(list(rel_edges), dtype=np.int64)
        edge_index_R = rel_edges.T  # (2, mR)

    return edges_px, edge_index_R


def add_self_loops(edge_index, num_nodes, device):
    # edge_index: (2, E)
    loop = torch.arange(num_nodes, device=device)
    loop_index = torch.stack([loop, loop], dim=0)  # (2, N)
    return torch.cat([edge_index, loop_index], dim=1)

def gcn_norm(edge_index, num_nodes, device):
    """
    返回每条边的归一化权重 w_e = 1/sqrt(deg[u]*deg[v])（含自环后）
    """
    row, col = edge_index  # u -> v
    deg = torch.zeros(num_nodes, device=device)
    deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float32))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    w = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return w

class SparseGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index):
        """
        x: (N, Fin)
        edge_index: (2, E)  (u->v)
        """
        device = x.device
        N = x.size(0)

        edge_index2 = add_self_loops(edge_index, N, device)
        w = gcn_norm(edge_index2, N, device)  # (E+N,)

        row, col = edge_index2
        xw = self.lin(x)  # (N, Fout)

        out = torch.zeros_like(xw)
        # message passing: out[v] += w_e * xw[u] for edge u->v
        out.index_add_(0, col, xw[row] * w.unsqueeze(1))
        return out

class RelGCN(nn.Module):
    def __init__(self, in_dim, hid_dim=32, out_dim=32, dropout=0.2):
        super().__init__()
        self.gcn1 = SparseGCNLayer(in_dim, hid_dim)
        self.gcn2 = SparseGCNLayer(hid_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.gcn1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gcn2(x, edge_index)
        return x


@torch.no_grad()
def rel_gcn_score_for_one_sp(rel_gcn, device, F_rel_t1, F_rel_t2, edge_index_R):
    """
    返回该超像素的关系变化分数（标量）
    """
    # 没有边就返回 0
    if F_rel_t1.shape[0] == 0 or edge_index_R.shape[1] == 0:
        return 0.0

    x1 = torch.from_numpy(F_rel_t1).to(device).float()
    x2 = torch.from_numpy(F_rel_t2).to(device).float()
    ei = torch.from_numpy(edge_index_R).to(device).long()

    h1 = rel_gcn(x1, ei)  # (m_edges, d)
    h2 = rel_gcn(x2, ei)

    # 关系节点差异 -> 超像素分数
    score = torch.mean(torch.abs(h1 - h2)).item()
    return score



def sample_negative_edges(num_nodes, num_neg, device):
    # 随机采样负边 (u,v)，允许采到正边的概率极低；想更严格可加过滤
    u = torch.randint(0, num_nodes, (num_neg,), device=device)
    v = torch.randint(0, num_nodes, (num_neg,), device=device)
    mask = (u != v)
    return u[mask], v[mask]

def edge_recon_bce_loss(z, edge_index_pos, num_neg=1024):
    """
    z: (N,d) 关系节点embedding
    edge_index_pos: (2,E) 正边（关系图真实边）
    """
    device = z.device
    N = z.size(0)

    # 正边打分
    up, vp = edge_index_pos[0], edge_index_pos[1]
    pos_logits = (z[up] * z[vp]).sum(dim=1)  # dot product
    pos_labels = torch.ones_like(pos_logits)

    # 负边采样 & 打分
    un, vn = sample_negative_edges(N, num_neg, device)
    neg_logits = (z[un] * z[vn]).sum(dim=1)
    neg_labels = torch.zeros_like(neg_logits)

    logits = torch.cat([pos_logits, neg_logits], dim=0)
    labels = torch.cat([pos_labels, neg_labels], dim=0)

    return F.binary_cross_entropy_with_logits(logits, labels)


def precompute_relgraph_cache(Cosup):
    """
    返回：
      idx_flat_list: list[sp_id] -> 1D flat indices of pixels in this superpixel
      edge2pix_list: list[sp_id] -> (m,2) local pixel indices for each pixel-edge
      edge_indexR_list: list[sp_id] -> (2,E) line-graph edges among relations
      coords_list: list[sp_id] -> (n_sp,2) (y,x) coords (可选，调试用)
    注意：sp_id 从 1..N（0一般是背景/无效）
    """
    H, W = Cosup.shape[:2]
    num_sp = int(Cosup.max())

    idx_flat_list = [None] * (num_sp + 1)
    edge2pix_list = [None] * (num_sp + 1)
    edge_indexR_list = [None] * (num_sp + 1)
    coords_list = [None] * (num_sp + 1)

    # 预先把标签展平，方便取 idx
    Cosup_flat = Cosup.reshape(-1)

    for sp_id in range(1, num_sp + 1):
        # 1) 该超像素所有像素的 flat 索引
        idx_flat = np.flatnonzero(Cosup_flat == sp_id).astype(np.int64)
        idx_flat_list[sp_id] = idx_flat

        # 像素太少：直接给空图
        if idx_flat.size < 2:
            edge2pix_list[sp_id] = np.zeros((0, 2), dtype=np.int64)
            edge_indexR_list[sp_id] = np.zeros((2, 0), dtype=np.int64)
            coords_list[sp_id] = np.zeros((0, 2), dtype=np.int64)
            continue

        # 2) coords: (n_sp,2) => (y,x)
        ys = idx_flat // W
        xs = idx_flat % W
        coords = np.stack([ys, xs], axis=1).astype(np.int64)
        coords_list[sp_id] = coords

        # 3) 4邻域像素边（局部索引）
        coord2local = {(int(y), int(x)): i for i, (y, x) in enumerate(coords)}
        edges_px = []
        for i in range(coords.shape[0]):
            y = int(coords[i, 0]); x = int(coords[i, 1])
            for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                j = coord2local.get((y + dy, x + dx), None)
                if j is not None and i < j:
                    edges_px.append((i, j))
        edges_px = np.asarray(edges_px, dtype=np.int64)

        if edges_px.shape[0] == 0:
            edge2pix_list[sp_id] = np.zeros((0, 2), dtype=np.int64)
            edge_indexR_list[sp_id] = np.zeros((2, 0), dtype=np.int64)
            continue

        # 4) line graph（关系→节点）
        edge2pix, edge_index_R = build_relation_line_graph(edges_px, num_nodes_sp=coords.shape[0])

        edge2pix = np.asarray(edge2pix, dtype=np.int64)
        edge_index_R = np.asarray(edge_index_R, dtype=np.int64)

        # 保险：确保 edge_index_R 是 (2,E)
        if edge_index_R.ndim == 2 and edge_index_R.shape[0] != 2 and edge_index_R.shape[1] == 2:
            edge_index_R = edge_index_R.T

        edge2pix_list[sp_id] = edge2pix
        edge_indexR_list[sp_id] = edge_index_R

    return idx_flat_list, edge2pix_list, edge_indexR_list, coords_list

#----------------------------四领域思路方法-----------------------------------#