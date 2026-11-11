"""DB5 features and Meta-Temporal ESZSL model from the archived experiment."""

import os
import random
from collections import defaultdict

import numpy as np
import scipy.io as sio
import torch
from torch import nn
from torch.utils.data import DataLoader

LPF_CUTOFF = 5.0

LPF_ORDER = 2

WIN_MS = 400.0

HOP_MS = 100.0

FEATURE_NAMES = [
    "MIN", "MAX", "MAV", "RMS", "VAR", "LOGVAR", "AAC", "DASDV", "WL", "IEMG",
    "AFB", "SD", "USTD", "ZOM", "SE",
    "AR1", "AR2", "AR3", "AR4",
    "SKEW", "KURT", "MED", "Q25", "Q75", "MAD"
]

N_FEATS_PER_CH = len(FEATURE_NAMES)

SEQ_LEN = 7

SEQ_STRIDE = 1

ATTRS = [
    "idx_flex", "idx_ext",
    "mid_flex", "mid_ext",
    "ring_flex", "ring_ext",
    "lit_flex", "lit_ext",
    "thumb_flex", "thumb_ext",
]

a = len(ATTRS)

DEVICE = "cpu"

def set_seed(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

def load_db5_mat(path: str):
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    if "data" in m:
        d = m["data"]
        out = {
            "emg": np.asarray(getattr(d, "emg", None), dtype=np.float32) if hasattr(d, "emg") else None,
            "stimulus": np.asarray(getattr(d, "stimulus", None)).astype(int).ravel() if hasattr(d, "stimulus") else None,
            "restimulus": np.asarray(getattr(d, "restimulus", None)).astype(int).ravel() if hasattr(d, "restimulus") else None,
            "repetition": np.asarray(getattr(d, "repetition", None)).astype(int).ravel() if hasattr(d, "repetition") else None,
            "rerepetition": np.asarray(getattr(d, "rerepetition", None)).astype(int).ravel() if hasattr(d, "rerepetition") else None,
            "frequency": float(getattr(d, "frequency", 200.0)),
        }
    else:
        out = {
            "emg": np.asarray(m.get("emg", None), dtype=np.float32) if "emg" in m else None,
            "stimulus": np.asarray(m.get("stimulus", None)).astype(int).ravel() if "stimulus" in m else None,
            "restimulus": np.asarray(m.get("restimulus", None)).astype(int).ravel() if "restimulus" in m else None,
            "repetition": np.asarray(m.get("repetition", None)).astype(int).ravel() if "repetition" in m else None,
            "rerepetition": np.asarray(m.get("rerepetition", None)).astype(int).ravel() if "rerepetition" in m else None,
            "frequency": float(np.asarray(m.get("frequency", 200.0)).squeeze()),
        }
    return out

def fix_TxC(X, ref_len):
    if X is None:
        return None
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[0] != ref_len and X.shape[1] == ref_len:
        X = X.T
    return X

def feature_vector_1d(x, fs):
    x = np.asarray(x, dtype=np.float32)
    if x.size < 2:
        return np.zeros(N_FEATS_PER_CH, dtype=np.float32)

    mn = float(np.min(x))
    mx = float(np.max(x))
    mav = float(np.mean(np.abs(x)))
    rms = float(np.sqrt(np.mean(x**2)))
    var = float(np.var(x))
    logvar = float(np.log(var + 1e-12))

    dx = np.diff(x)
    aac = float(np.mean(np.abs(dx)))
    dasdv = float(np.sqrt(np.mean(dx**2)))
    wl = float(np.sum(np.abs(dx)))
    iemg = float(np.sum(np.abs(x)))

    mu = float(np.mean(x))
    afb = float(np.mean(np.abs(x - mu)))
    sd = float(np.std(x, ddof=1)) if x.size > 1 else float(np.std(x))
    ustd = sd
    zom = mu

    p = np.abs(x)
    p = p / (p.sum() + 1e-12)
    se = float(-np.sum(p * np.log(p + 1e-12)))

    R = np.correlate(x, x, mode="full")
    mid = len(R) // 2
    r0 = R[mid]
    if r0 <= 0:
        ar = np.zeros(4, dtype=np.float32)
    else:
        r = np.array([R[mid + i] for i in range(1, 5)], dtype=np.float32)
        Rm = np.zeros((4, 4), dtype=np.float32)
        for i in range(4):
            for j in range(4):
                Rm[i, j] = R[mid + abs(i - j)]
        Rm += 1e-6 * np.eye(4, dtype=np.float32)
        ar = np.linalg.solve(Rm, r).astype(np.float32)

    xc = x - mu
    m2 = float(np.mean(xc**2)) + 1e-12
    m3 = float(np.mean(xc**3))
    m4 = float(np.mean(xc**4))
    skew = float(m3 / (m2**1.5 + 1e-12))
    kurt = float(m4 / (m2**2 + 1e-12))

    med = float(np.median(x))
    q25 = float(np.percentile(x, 25))
    q75 = float(np.percentile(x, 75))
    mad = float(np.median(np.abs(x - med)))

    return np.array([
        mn, mx, mav, rms, var, logvar,
        aac, dasdv, wl, iemg,
        afb, sd, ustd, zom, se,
        ar[0], ar[1], ar[2], ar[3],
        skew, kurt, med, q25, q75, mad
    ], dtype=np.float32)

def zscore_train_only_seq(Xtr_seq, X_list):
    mu = Xtr_seq.reshape(-1, Xtr_seq.shape[-1]).mean(axis=0)
    sd = Xtr_seq.reshape(-1, Xtr_seq.shape[-1]).std(axis=0) + 1e-8

    def norm(X):
        return ((X - mu[None, None, :]) / sd[None, None, :]).astype(np.float32)

    outs = [norm(Xtr_seq)]
    for X in X_list:
        outs.append(norm(X))
    return outs, mu.astype(np.float32), sd.astype(np.float32)

def cosine_sim_matrix(S_left_axn, S_right_axm=None, eps=1e-12):
    A = np.asarray(S_left_axn, dtype=np.float64)
    B = A if S_right_axm is None else np.asarray(S_right_axm, dtype=np.float64)
    A_n = A / (np.linalg.norm(A, axis=0, keepdims=True) + eps)
    B_n = B / (np.linalg.norm(B, axis=0, keepdims=True) + eps)
    return A_n.T @ B_n

def smooth_semantics_from_joint_graph(S_joint_axn, alpha, keep_self=False, positive_only=True):
    S = np.asarray(S_joint_axn, dtype=np.float64)
    C = cosine_sim_matrix(S)

    W = C.copy()
    if positive_only:
        W = np.maximum(W, 0.0)
    if not keep_self:
        np.fill_diagonal(W, 0.0)

    row_sum = W.sum(axis=1, keepdims=True)
    Wn = np.divide(W, row_sum, out=np.zeros_like(W), where=(row_sum > 0))

    S_smooth = np.zeros_like(S)
    for j in range(S.shape[1]):
        neighbor_mix = S @ Wn[j][:, None]
        S_smooth[:, j] = (1.0 - alpha) * S[:, j] + alpha * neighbor_mix.ravel()

    return S_smooth, C, Wn

class BiGRUEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, embed_dim, num_layers=1, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, embed_dim),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        h = out[:, -1, :]
        z = self.proj(h)
        return z

class MetaTemporalESZSLModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, embed_dim, n_attrs, num_layers=1, dropout=0.0):
        super().__init__()
        self.encoder = BiGRUEncoder(input_dim, hidden_dim, embed_dim, num_layers, dropout)
        self.attr_head = nn.Linear(embed_dim, n_attrs)

    def forward(self, x):
        z = self.encoder(x)
        attr_logits = self.attr_head(z)
        return z, attr_logits

def one_hot_torch(y, n_classes, device=None, dtype=torch.float32):
    Y = torch.zeros(y.numel(), n_classes, device=device or y.device, dtype=dtype)
    Y.scatter_(1, y.view(-1, 1), 1.0)
    return Y

def eszsl_fit_torch(X_dxm, y_idx, S_axz, gamma, lam):
    d, m = X_dxm.shape
    a_, z = S_axz.shape
    assert a_ == a

    Y = one_hot_torch(y_idx, z, device=X_dxm.device, dtype=X_dxm.dtype)
    I_d = torch.eye(d, device=X_dxm.device, dtype=X_dxm.dtype)
    I_a = torch.eye(a_, device=X_dxm.device, dtype=X_dxm.dtype)

    A = X_dxm @ X_dxm.T + gamma * I_d
    B = S_axz @ S_axz.T + lam * I_a
    M = X_dxm @ Y @ S_axz.T

    Z = torch.linalg.solve(A, M)
    V = torch.linalg.solve(B.T, Z.T).T
    return V

def eszsl_scores_torch(X_dxm, V_dxa, S_axz):
    return (X_dxm.T @ V_dxa) @ S_axz

def one_hot(y, n_classes):
    Y = np.zeros((y.size, n_classes), dtype=np.float64)
    Y[np.arange(y.size), y] = 1.0
    return Y

def eszsl_fit(X_dxm, y_idx, S_axz, gamma, lam):
    d, m = X_dxm.shape
    a_, z = S_axz.shape
    if a_ != a:
        raise ValueError(f"S first dim {a_} != a {a}")

    Y = one_hot(y_idx, z)
    A = X_dxm @ X_dxm.T + gamma * np.eye(d)
    B = S_axz @ S_axz.T + lam * np.eye(a)
    M = X_dxm @ Y @ S_axz.T

    Z = np.linalg.solve(A, M)
    Vt = np.linalg.solve(B.T, Z.T)
    return Vt.T

def build_class_index(y):
    cls_to_idx = defaultdict(list)
    for i, c in enumerate(y):
        cls_to_idx[int(c)].append(i)
    return {k: np.array(v, dtype=int) for k, v in cls_to_idx.items()}

def sample_disjoint_episode(
    y_all,
    n_support_classes,
    n_query_classes,
    support_per_class,
    query_per_class,
    rng,
):
    classes = np.unique(y_all)
    if len(classes) < (n_support_classes + n_query_classes):
        raise ValueError("Not enough distinct classes for disjoint episode.")

    perm = rng.permutation(classes)
    support_classes = perm[:n_support_classes]
    query_classes = perm[n_support_classes:n_support_classes + n_query_classes]

    cls_to_idx = build_class_index(y_all)

    support_idx = []
    query_idx = []

    for c in support_classes:
        pool = cls_to_idx[int(c)]
        choose = min(len(pool), support_per_class)
        pick = rng.choice(pool, size=choose, replace=False)
        support_idx.extend(pick.tolist())

    for c in query_classes:
        pool = cls_to_idx[int(c)]
        choose = min(len(pool), query_per_class)
        pick = rng.choice(pool, size=choose, replace=False)
        query_idx.extend(pick.tolist())

    support_idx = np.array(support_idx, dtype=int)
    query_idx = np.array(query_idx, dtype=int)

    if len(support_idx) == 0 or len(query_idx) == 0:
        raise RuntimeError("Episode sampling failed.")

    return support_idx, query_idx, np.array(support_classes, dtype=int), np.array(query_classes, dtype=int)

def encode_sequences(model, X_seq, batch_size=256, l2_normalize=True):
    ds = torch.tensor(X_seq, dtype=torch.float32)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval()

    outs = []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(DEVICE)
            z, _ = model(xb)
            outs.append(z.cpu().numpy())

    Z = np.vstack(outs).astype(np.float32)

    if l2_normalize:
        norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        Z = Z / norms

    return Z
