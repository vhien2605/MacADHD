"""
Giải thích điểm của mạng chuỗi Choi (core/pupil_seq.ProposedNet) theo PHA của trial: Shapley chính xác trên 6 nhóm
bước thời gian (2^6 = 64 tổ hợp / trial). Đại lượng giải thích là XÁC SUẤT ADHD — điểm Choi của một trẻ là trung bình
xác suất qua các trial, nên trung bình Shapley của các trial cộng đúng lên điểm của trẻ:

    F(trẻ) = mean_t f(baseline_t) + Σ_k Φ_k,   Φ_k = mean_t φ_{t,k}

"Thay" một pha = đưa pha đó về mốc so sánh. Ba mốc trả lời ba câu hỏi khác nhau, không trộn:
  mask         pha thành dữ liệu thiếu (mạng có khối điền khuyết BRITS, đã quen chỗ trống): pha này chứa bao nhiêu
               thông tin RIÊNG mà mạng dùng (mạng tự điền từ hai pha kề)
  ctrl_mean    pha thành đường trung bình (đã z-score) của trẻ Ctrl trong tập train, cùng tải. KHÔNG DÙNG làm mốc
               chính: đường trung bình trơn hơn mọi trial thật, mạng chấm nó 0,07 (trial Ctrl thật 0,33, trẻ Ctrl
               0,46) nên đóng góp encoding bị thổi phồng ở mọi trẻ (outputs/choi_explain/eval_v5.md)
  ctrl_trials  MỐC CHÍNH: K trial Ctrl THẬT cùng tải, trung bình Shapley qua K mốc (Shapley tuyến tính
               theo hàm giá trị nên đây là Shapley của kỳ vọng qua mốc) — bớt phụ thuộc vào một đường trung bình

Lưu ý: đầu vào đã z-score theo trial (sẵn trong dataset). Ghép đoạn của trial khác vào làm chuỗi lai lệch khỏi
mean 0 / sd 1 — ctrl_mean / ctrl_trials chịu rủi ro "ngoài phân phối" này, mask thì không; vì vậy so ba mốc.

Ranh giới pha theo lưới 100 ms của mạng (CHUNK = 100 mẫu = 1 bước), mốc đo trên Events (scripts/choi_trial_meta.py):
mảng chấm 0/1300/2600 ms, distractor 3900, probe 4950 (bước 49 gồm 4900–5000), feedback ≈ 6480.
"""

from __future__ import annotations

from itertools import product
from math import factorial

import numpy as np
import torch

from core.pupil_seq import chunked

CHUNK = 100
# (tên, bước đầu, bước cuối + 1) trên lưới 80 bước × 100 ms
PHASES = [("encoding", 0, 33), ("delay", 33, 39), ("distractor", 39, 44), ("wait", 44, 49),
          ("probe", 49, 65), ("feedback", 65, 80)]
N = len(PHASES)
COALITIONS = np.array(list(product([0, 1], repeat=N)), dtype=bool)        # (64, 6): 1 = giữ pha của trẻ


def _shapley_weights() -> np.ndarray:
    """W (64, 6): φ = V @ W với V (·, 64) là giá trị mọi tổ hợp."""
    W = np.zeros((len(COALITIONS), N))
    idx = {tuple(c): j for j, c in enumerate(COALITIONS)}
    for i in range(N):
        for c in COALITIONS:
            if c[i]:
                continue
            s = int(c.sum())
            w = factorial(s) * factorial(N - s - 1) / factorial(N)
            with_i = c.copy()
            with_i[i] = True
            W[idx[tuple(with_i)], i] += w
            W[idx[tuple(c)], i] -= w
    return W


W_SHAPLEY = _shapley_weights()


def step_mask(keep: np.ndarray) -> np.ndarray:
    """keep (6,) bool -> (8000,) bool: mẫu nào giữ của trẻ."""
    m = np.zeros(80 * CHUNK, dtype=bool)
    for k, (_, a, b) in zip(keep, PHASES):
        if k:
            m[a * CHUNK:b * CHUNK] = True
    return m


@torch.no_grad()
def _proba(model, X: np.ndarray, device, bs: int = 512):
    out_p, out_l = [], []
    for i in range(0, len(X), bs):
        d = chunked(X[i:i + bs], CHUNK, device)
        logits, _, _ = model(d["x"], d["m"], d["df"], d["db"])
        out_p.append(torch.softmax(logits, 1)[:, 1].cpu())
        out_l.append((logits[:, 1] - logits[:, 0]).cpu())
    return torch.cat(out_p).numpy(), torch.cat(out_l).numpy()


def coalition_values(model, X: np.ndarray, B: np.ndarray, device, bs: int = 512):
    """X (n, 8000) trial của trẻ, B (n, 8000) mốc so sánh (NaN = che). Trả về (p, logit) dạng (n, 64)."""
    n = len(X)
    inputs = np.empty((len(COALITIONS) * n, X.shape[1]), dtype=np.float32)
    for j, c in enumerate(COALITIONS):
        m = step_mask(c)
        inputs[j * n:(j + 1) * n] = np.where(m, X, B)
    p, lg = _proba(model, inputs, device, bs)
    return p.reshape(len(COALITIONS), n).T, lg.reshape(len(COALITIONS), n).T


def phase_shapley(model, X: np.ndarray, baselines: list[np.ndarray], device, bs: int = 512) -> dict:
    """Shapley theo pha, trung bình qua các mốc trong `baselines` (mỗi phần tử (n, 8000)).

    Trả về theo TRIAL: phi (n, 6), phi_logit (n, 6), full (n,) = f(x), base (n,) = trung bình f(mốc).
    """
    acc = {"phi": 0.0, "phi_logit": 0.0, "base": 0.0}
    full = None
    for B in baselines:
        V, L = coalition_values(model, X, B, device, bs)
        acc["phi"] = acc["phi"] + V @ W_SHAPLEY
        acc["phi_logit"] = acc["phi_logit"] + L @ W_SHAPLEY
        acc["base"] = acc["base"] + V[:, 0]
        full = V[:, -1]
    k = len(baselines)
    return {"phi": acc["phi"] / k, "phi_logit": acc["phi_logit"] / k, "base": acc["base"] / k, "full": full}


def single_phase_effect(model, X: np.ndarray, B: np.ndarray, device, bs: int = 512) -> np.ndarray:
    """Δ_k = f(x) − f(x với RIÊNG pha k đưa về mốc) — dùng cho deletion test. (n, 6)."""
    full, _ = _proba(model, X, device, bs)
    out = np.empty((len(X), N))
    for k in range(N):
        keep = np.ones(N, dtype=bool)
        keep[k] = False
        p, _ = _proba(model, np.where(step_mask(keep), X, B).astype(np.float32), device, bs)
        out[:, k] = full - p
    return out


def ctrl_mean_baseline(X_ctrl: np.ndarray, load_ctrl: np.ndarray, load: np.ndarray) -> np.ndarray:
    """Đường trung bình (theo mẫu, bỏ NaN) của trial Ctrl cùng tải, cho từng trial cần giải thích."""
    tmpl = {l: np.nanmean(X_ctrl[load_ctrl == l], axis=0) for l in np.unique(load_ctrl)}
    return np.stack([tmpl[l] for l in load]).astype(np.float32)


def ctrl_trial_baselines(X_ctrl: np.ndarray, load_ctrl: np.ndarray, load: np.ndarray, k: int,
                         rng: np.random.Generator) -> list[np.ndarray]:
    """K mốc: mốc j của trial i = một trial Ctrl THẬT cùng tải, rút ngẫu nhiên."""
    pools = {l: np.flatnonzero(load_ctrl == l) for l in np.unique(load_ctrl)}
    return [np.stack([X_ctrl[rng.choice(pools[l])] for l in load]).astype(np.float32) for _ in range(k)]
