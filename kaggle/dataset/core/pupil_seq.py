"""
Kênh đồng tử dạng chuỗi theo Choi, Jang & Kim (2023), Int J Artif Intell Tools 32(6):2350020.

Chép từ paper_reimpl/05_choi_2023 (models.py, train.py, data.py), cấu hình v2 đã tái hiện sát bài
(AUC 0,853 vs 0,863 khi chia theo trial): imputation hai chiều kiểu BRITS → [BiLSTM 2 lớp trả cả chuỗi
∥ conv đa kích thước] → FC. Dữ liệu: cột 1 của Task_epocs.Pupil (epoch 8000 mẫu, z-score theo trial,
NaN = mất mẫu), bỏ trial thiếu > 50 %.

Dùng trong MAS-ADHD: huấn luyện trên trial của trẻ thuộc fold train, điểm của một trẻ = trung bình
xác suất ADHD qua các trial của trẻ đó.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_MISSING = 0.5
IMP_WEIGHT = 1 / 80   # Γ_imputation chia cho độ dài chuỗi T = 8000 / 100 (như code BRITS)


def build_trials(reader, include_on_med: bool = False):
    """(X (N, 8000) float32 có NaN, y, subject, group) từ Task_epocs.Pupil, bỏ trial thiếu > 50 %."""
    f, root = reader.f, reader.f["Pupil_data"]
    X, y, subj, grp = [], [], [], []
    for i in range(root["Subject"].shape[0]):
        group = "".join(chr(c) for c in f[root["Group"][i, 0]][()].flat)
        if group == "on-ADHD" and not include_on_med:
            continue
        sid = int(np.asarray(f[root["Subject"][i, 0]][()]).ravel()[0])
        pupil = np.asarray(reader.decode(f[root["Task_epocs"][i, 0]][()])["Pupil"])[:, 0, :]
        ep = pupil[: pupil.shape[0] // 2]
        keep = np.isnan(ep).mean(1) <= MAX_MISSING
        X.append(ep[keep].astype(np.float32))
        n = int(keep.sum())
        y += [int(group != "Ctrl")] * n
        subj += [sid] * n
        grp += [group] * n
    return np.concatenate(X), np.array(y), np.array(subj), np.array(grp)


def chunked(X: np.ndarray, chunk: int, device) -> dict:
    """(N, 8000) có NaN → x, m, delta xuôi/ngược dạng (N, T, D), T = 8000/chunk, D = chunk."""
    N, L = X.shape
    T = L // chunk
    x = torch.tensor(X[:, : T * chunk].reshape(N, T, chunk), device=device)
    m = (~torch.isnan(x)).float()
    x = torch.nan_to_num(x, 0.0)
    return {"x": x, "m": m, "df": _delta(m), "db": _delta(m.flip(1)).flip(1)}


def _delta(m: torch.Tensor) -> torch.Tensor:
    """δ_1 = 0; δ_t = 1 nếu m_{t-1} = 1, ngược lại 1 + δ_{t-1} (mỗi bước = 1 đơn vị)."""
    d = torch.zeros_like(m)
    for t in range(1, m.shape[1]):
        d[:, t] = 1 + (1 - m[:, t - 1]) * d[:, t - 1]
    return d


H = 50   # "number of hidden states to 50 for each direction" (4.1)


# ======================================================================= mô hình đề xuất

class BiImpute(nn.Module):
    """Phần imputation, Eq. (2)–(7), ô LSTM (4.1), hai chiều với tham số riêng.

    Mỗi chiều: x̂_t = W_x h_{t-1} + b_x;  x^c_t = m ⊙ x + (1 − m) ⊙ x̂;
    γ_t = exp(−max(0, W_γ δ_t + b_γ));  h_t = LSTM([x^c_t ; m_t], h_{t-1} ⊙ γ_t);
    Γ_t = MAE(x_t, x̂_t) trên mốc quan sát được.  H_imputation = H ∥ H′; ảnh điền = trung bình
    hai chiều; Γ = Σ_t Γ_t + Σ_t Γ′_t.

    Hai chiều độc lập nên chạy chung một vòng lặp: tham số xếp thành trục 0 kích thước 2 và nhân
    bằng bmm (chiều ngược nhận chuỗi đã lật). Ô LSTM viết tay, tương đương nn.LSTMCell.
    """

    def __init__(self, d: int, h: int = H):
        super().__init__()
        self.d, self.h = d, h
        u = lambda *s, fan: nn.Parameter(torch.empty(*s).uniform_(-fan ** -0.5, fan ** -0.5))
        self.w_reg, self.b_reg = u(2, h, d, fan=h), u(2, 1, d, fan=h)
        self.w_dec, self.b_dec = u(2, d, h, fan=d), u(2, 1, h, fan=d)
        self.w_x = u(2, d, 4 * h, fan=h)       # phần x^c của W_ih
        self.w_m = u(2, d, 4 * h, fan=h)       # phần m của W_ih
        self.w_hh = u(2, h, 4 * h, fan=h)
        self.b = u(2, 1, 4 * h, fan=h)

    def forward(self, x, m, df, db):
        B, T, D = x.shape
        X = torch.stack([x, x.flip(1)])                          # (2, B, T, D)
        M = torch.stack([m, m.flip(1)])
        Dl = torch.stack([df, db.flip(1)])
        gam = torch.exp(-F.relu(torch.einsum("zbtd,zdh->zbth", Dl, self.w_dec) + self.b_dec.unsqueeze(1)))
        pre = torch.einsum("zbtd,zdg->zbtg", M, self.w_m) + self.b.unsqueeze(1)   # phần m + bias
        w_cat = torch.cat([self.w_x, self.w_hh], 1)              # (2, D+H, 4H)
        h = x.new_zeros(2, B, self.h)
        c = x.new_zeros(2, B, self.h)
        hs, xhs = [], []
        for t in range(T):
            xhat = torch.baddbmm(self.b_reg, h, self.w_reg)
            xc = torch.lerp(xhat, X[:, :, t], M[:, :, t])        # m·x + (1−m)·x̂
            g = torch.baddbmm(pre[:, :, t], torch.cat([xc, h * gam[:, :, t]], 2), w_cat)
            i, f, gg, o = g.chunk(4, 2)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
            h = torch.sigmoid(o) * torch.tanh(c)
            hs.append(h)
            xhs.append(xhat)
        Hs = torch.stack(hs, 2)                                  # (2, B, T, H)
        Xh = torch.stack(xhs, 2)
        Xc = torch.lerp(Xh, X, M)
        loss = ((Xh - X).abs() * M).sum((1, 3)) / (M.sum((1, 3)) + 1e-5)   # (2, T): Γ_t mỗi chiều
        return (torch.cat([Hs[0], Hs[1].flip(1)], 2), (Xc[0] + Xc[1].flip(1)) / 2, loss.sum())


class ConvBlock(nn.Module):
    """Bộ lọc (n × k), k ∈ {3,5,7,9,11}, 8 kênh mỗi cỡ → BN → ReLU → global max-pool (40 kênh)."""

    def __init__(self, n: int, ks=(3, 5, 7, 9, 11), ch: int = 8):
        super().__init__()
        self.convs = nn.ModuleList(nn.Sequential(nn.Conv1d(n, ch, k), nn.BatchNorm1d(ch), nn.ReLU())
                                   for k in ks)
        self.out_dim = ch * len(ks)

    def forward(self, h):                 # h: (B, T, n)
        h = h.transpose(1, 2)
        return torch.cat([c(h).amax(-1) for c in self.convs], 1)


class ProposedNet(nn.Module):
    """Imputation hai chiều → [khối recurrent (2 lớp BiLSTM) ∥ khối conv] → FC → softmax.
    Loss = Γ_imputation + CE (Eq. 8). `blocks` dùng cho ablation (Table 6)."""

    def __init__(self, d: int, blocks=("rec", "conv"), rec_out: str = "last", t: int = 0):
        """rec_out: "last" = trạng thái cuối lớp trên (kiểu LSTM-FCN); "seq" = cả chuỗi H_out
        (T × 2H) trải phẳng rồi nối với C — đọc theo câu chữ 3.2.2 ("the block yielded the sequence
        H_out … H_out and C were concatenated")."""
        super().__init__()
        self.rec_out = rec_out
        self.imp = BiImpute(d)
        self.rec = nn.LSTM(2 * H, H, num_layers=2, batch_first=True, bidirectional=True) \
            if "rec" in blocks else None
        self.conv = ConvBlock(2 * H) if "conv" in blocks else None
        rec_dim = 2 * H * (t if rec_out == "seq" else 1)
        dim = (rec_dim if self.rec is not None else 0) + (self.conv.out_dim if self.conv is not None else 0)
        self.fc = nn.Linear(dim, 2)

    def forward(self, x, m, df, db):
        hi, ximp, limp = self.imp(x, m, df, db)
        parts = []
        if self.rec is not None:
            seq, (hn, _) = self.rec(hi)
            if self.rec_out == "seq":
                parts.append(seq.flatten(1))
            else:
                parts.append(torch.cat([hn[-2], hn[-1]], 1))     # trạng thái cuối, lớp trên, 2 chiều
        if self.conv is not None:
            parts.append(self.conv(hi))
        return self.fc(torch.cat(parts, 1)), ximp, limp
