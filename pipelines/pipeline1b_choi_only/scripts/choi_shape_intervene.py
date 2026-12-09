"""
Can thiệp lên ĐẦU VÀO của mạng Choi (không train lại): sửa riêng một đặc trưng hình dạng trong một pha, GIỮ NGUYÊN mức
trung bình của pha, rồi cho chính model đã chấm trẻ đó (outputs/choi_explain/models/<job>.pt) chấm lại. Nếu xác suất ADHD
đổi theo đúng chiều mà phân tích tương quan (scripts/choi_shape_explain.py) dự đoán, và đổi NGƯỢC lại khi sửa theo chiều
ngược, thì đặc trưng đó là thứ mạng thực sự phản ứng — bằng chứng nhân quả về HÀNH VI CỦA MẠNG (không phải về sinh lý).

  rise   ± dốc tuyến tính trung bình 0 trong pha (từ −a tới +a): đổi độ dốc / mức thay đổi so với đầu pha, giữ mức trung bình
  wiggle + : cộng sóng sin 2 Hz biên độ a (trung bình 0 trên số chu kỳ nguyên); − : thu phần dư quanh đường xu hướng còn 50 %
  level  (đối chứng dương ở probe) ± a cho cả pha

a = 0,5 (đơn vị z của trial). Mẫu NaN giữ NaN. Mỗi trẻ chấm bằng model của job mà trẻ nằm ngoài tập train (seed 40, v6).

    ../paper_reimpl/.venv_dl/bin/python scripts/choi_shape_intervene.py   # -> outputs/choi_explain_v6/shape/intervene.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import pupil_explain as PE  # noqa: E402
from core.pupil_seq import ProposedNet  # noqa: E402

PHASES = {p: (a * 100, b * 100) for p, a, b in PE.PHASES}
TESTS = [("encoding", "wiggle", +1), ("distractor", "rise", +1), ("wait", "rise", +1), ("probe", "wiggle", -1),
         ("feedback", "rise", +1), ("probe", "level", -1)]     # (pha, đặc trưng, chiều dự đoán từ tương quan)
AMP = 0.5
WIGGLE_SCALE = False      # --scale: wiggle ± = phóng phần dư quanh xu hướng ×1,5 / ×0,5 (không thêm sóng nhân tạo)
OUT = Path("outputs/choi_explain_v6/shape")


def perturb(X: np.ndarray, phase: str, feat: str, sign: int) -> np.ndarray:
    a, b = PHASES[phase]
    X = X.copy()
    seg = X[:, a:b]
    n = b - a
    t = np.arange(n) / 1000.0
    if feat == "rise":
        seg += sign * AMP * np.linspace(-1, 1, n, dtype=np.float32)
    elif feat == "level":
        seg += sign * AMP
    elif feat == "wiggle" and WIGGLE_SCALE:
        for i in range(len(seg)):
            ok = np.isfinite(seg[i])
            if ok.sum() < 10:
                continue
            k, c = np.polyfit(t[ok], seg[i, ok], 1)
            trend = k * t + c
            seg[i, ok] = trend[ok] + (1.5 if sign > 0 else 0.5) * (seg[i, ok] - trend[ok])
    elif feat == "wiggle" and sign > 0:
        cyc = int(np.floor(n / 500)) or 1                         # số chu kỳ 2 Hz nguyên trong pha
        seg += (AMP * np.sin(2 * np.pi * cyc * np.arange(n) / n)).astype(np.float32)
    elif feat == "wiggle":
        for i in range(len(seg)):
            ok = np.isfinite(seg[i])
            if ok.sum() < 10:
                continue
            k, c = np.polyfit(t[ok], seg[i, ok], 1)
            trend = k * t + c
            seg[i, ok] = trend[ok] + 0.5 * (seg[i, ok] - trend[ok])
    X[:, a:b] = seg                                              # NaN + số = NaN: mẫu thiếu vẫn thiếu
    return X


def main() -> None:
    global AMP, WIGGLE_SCALE
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", type=float, default=0.5)
    ap.add_argument("--scale", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    AMP, WIGGLE_SCALE = args.amp, args.scale
    dev = torch.device("cpu")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    T = np.load("data/processed/choi_trials.npz")
    X = T["X"]
    groups = pd.read_csv("data/processed/choi_trials_meta.csv").groupby("subject").group.first()
    rows = []
    for f in sorted(Path("outputs/choi_explain_v6/phi").glob("*.npz")):
        z = np.load(f)
        model = ProposedNet(PE.CHUNK, rec_out="seq", t=80).to(dev)
        model.load_state_dict(torch.load(f"outputs/choi_explain/models/{f.stem}.pt", map_location=dev))
        model.eval()
        r, subj = z["row"], z["subject"]
        x0 = X[r]
        p0, _ = PE._proba(model, x0, dev)
        for phase, feat, pred in TESTS:
            for sg in (+1, -1):
                p1, _ = PE._proba(model, perturb(x0, phase, feat, sg), dev)
                d = pd.DataFrame({"subject": subj, "delta": p1 - p0})
                for s, g in d.groupby("subject"):
                    rows.append({"job": f.stem, "subject": int(s), "group": groups[s], "phase": phase, "feature": feat,
                                 "predicted": pred, "dir": sg, "delta": float(g.delta.mean())})
        print(f"{f.stem}: {len(np.unique(subj))} trẻ xong", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"intervene_per_child{args.tag}.csv", index=False)

    rng = np.random.default_rng(0)
    L = [f"# Can thiệp lên đầu vào mạng Choi (giữ mức trung bình pha, a = {AMP} z"
         + (", wiggle = phần dư ×1,5 / ×0,5)" if WIGGLE_SCALE else ")"), "",
         "Δ = xác suất ADHD sau sửa − trước sửa, trung bình theo trial rồi theo trẻ (50 trẻ, model ngoài fold seed 40). "
         "'+' = tăng đặc trưng, '−' = giảm. Chiều dự đoán lấy từ phân tích tương quan (choi_shape_explain.py).", "",
         "| pha · đặc trưng | chiều dự đoán | Δ(+) | Δ(−) | Δ(+) − Δ(−) [CI 95 % bootstrap trẻ] | trẻ đúng chiều |",
         "|---|---|---|---|---|---|"]
    for (phase, feat), g in df.groupby(["phase", "feature"], sort=False):
        w = g.pivot_table(index="subject", columns="dir", values="delta")
        raw = w[1] - w[-1]
        diff = raw * g.predicted.iloc[0]                          # > 0 = đúng chiều dự đoán
        bs = [raw.sample(len(raw), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(2000)]
        L.append(f"| {phase} · {feat} | {'+' if g.predicted.iloc[0] > 0 else '−'} | {w[1].mean():+.3f} | {w[-1].mean():+.3f} | "
                 f"{raw.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] | {(diff > 0).mean():.0%} |")
    L += ["", "'trẻ đúng chiều' = tỉ lệ trẻ mà hiệu Δ(+) − Δ(−) cùng dấu với chiều dự đoán.", ""]
    (OUT / f"intervene{args.tag}.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
