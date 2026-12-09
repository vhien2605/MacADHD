"""
Tổ hợp kênh có / không có mạng chuỗi Choi, ở TẦNG LUẬT của Board (không SHAP, không LLM) — cùng fold với
scripts/evaluate_system.py: StratifiedGroupKFold(5) theo Subject, fold nội bộ StratifiedKFold(5, seed 0).

Mỗi kênh: điểm trẻ test -> phân vị trong điểm OUT-OF-FOLD nội bộ của tập train (FittedAgent.percentile);
gộp = trung bình phân vị các kênh (sum rule); ngưỡng Youden trên điểm gộp của tập train (như
train_fold_threshold). Điểm Choi tra từ outputs/choi_jobs (scripts/choi_jobs.py) theo đúng tập train.

Kênh: P = Pupillometry RF · C = Choi · PC = trung bình RF và Choi (Pupillometry agent hiện tại)
      G = Oculomotor (Lévy + LR + tuổi) · B = Behavioral (top-10)

    .venv/bin/python scripts/exp_pupil_choi_fusion.py --seeds 40-44
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

os.environ.setdefault("MASADHD_PUPIL_SEQ", "outputs/choi_jobs")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import feature_columns, make_model, seq_scores   # noqa: E402

OUT = Path("outputs/exp_pupil_choi_sys")
COMBOS = {"P+G+B (hiện tại)": ["P", "G", "B"], "P+G": ["P", "G"], "PC+G": ["PC", "G"],
          "PC+G+B": ["PC", "G", "B"], "C+G+B": ["C", "G", "B"], "P+C+G+B": ["P", "C", "G", "B"]}
AGENT = {"P": "Pupillometry", "G": "Oculomotor", "B": "Behavioral"}


def channel_scores(df_tr, y_tr, df_te, inner):
    """{kênh: (điểm train in-sample, điểm test, điểm OOF nội bộ làm tham chiếu)} — như fit_agent/run_specialist."""
    sub_tr = df_tr.subject.to_numpy()
    out = {}
    for ch, agent in AGENT.items():
        cols = feature_columns(df_tr, agent)
        Xtr, Xte = df_tr[cols].to_numpy(float), df_te[cols].to_numpy(float)
        oof = np.zeros(len(Xtr))
        for t in inner:
            h = np.setdiff1d(np.arange(len(Xtr)), t)
            oof[h] = make_model(agent).fit(Xtr[t], y_tr[t]).predict_proba(Xtr[h])[:, 1]
        m = make_model(agent).fit(Xtr, y_tr)
        out[ch] = (m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1], oof)
    full = seq_scores(sub_tr)
    oof = np.zeros(len(sub_tr))
    for t in inner:
        h = np.setdiff1d(np.arange(len(sub_tr)), t)
        oof[h] = seq_scores(sub_tr[t]).loc[sub_tr[h]].to_numpy()
    out["C"] = (full.loc[sub_tr].to_numpy(), full.loc[df_te.subject].to_numpy(), oof)
    out["PC"] = tuple((a + b) / 2 for a, b in zip(out["P"], out["C"]))
    return out


def pct(ref, v):
    ref = np.sort(ref)
    return np.searchsorted(ref, v, side="right") / ref.size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    ap.add_argument("--seeds", default="40-44")
    args = ap.parse_args()
    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y, groups = df.label.astype(int).to_numpy(), df.subject.to_numpy()

    rows = []
    a, b = (int(v) for v in args.seeds.split("-"))
    for seed in range(a, b + 1):
        risk = {k: np.zeros(len(y)) for k in COMBOS}
        label = {k: np.zeros(len(y), int) for k in COMBOS}
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for tr, te in cv.split(df.index.to_numpy(), y, groups):
            df_tr, y_tr = df.iloc[tr], y[tr]
            inner = [t for t, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
            S = channel_scores(df_tr, y_tr, df.iloc[te], inner)
            for k, chs in COMBOS.items():
                f_tr = np.mean([pct(S[c][2], S[c][0]) for c in chs], axis=0)
                f_te = np.mean([pct(S[c][2], S[c][1]) for c in chs], axis=0)
                fpr, tpr, thr = roc_curve(y_tr, f_tr)
                risk[k][te] = f_te
                label[k][te] = (f_te >= thr[int(np.argmax(tpr - fpr))]).astype(int)
        for k in COMBOS:
            rows.append({"seed": seed, "combo": k, "acc": accuracy_score(y, label[k]), "f1": f1_score(y, label[k]),
                         "auc": roc_auc_score(y, risk[k])})
        print(f"seed {seed} xong", flush=True)

    r = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / f"fusion_{a}_{b}.csv", index=False)
    base = r[r.combo == "P+G+B (hiện tại)"].set_index("seed")
    L = [f"seed {a}–{b}, tầng luật, cùng fold evaluate_system", "",
         "| Tổ hợp | Accuracy | F1 | AUC | ΔAcc | ΔAUC | thắng AUC | p AUC |", "|---|---|---|---|---|---|---|---|"]
    for k, g in r.groupby("combo", sort=False):
        g = g.set_index("seed")
        d = g.auc - base.auc
        p = wilcoxon(d).pvalue if (d != 0).any() and len(d) >= 5 else float("nan")
        L.append(f"| {k} | {g.acc.mean():.3f} ± {g.acc.std():.3f} | {g.f1.mean():.3f} | {g.auc.mean():.3f} ± "
                 f"{g.auc.std():.3f} | {(g.acc - base.acc).mean():+.3f} | {d.mean():+.3f} | {(d > 0).sum()}/{len(d)} | {p:.4f} |")
    (OUT / f"fusion_{a}_{b}.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
