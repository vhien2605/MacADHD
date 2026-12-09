"""
Câu hỏi 2 của slide 11 trên TOÀN BỘ ca của một lượt: agent suy luận nguy cơ có đúng chiều so với tự
xem dữ liệu thật không?

Với mỗi claim của Board (báo cáo cuối) nêu tên một đặc trưng:
  agent suy ra   nguy cơ ↑ / ↓  theo MỆNH ĐỀ (không nói rõ thì theo mục: converging = cùng chiều kết
                 luận cuối, conflicting = ngược chiều) — agents/reasoning.py, dùng chung với luật Critic
  dữ liệu        trẻ lệch cao / thấp so với Ctrl fold train  ×  ở fold train ADHD thường cao / thấp hơn
                 Ctrl (AUC) -> nguy cơ ↑ / ↓ ; |AUC − 0,5| < 0,1 hoặc |z| < 0,5 = "không đủ kết luận"
  RF             dấu SHAP của đặc trưng đó cho trẻ này (fit lại đúng RF của fold)
Mọi thứ tính trên fold train của CHÍNH lượt chạy, không dùng trẻ đang xét — đo giống hệt nhau cho lượt
cũ và lượt có nhãn chiều ADHD, nên so trước / sau được.

    .venv/bin/python scripts/exp_reasoning_direction.py --tags nemotron nemotron_adhddir
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.specialist import AGENTS, _shap_contributions, fit_agent, z_of      # noqa: E402
from scripts._bench import load_features                                        # noqa: E402
from agents.reasoning import clause_of, risk_dir                                 # noqa: E402
from scripts.viz_agent_vs_data import audit_case, feature_stats                  # noqa: E402

ROOT = Path("outputs/exp_mas_trace_macdys")
WEAK_AUC, WEAK_Z = 0.1, 0.5


def fold_views(df, y, g, seed, holdout=None):
    """Mỗi bucket: Ctrl fold train, AUC ADHD vs Ctrl fold train, và RF đã fit (để lấy SHAP từng trẻ).
    `holdout` = tỉ lệ test của lượt holdout: khi đó chỉ có 1 lần chia (bucket 1) và PHẢI dùng đúng tập train holdout
    mà Board đã thấy — bản trước luôn dùng fold CV, nên số holdout lấy chiều ADHD từ sai tập train (có cả trẻ test)."""
    out = {}
    if holdout:
        from scripts.exp_mas_trace import holdout_split
        splits = [holdout_split(len(df), y, holdout, seed)]
    else:
        splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df.index.to_numpy(), y, g)
    for k, (tr, te) in enumerate(splits, start=1):
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        auc = {}
        for c in df.columns:
            if c.startswith(("pupil_", "gaze_", "behav_")):
                s = df_tr[[c, "label"]].dropna()
                if s.label.nunique() == 2 and s[c].nunique() > 1:
                    auc[c] = float(roc_auc_score(s.label, s[c]))
        out[k] = {"ctrl": df_tr[df_tr.group == "Ctrl"], "auc": auc,
                  "agents": {n: fit_agent(df_tr, y_tr, n, inner) for n in AGENTS}}
    return out


def shap_of(view, row):
    sh = {}
    for a in view["agents"].values():
        v = _shap_contributions(a.model, row[a.columns].to_numpy(float).reshape(1, -1))[0]
        sh.update(dict(zip(a.columns, map(float, v))))
    return sh


def score_tag(tag, df, y, g, stats, which="board_final", holdout=None):
    cases = json.loads((ROOT / tag / "cases.json").read_text()).values()
    if holdout is None and (ROOT / tag / "summary.json").exists():
        holdout = json.loads((ROOT / tag / "summary.json").read_text()).get("holdout")
    seeds = {c["seed"] for c in cases}
    views = {s: fold_views(df, y, g, s, holdout) for s in seeds}
    rows = []
    for c in cases:
        sid = int(c["subject_id"])
        row = df[df.subject == sid].iloc[0]
        view = views[c["seed"]][c["bucket"]]
        sh = shap_of(view, row)
        final = c[which]["final_risk_level"]
        seen = set()
        for cl in audit_case(c, stats, row, which):
            f = cl["feature"]
            # KHÔNG bỏ claim "meta" (nhắc SHAP / stability): audit câu 1 loại chúng vì không nói về dữ liệu,
            # nhưng chúng vẫn khẳng định chiều nguy cơ — đúng thứ câu 2 cần đo
            if f not in view["auc"] or (f, cl["part"]) in seen:
                continue
            seen.add((f, cl["part"]))
            a_dir = risk_dir(cl["part"], clause_of(cl["text"], f), final)
            if a_dir is None:
                continue
            z = z_of(float(row[f]), view["ctrl"][f].dropna().to_numpy())
            auc = view["auc"][f]
            weak = abs(auc - 0.5) < WEAK_AUC or not np.isfinite(z) or abs(z) < WEAK_Z
            d_dir = (1 if z > 0 else -1) * (1 if auc > 0.5 else -1)
            rows.append({"tag": tag, "subject": sid, "label": int(c["label"]), "final": final,
                         "part": cl["part"], "feature": f, "agent_dir": a_dir, "z": z, "auc": auc,
                         "data_dir": d_dir, "weak": weak, "shap": sh.get(f, np.nan),
                         "verdict": "weak" if weak else ("match" if a_dir == d_dir else "mismatch")})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["nemotron"])
    ap.add_argument("--out", default=str(ROOT / "reasoning_direction.csv"))
    ap.add_argument("--which", default="board_final", choices=["board_final", "board_draft"],
                    help="báo cáo cuối (sau Critic) hay bản nháp (trước Critic)")
    args = ap.parse_args()
    df, y, g = load_features()
    stats = feature_stats(pd.read_csv("data/processed/features.csv").query("label == label"))
    all_rows, summ = [], {}
    for tag in args.tags:
        d = score_tag(tag, df, y, g, stats, args.which)
        all_rows.append(d)
        s = json.loads((ROOT / tag / "summary.json").read_text())
        n = len(d)
        vc = d.verdict.value_counts()
        m, mm, w = int(vc.get("match", 0)), int(vc.get("mismatch", 0)), int(vc.get("weak", 0))
        shap_ok = d[~d.shap.isna() & (d.shap != 0)]
        summ[tag] = {
            "accuracy": s["accuracy"], "accuracy_draft": s["accuracy_draft"], "accuracy_rule": s["accuracy_rule"],
            "claims": n, "match": m, "mismatch": mm, "weak": w,
            "match_rate_all": m / n if n else float("nan"),
            "match_rate_decidable": m / (m + mm) if m + mm else float("nan"),
            "agree_shap": float((np.sign(shap_ok.shap) == shap_ok.agent_dir).mean()),
            "cases_with_mismatch": int(d[d.verdict == "mismatch"].subject.nunique()),
            "revise": s.get("verdict_revise"), "critic_changed_label": s.get("critic_changed_label"),
        }
        print(f"{tag:22s} acc={s['accuracy']:.3f} (nháp {s['accuracy_draft']:.3f}, luật {s['accuracy_rule']:.3f}) | "
              f"claim={n} khớp={m} ngược={mm} yếu={w} | khớp/tất cả={summ[tag]['match_rate_all']:.3f} "
              f"khớp/(khớp+ngược)={summ[tag]['match_rate_decidable']:.3f} | cùng dấu SHAP={summ[tag]['agree_shap']:.3f} "
              f"| ca có claim ngược={summ[tag]['cases_with_mismatch']}")
    pd.concat(all_rows).to_csv(args.out, index=False)
    Path(args.out).with_suffix(".json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    print("ghi:", args.out)


if __name__ == "__main__":
    main()
