"""
Đủ các đầu vào THẬT của cả 3 Specialist cho từng trẻ của một trace + đóng góp SHAP của chính mô hình đã chấm trẻ đó
(fit lại trên fold train, giống hệt Specialist) — để bản đọc cho bác sĩ (agents/clinical_view.py) không thiếu đầu vào nào.
Gói bằng chứng của báo cáo chỉ giữ các mục lệch rõ / được Specialist đưa lên, nên nhiều đầu vào không có mặt.

  Oculomotor   5 số mũ Lévy (đã hiệu chỉnh tuổi), LR
  Behavioral   10 đặc trưng ANOVA chọn trong fold train, RF — chỉ liệt kê 10 cột đã chọn
  Pupillometry RF trên mọi đặc trưng đồng tử (SHAP) + mạng Choi: đủ 6 pha (Shapley, chiều so với trẻ Ctrl chưa thấy,
               như agents/specialist.seq_phase_findings nhưng không cắt ở 2 pha / 20 %)

Kiểm chéo: điểm tính lại phải khớp trace (Gaze, Behavioral: risk_score; Pupil: feature_model_score) sai lệch ≤ 1e-3.

    .venv/bin/python scripts/model_inputs.py --tag nemotron35_choi_shape   # -> <trace>/model_inputs.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agents.specialist import (SEQ_PHASES, _seq_explain_table, _shap_contributions, ctrl_rank,  # noqa: E402
                               feature_columns, fit_agent, z_of)
from scripts._bench import load_features  # noqa: E402

ROOT = Path(os.environ.get("MASADHD_TRACE_ROOT", "outputs/exp_mas_trace"))
AGENTS = ("Pupillometry", "Oculomotor", "Behavioral")


def _choi_phases(job, subject) -> dict:
    tab = _seq_explain_table()
    if job is None or tab is None or (job, int(subject)) not in tab.index:
        return {"gate": None, "phases": []}
    r = tab.loc[(job, int(subject))]
    phi = np.array([r[f"phi_{p}"] for p in SEQ_PHASES])
    others = tab[(tab.group == "Ctrl") & (tab.index.get_level_values("subject") != int(subject))]
    phi_c = phi - np.array([others[f"phi_{p}"].median() for p in SEQ_PHASES])
    share = np.abs(phi) / (np.abs(phi).sum() + 1e-12)
    ph = [{"phase": p, "share": round(float(share[k]), 4), "toward_adhd": bool(phi_c[k] > 0)}
          for k, p in enumerate(SEQ_PHASES)]
    return {"gate": bool(r.gate), "phases": sorted(ph, key=lambda d: -d["share"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", default="data/processed/features_v2_nowisc.csv")
    args = ap.parse_args()
    run = ROOT / args.tag
    cases = json.loads((run / "cases.json").read_text())
    seed = json.loads((run / "summary.json").read_text())["seed"]
    df, y, groups = load_features(args.features)
    out, worst = {}, {a: 0.0 for a in AGENTS}
    for b, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df.index.to_numpy(), y, groups), 1):
        train = df.iloc[tr]
        ctrl = train[train.group == "Ctrl"]
        for agent in AGENTS:
            fa = fit_agent(train, y[tr], agent)
            cols = feature_columns(train, agent)
            used = cols[:-1] if agent == "Oculomotor" else cols          # cột tuổi chỉ để hiệu chỉnh
            sel = fa.model.named_steps.get("sel")
            keep = list(sel.keep_) if sel is not None else list(range(len(used)))
            for p in te:
                row = df.loc[p]
                sid = f"{int(row.subject):02d}"
                assert cases[sid]["bucket"] == b, (sid, b)
                sp = next(r for r in cases[sid]["specialist_reports"] if r["agent_name"] == agent)
                X = row[cols].to_numpy(dtype=float)[None, :]
                risk = float(fa.model.predict_proba(X)[0, 1])
                ref = sp["feature_model_score"] if agent == "Pupillometry" and sp.get("feature_model_score") is not None \
                    else sp["risk_score"]
                worst[agent] = max(worst[agent], abs(risk - ref))
                phi = _shap_contributions(fa.model, X)[0]
                tot = float(np.abs(phi[keep]).sum()) or 1.0
                items = []
                for j in keep:
                    f = used[j]
                    v = float(row[f])
                    rf = ctrl[f].dropna().to_numpy()
                    items.append({"feature": f, "value": round(v, 4) if np.isfinite(v) else None,
                                  "typical": round(float(np.median(rf)), 4),
                                  "z": round(float(z_of(v, rf)), 2) if np.isfinite(v) else 0.0,
                                  "rank": ctrl_rank(v, rf) if np.isfinite(v) else None,
                                  "shap": round(float(phi[j]), 5), "share": round(abs(float(phi[j])) / tot, 4)})
                d = {"risk": round(risk, 4), "inputs": sorted(items, key=lambda x: -x["share"])}
                if agent == "Pupillometry" and sp.get("seq_net_score") is not None:
                    d.update(choi_risk=sp["seq_net_score"], combined=sp["risk_score"],
                             choi=_choi_phases(fa.seq_job, row.subject))
                out.setdefault(sid, {})[agent] = d
    assert max(worst.values()) <= 1e-3, f"điểm tính lại lệch trace: {worst}"
    (run / "model_inputs.json").write_text(json.dumps(dict(sorted(out.items())), ensure_ascii=False, indent=1))
    print(f"{len(out)} trẻ; lệch tối đa {', '.join(f'{a} {v:.1e}' for a, v in worst.items())} -> {run / 'model_inputs.json'}")


if __name__ == "__main__":
    main()
