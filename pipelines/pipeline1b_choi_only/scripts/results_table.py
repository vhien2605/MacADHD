"""
Bảng kết quả cho slide (định dạng giống slide 14-15 của MacDys): từng kênh RF,
RF hợp nhất 3 kênh, MAS + LLM — trên cùng bộ fold.

Tầng Specialist chạy lại tại chỗ (không LLM, vài giây mỗi seed) để có điểm của từng
kênh. Nhãn MAS lấy từ các lượt LLM ĐÚNG cấu hình (MASADHD_BOARD_MODE=macdys, Critic
MAS-ADHD):
    seed 40  outputs/exp_mas_trace_macdys/<model>/cases.json
    seed 41  outputs/exp_mas_trace_macdys/nemotron_s41/cases.json
    seed 42  outputs/exp_mas_trace_macdys/nemotron_s42/cases.json
Mọi lượt dùng z định vị kiểu rank (agents/specialist.py · Z_NORM).

Ca LLM không trả lời (fallback) được tính bằng đúng đầu ra hệ trả ra — báo cáo thuần
luật — chứ không bị loại, để mọi dòng cùng n = 50. Số ca fallback ghi kèm.

AUC của dòng MAS lấy từ điểm hợp nhất của luật (`weighted_risk`): LLM chỉ chốt nhãn,
không sinh điểm liên tục.

    .venv/bin/python scripts/results_table.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.board import rule_based_baseline                       # noqa: E402
from agents.specialist import AGENTS, fit_agent, run_specialist    # noqa: E402
from scripts._bench import load_features                           # noqa: E402
from scripts.exp_mas_trace import holdout_split                    # noqa: E402

SEEDS = [40]   # workflow hiện tại mới chạy seed 40 (41/42 là workflow cũ)
# Holdout validation: MỘT lần chia 70/30 phân tầng theo nhãn, seed 40 (35 trẻ train / 15 trẻ test), cố định
# trước khi chạy — không chọn theo kết quả. Nhãn MAS từ lượt chạy riêng:
#   scripts/exp_mas_trace.py --holdout 0.3 --tag <model>_holdout
HOLDOUT_SEED, HOLDOUT_TEST = 40, 0.3
OUT = Path("outputs/exp_mas_trace_macdys/results_table.json")
# Workflow hiện tại (sau sửa): chiều ADHD trong evidence (MASADHD_ADHD_DIRECTION=1) + luật Critic suy luận theo
# mệnh đề + bước khoá nhãn viết đủ bằng chứng mạnh vào phần giải thích (MASADHD_FULL_EVIDENCE=1).
# Các lượt workflow cũ (nemotron, gptoss, glm, nemotron_s41/_s42, *_holdout) vẫn trên đĩa, không đưa vào bảng
# để không trộn hai workflow.
WORKFLOW = "fullev2"
MAS_RUNS = {   # (model, seed | "holdout") -> nguồn nhãn MAS
    **{(m, 40): ("cases", f"outputs/exp_mas_trace_macdys/{m}_{WORKFLOW}/cases.json") for m in ("nemotron", "gptoss", "glm")},
    **{(m, "holdout"): ("cases", f"outputs/exp_mas_trace_macdys/{m}_holdout_{WORKFLOW}/cases.json")
       for m in ("nemotron", "gptoss", "glm")},
}
MODEL_NAME = {"nemotron": "Nemotron-3-Super-120B-A12B", "gptoss": "gpt-oss-120b", "glm": "GLM-5.3"}

# BASELINE MỚI (MASADHD_GAZE=levy): Gaze chỉ 5 số mũ Lévy · LR, Behavioral không WISC (features_v2_nowisc.csv).
# Nemotron-3-Super bị NVIDIA gỡ (404 từ 20/10/2026) -> dòng Nemotron chạy bằng Nemotron-3.5-Super-120B; GLM không chạy lại.
#   _runs/levy_base.sh: nemotron35_levy · nemotron35_holdout_levy · gptoss_levy · gptoss_holdout_levy
LEVY = os.environ.get("MASADHD_GAZE") == "levy"
FEATURES = "data/processed/features_v2_nowisc.csv" if LEVY else "data/processed/features.csv"
if LEVY:
    OUT = Path("outputs/exp_mas_trace_macdys/results_table_levy.json")
    MAS_RUNS = {("nemotron", 40): ("cases", "outputs/exp_mas_trace_macdys/nemotron35_levy/cases.json"),
                ("gptoss", 40): ("cases", "outputs/exp_mas_trace_macdys/gptoss_levy/cases.json"),
                ("nemotron", "holdout"): ("cases", "outputs/exp_mas_trace_macdys/nemotron35_holdout_levy/cases.json"),
                ("gptoss", "holdout"): ("cases", "outputs/exp_mas_trace_macdys/gptoss_holdout_levy/cases.json")}
    MODEL_NAME = {"nemotron": "Nemotron-3.5-Super-120B", "gptoss": "gpt-oss-120b"}


def metrics(y, lab, score):
    return {"acc": float(accuracy_score(y, lab)), "f1": float(f1_score(y, lab)),
            "auc": float(roc_auc_score(y, score))}


def rule_layer(df, y, groups, seed, splits=None):
    rows = []
    if splits is None:
        splits = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df.index.to_numpy(), y, groups)
    for k, (tr, te) in enumerate(splits, start=1):
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(df_tr, y_tr)]
        agents = {n: fit_agent(df_tr, y_tr, n, inner) for n in AGENTS}
        norms = df_tr[df_tr.group == "Ctrl"]
        for pos in te:
            row = df.loc[pos]
            reps = [run_specialist(agents[n], row, norms) for n in AGENTS]
            base = rule_based_baseline(reps)
            r = {"subject": int(row.subject), "label": int(row.label), "bucket": k, "n_train": len(tr),
                 "wr": base["weighted_risk"], "lab_rule": int(base["final_risk_level"] == "high_risk")}
            for rep in reps:
                r[f"{rep.agent_name}_risk"] = rep.risk_score
                r[f"{rep.agent_name}_lab"] = int(rep.predicted_label == "high_risk")
            rows.append(r)
    return pd.DataFrame(rows).set_index("subject")


def mas_labels(model, seed, which="board_final"):
    src = MAS_RUNS.get((model, seed))
    if not src or not Path(src[1]).exists():
        return None
    if src[0] == "cases":
        cs = json.loads(Path(src[1]).read_text())
        lab = {int(c["subject_id"]): int(c[which]["final_risk_level"] == "high_risk") for c in cs.values()}
        fb = sum(c.get("board_draft_source") != "llm" for c in cs.values())
    else:
        d = pd.read_csv(src[1])
        lab = dict(zip(d.subject, d.lab_llm))
        fb = int(d.fallback.sum())
    return pd.Series(lab), fb, src[1]


def score_methods(R, seed):
    res = {}
    for ch in AGENTS:
        res[f"RF · {ch}"] = metrics(R.label, R[f"{ch}_lab"], R[f"{ch}_risk"])
    res["RF · 3 kênh (sum rule)"] = metrics(R.label, R.lab_rule, R.wr)
    for model in MODEL_NAME:
        got = mas_labels(model, seed)
        if got is None:
            continue
        lab, fb, src = got
        lab = lab.reindex(R.index)
        if lab.isna().any():   # lượt chưa chạy xong / chỉ có vài trẻ minh hoạ -> chưa đưa vào bảng
            continue
        m = metrics(R.label, lab, R.wr)
        m.update({"fallback": fb, "source": src})
        res[f"MAS + {MODEL_NAME[model]}"] = m
        # Ablation KHÔNG Critic, cùng workflow: Board nháp -> (bỏ Critic) -> bước bổ sung khoá nhãn. Bước bổ sung không
        # đổi nhãn nên nhãn = nhãn bản nháp đã lưu sẵn trong cùng lượt — không cần gọi LLM lại.
        nc = mas_labels(model, seed, "board_draft")[0].reindex(R.index)
        m = metrics(R.label, nc, R.wr)
        m.update({"source": src, "which": "board_draft"})
        res[f"MAS + {MODEL_NAME[model]} · không Critic"] = m
    return res


def main():
    df, y, groups = load_features(FEATURES)
    per_seed = {}
    for seed in SEEDS:
        R = rule_layer(df, y, groups, seed)
        res = score_methods(R, seed)
        per_seed[seed] = res
        print(seed, {k: round(v["acc"], 3) for k, v in res.items()})

    T = rule_layer(df, y, groups, HOLDOUT_SEED, [holdout_split(len(df), y, HOLDOUT_TEST, HOLDOUT_SEED)])
    holdout = {"seed": HOLDOUT_SEED, "test_size": HOLDOUT_TEST, "n_train": int(T.n_train.iloc[0]),
               "n_test": len(T), "test_adhd": int(T.label.sum()), "subjects": T.index.tolist(),
               "methods": score_methods(T, "holdout")}
    print("holdout", {k: round(v["acc"], 3) for k, v in holdout["methods"].items()})

    methods = list(dict.fromkeys(k for r in per_seed.values() for k in r))
    mean = {}
    for mth in methods:
        vals = [per_seed[s][mth] for s in SEEDS if mth in per_seed[s]]
        mean[mth] = {k: {"mean": float(np.mean([v[k] for v in vals])), "sd": float(np.std([v[k] for v in vals], ddof=1))
                         if len(vals) > 1 else 0.0} for k in ("acc", "f1", "auc")}
        mean[mth]["n_seeds"] = len(vals)
    OUT.write_text(json.dumps({"seeds": SEEDS, "per_seed": per_seed, "mean": mean,
                               "holdout": holdout}, ensure_ascii=False, indent=1))
    print("ghi:", OUT)


if __name__ == "__main__":
    main()
