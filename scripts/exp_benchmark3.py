"""
Benchmark ba cách ghép hệ thống — đo bằng CHÍNH code của hệ, không cài lại.

Vì sao cần script này: các bảng trước lấy số từ `scripts/_bench.py`, một khung đo
viết lại để chạy nhanh. Khung đó có thể lệch so với đường chạy thật ở những chi
tiết nhỏ (đáng kể nhất: `rule_based_baseline` LÀM TRÒN weighted_risk về 4 chữ số
trước khi dựng ROC tìm ngưỡng, khung đo không làm tròn). Ở đây mọi thứ đi qua
đúng hàm mà hệ dùng:

    agents.specialist.fit_agent / run_specialist      huấn luyện + chấm
    agents.board.rule_based_baseline                  tính điểm hợp nhất
    agents.workflow.build_graph                       đồ thị LangGraph thật
    scripts.evaluate_system.train_fold_threshold      ngưỡng Youden trên train
    scripts.evaluate_system.flat_rf_baseline          baseline gộp phẳng

Bốn cấu hình đo trên CÙNG bộ fold, cùng ngưỡng:

  flat      RandomForest gộp thẳng 121 đặc trưng — mốc không có MAS
  sum       3 Specialist -> rule_based_baseline, KHÔNG đi qua Board/Critic
  board     đồ thị đầy đủ nhưng allow_revision=False  (Board, bỏ vòng Critic)
  full      đồ thị đầy đủ, allow_revision=True        (MAS đầy đủ)

`sum` và `board` đi qua hai đường mã nguồn khác nhau nhưng cùng gọi tới
`rule_based_baseline`, nên nếu chúng lệch nhau thì có lỗi ở đâu đó — script in
ra số ca lệch để phát hiện.

Chạy ở tầng luật (llm=None) vì đó là tầng sinh ra mọi con số trong README.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from agents.board import rule_based_baseline                      # noqa: E402
from agents.specialist import AGENTS, fit_agent, run_specialist    # noqa: E402
from agents.workflow import build_graph                            # noqa: E402
from scripts.evaluate_system import flat_rf_baseline, train_fold_threshold  # noqa: E402
from scripts.run_assessment import wisc_context                    # noqa: E402

CONFIGS = ["flat", "sum", "board", "full"]


def one_seed(df, y, groups, seed, n_buckets=5) -> dict:
    graph = build_graph()
    n = len(y)
    risk = {c: np.zeros(n) for c in CONFIGS}
    lab = {c: np.zeros(n, dtype=int) for c in CONFIGS}

    cv = StratifiedGroupKFold(n_buckets, shuffle=True, random_state=seed)
    for tr, te in cv.split(df.index.to_numpy(), y, groups):
        df_tr, y_tr = df.iloc[tr], y[tr]
        inner = [i for i, _ in StratifiedKFold(5, shuffle=True,
                                               random_state=0).split(df_tr, y_tr)]
        agents = {name: fit_agent(df_tr, y_tr, name, inner) for name in AGENTS}
        norms = df_tr[df_tr.group == "Ctrl"]
        if norms.empty:
            norms = df[df.group == "Ctrl"]

        risk["flat"][te] = flat_rf_baseline(df, y, tr, te)
        thr = train_fold_threshold(df_tr, y_tr, agents, norms)   # hàm THẬT của hệ

        for pos in te:
            row = df.loc[pos]
            reports = [run_specialist(agents[name], row, norms) for name in AGENTS]
            # (1) sum thuần — không đi qua Board/Critic
            risk["sum"][pos] = rule_based_baseline(reports)["weighted_risk"]
            # (2)(3) qua đồ thị LangGraph thật
            base = dict(subject_id=str(int(row.subject)), group_truth=row.group,
                        row=row, norms=norms, agents=agents,
                        wisc_context=wisc_context(row), llm=None)
            risk["board"][pos] = graph.invoke({**base, "allow_revision": False}
                                              )["final_report"]["board_final"]["weighted_risk"]
            risk["full"][pos] = graph.invoke({**base, "allow_revision": True}
                                             )["final_report"]["board_final"]["weighted_risk"]
        for c in ("sum", "board", "full"):
            lab[c][te] = (risk[c][te] >= thr).astype(int)
        lab["flat"][te] = (risk["flat"][te] >= 0.5).astype(int)

    out = {"seed": seed}
    for c in CONFIGS:
        out[f"{c}_acc"] = accuracy_score(y, lab[c])
        out[f"{c}_f1"] = f1_score(y, lab[c])
        out[f"{c}_auc"] = roc_auc_score(y, risk[c])
    out["n_diff_sum_board"] = int((risk["sum"] != risk["board"]).sum())
    out["n_diff_board_full"] = int((risk["board"] != risk["full"]).sum())
    out["max_abs_diff"] = float(np.abs(risk["sum"] - risk["full"]).max())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/processed/features.csv")
    ap.add_argument("--seed-start", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default="outputs/exp_benchmark3")
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    df = df[df.label.notna()].reset_index(drop=True)
    y = df.label.astype(int).to_numpy()
    groups = df.subject.to_numpy()
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))

    print(f"n={len(y)} trẻ | 5 bucket × {len(seeds)} seed (seed {seeds[0]}–{seeds[-1]}) "
          f"| tầng luật, dùng code thật của hệ\n")
    r = pd.DataFrame(Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(one_seed)(df, y, groups, s) for s in seeds))
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    r.to_csv(out_dir / "per_seed.csv", index=False)

    names = {"flat": "RandomForest gộp phẳng (không MAS)",
             "sum":  "3 Specialist — sum thuần",
             "board": "3 Specialist + Board (bỏ Critic)",
             "full": "MAS đầy đủ (+ Critic + revision)"}
    print(f"\n{'Cấu hình':<38}{'Accuracy':>18}{'F1':>18}{'AUC':>18}")
    print("-" * 92)
    for c in CONFIGS:
        print(f"{names[c]:<38}{r[f'{c}_acc'].mean():>10.4f} ±{r[f'{c}_acc'].std():<6.4f}"
              f"{r[f'{c}_f1'].mean():>10.4f} ±{r[f'{c}_f1'].std():<6.4f}"
              f"{r[f'{c}_auc'].mean():>10.4f} ±{r[f'{c}_auc'].std():<6.4f}")

    print(f"\nKiểm tính đồng nhất trên {len(seeds) * len(y)} lượt chấm:")
    print(f"  số ca sum ≠ board        : {int(r.n_diff_sum_board.sum())}")
    print(f"  số ca board ≠ full       : {int(r.n_diff_board_full.sum())}")
    print(f"  chênh lệch tuyệt đối lớn nhất sum vs full: {r.max_abs_diff.max():.3e}")
    print(f"\nĐóng góp của phân rã agent (MAS − gộp phẳng):")
    for k in ("acc", "f1", "auc"):
        print(f"  Δ{k} = {r[f'full_{k}'].mean() - r[f'flat_{k}'].mean():+.4f}")

    (out_dir / "summary.json").write_text(json.dumps(
        {"seeds": seeds,
         **{c: {k: [float(r[f'{c}_{k}'].mean()), float(r[f'{c}_{k}'].std())]
                for k in ("acc", "f1", "auc")} for c in CONFIGS},
         "n_diff_sum_board": int(r.n_diff_sum_board.sum()),
         "n_diff_board_full": int(r.n_diff_board_full.sum()),
         "max_abs_diff": float(r.max_abs_diff.max())},
        ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {out_dir}")


if __name__ == "__main__":
    main()
