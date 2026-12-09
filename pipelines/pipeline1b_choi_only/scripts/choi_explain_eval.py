"""
Đánh giá giải thích Choi theo pha trên trẻ mạng CHƯA thấy (đầu ra Kaggle của scripts/choi_explain_jobs.py, v6).

Mỗi trẻ được giải thích bằng model của bucket chứa nó (5 job ngoài của seed 40 = 50 trẻ, mỗi trẻ đúng 1 lần).
Mốc chính = K trial Ctrl thật của tập train (ctrl_trials); ctrl_trials_b = K trial khác rút độc lập.
  reproducibility   điểm của model train lại (v5) vs điểm đang dùng trong hệ (outputs/choi_jobs/scores)
  additivity        F(trẻ) = mean f(mốc) + Σ Φ
  baseline          Spearman Φ ctrl_trials ↔ ctrl_trials_b (độ nhạy theo cách rút mốc); ↔ mask (câu hỏi khác)
  deletion          tương quan Φ ↔ Δ (đưa RIÊNG pha về mốc), |Δ| pha đầu / trung bình các pha còn lại,
                    cùng dấu trên các pha đáng kể (|Φ| ≥ 10 % Σ|Φ|)
  half-split        Spearman Φ của hai nửa trial rời nhau
  randomized        Spearman Φ mạng thật ↔ mạng khởi tạo ngẫu nhiên (phải thấp)
  group             AUC tách ADHD / Ctrl của Φ từng pha (giải thích có mang thông tin nhóm không)
  E1↔E2             pha đứng đầu đẩy rủi ro LÊN thì mức z của trẻ ở pha đó có nằm về phía nhóm ADHD so với Ctrl không
                    (data/processed/pupil_phase_signal.csv, scripts/choi_phase_signal.py)
  gate              giải thích "dùng được" khi baseline ≥ 0,6 và half-split ≥ 0,6

    .venv/bin/python scripts/choi_explain_eval.py --dir outputs/choi_explain_v6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

PHASES = ["encoding", "delay", "distractor", "wait", "probe", "feedback"]
SECONDS = np.array([3.3, 0.6, 0.5, 0.5, 1.6, 1.5])
GATE = 0.6
SIGNAL_COL = {"encoding": "pupil_tepr_encoding", "delay": "pupil_tepr_delay", "distractor": "pupil_tepr_distractor",
              "probe": "pupil_tepr_probe"}


def rho(a, b) -> float:
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float("nan")


def e2_consistent(sig: pd.DataFrame, phase: str, s: int, ctrl_train, adhd_train, phi: float) -> bool:
    """Tín hiệu THÔ (đã trừ mức nghỉ, như đồ thị A của slide) của trẻ ở pha này nằm về phía nhóm mà đóng góp Φ
    chỉ tới (Φ > 0 → phía ADHD) so với trung vị Ctrl của tập train — để Reporter biết được nói "khớp" hay không."""
    # cùng con số Reporter in ra: chỉ số đã có (agents/specialist.SEQ_SIGNAL_FEATURE) hoặc cột tín hiệu theo pha
    col = SIGNAL_COL.get(phase, f"pupil_phase_{phase}_all")
    c, a = sig.loc[ctrl_train, col].median(), sig.loc[adhd_train, col].median()
    toward = np.sign(sig.loc[s, col] - c) == np.sign(a - c)
    return bool(toward if phi > 0 else not toward)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/choi_explain_v6")
    ap.add_argument("--scores", default="outputs/choi_explain/scores", help="điểm của model train lại (v5)")
    args = ap.parse_args()
    D = Path(args.dir)
    jobs = json.loads(Path("outputs/choi_jobs/jobs.json").read_text())
    groups = pd.read_csv("data/processed/choi_trials_meta.csv").groupby("subject").group.first()
    sig = pd.read_csv("data/processed/pupil_phase_signal.csv").set_index("subject")
    feats = pd.read_csv("data/processed/features_v2_nowisc.csv")
    sig = sig.join(feats[feats.label.notna()].set_index("subject")[list(SIGNAL_COL.values())])   # bỏ phiên on-ADHD
    rng = np.random.default_rng(0)

    rows, repro = [], []
    for f in sorted((D / "phi").glob("*.npz")):
        jid = f.stem
        z = np.load(f)
        new = pd.read_csv(Path(args.scores) / f"{jid}.csv", index_col=0).score
        old = pd.read_csv(f"outputs/choi_jobs/scores/{jid}.csv", index_col=0).score
        train = set(jobs[jid]["train"])
        repro += [{"job": jid, "subject": s, "old": old[s], "new": new[s]} for s in sorted(set(new.index) - train)]
        ctrl_train = [s for s in train if groups.get(s) == "Ctrl"]
        adhd_train = [s for s in train if groups.get(s) == "off-ADHD"]
        for s in np.unique(z["subject"]):
            m = z["subject"] == s
            P = {b: z[f"{b}__phi"][m] for b in ("ctrl_trials", "ctrl_trials_b", "mask")}
            Phi = {b: v.mean(0) for b, v in P.items()}
            phi = Phi["ctrl_trials"]
            d = z["ctrl_trials__deletion"][m].mean(0)
            k = int(np.argmax(np.abs(phi)))
            big = np.abs(phi) >= 0.1 * np.abs(phi).sum()
            perm = rng.permutation(m.sum())
            h = len(perm) // 2
            # E2 theo không gian mạng: mức z của pha so với Ctrl / ADHD của TẬP TRAIN (không dùng chính trẻ)
            col = f"choi_z_{PHASES[k]}_all"
            c_med, a_med = sig.loc[ctrl_train, col].median(), sig.loc[adhd_train, col].median()
            toward_adhd = np.sign(sig.loc[s, col] - c_med) == np.sign(a_med - c_med)
            row = {"job": jid, "subject": int(s), "group": groups[s], "n_trials": int(m.sum()),
                   "score_new": float(new[s]), "score_old": float(old[s]),
                   "f": float(z["ctrl_trials__full"][m].mean()), "base": float(z["ctrl_trials__base"][m].mean()),
                   "additivity_err": float(z["ctrl_trials__full"][m].mean() - z["ctrl_trials__base"][m].mean() - phi.sum()),
                   "rho_baseline": rho(phi, Phi["ctrl_trials_b"]),
                   "rho_mask": rho(phi, Phi["mask"]),
                   "del_corr": float(np.corrcoef(d, phi)[0, 1]),
                   "del_top_vs_rest": float(abs(d[k]) / (np.abs(np.delete(d, k)).mean() + 1e-9)),
                   "del_sign_big": float(np.mean(np.sign(d[big]) == np.sign(phi[big]))),
                   "rho_half": rho(P["ctrl_trials"][perm[:h]].mean(0), P["ctrl_trials"][perm[h:]].mean(0)),
                   "rho_logit": rho(phi, z["ctrl_trials__phi_logit"][m].mean(0)),
                   "rho_random": rho(phi, z["random__phi"][m].mean(0)),
                   "top": PHASES[k], "top_phi": float(phi[k]),
                   "top_share": float(abs(phi[k]) / (np.abs(phi).sum() + 1e-9)),
                   "e1_e2_consistent": bool(toward_adhd) if phi[k] > 0 else bool(not toward_adhd),
                   **{f"phi_{p}": float(v) for p, v in zip(PHASES, phi)},
                   **{f"e2_{p}": e2_consistent(sig, p, s, ctrl_train, adhd_train, v) for p, v in zip(PHASES, phi)}}
            row["gate"] = bool(row["rho_baseline"] >= GATE and row["rho_half"] >= GATE)
            rows.append(row)

    df = pd.DataFrame(rows)
    rp = pd.DataFrame(repro)
    df.to_csv(D / "eval_per_child.csv", index=False)
    y = (df.group != "Ctrl").astype(int)
    q = lambda c: f"trung vị {df[c].median():.2f} [p10 {df[c].quantile(.1):.2f}, p90 {df[c].quantile(.9):.2f}]"  # noqa: E731
    L = [f"# Giải thích Choi theo pha — trẻ mạng chưa thấy (seed 40, {len(df)} trẻ, {df.job.nunique()} model)", "",
         "Mốc chính: trial Ctrl thật của tập train cùng tải (K mốc). Φ trên xác suất ADHD.", "",
         "## Tái lập điểm (model train lại vs điểm đang dùng trong hệ)", "",
         f"- tương quan {rp.old.corr(rp.new):.3f}; |chênh| trung vị {(rp.old - rp.new).abs().median():.3f}, "
         f"lớn nhất {(rp.old - rp.new).abs().max():.3f}; cùng phía 0,5: {((rp.old >= .5) == (rp.new >= .5)).mean():.0%}", "",
         "## Độ trung thực", "",
         f"- cộng đúng: |sai số| lớn nhất {df.additivity_err.abs().max():.1e}",
         f"- độ nhạy theo mốc (hai bộ K trial Ctrl rút độc lập): {q('rho_baseline')}",
         f"- so với mốc mask (câu hỏi khác — thông tin riêng của pha): {q('rho_mask')}",
         f"- deletion: tương quan Φ↔Δ {q('del_corr')}; |Δ| pha đầu / các pha còn lại {q('del_top_vs_rest')}; "
         f"cùng dấu trên pha đáng kể {df.del_sign_big.mean():.0%}",
         f"- tách đôi trial: {q('rho_half')}",
         f"- logit ↔ xác suất: {q('rho_logit')}",
         f"- mạng ngẫu nhiên ↔ mạng thật (phải thấp): {q('rho_random')}",
         f"- E1↔E2 (pha đầu: chiều đóng góp khớp chiều tín hiệu so với Ctrl/ADHD của tập train): "
         f"{df.e1_e2_consistent.mean():.0%}",
         f"- **qua cổng (độ nhạy mốc ≥ {GATE} và tách đôi ≥ {GATE}): {df.gate.sum()}/{len(df)} trẻ**", "",
         "## Mạng nhìn vào pha nào", "",
         "| | " + " | ".join(PHASES) + " |", "|---" * (len(PHASES) + 1) + "|"]
    for g, gg in df.groupby("group"):
        L.append(f"| Φ {g} | " + " | ".join(f"{gg[f'phi_{p}'].mean():+.3f}" for p in PHASES) + " |")
    for g, gg in df.groupby("group"):
        L.append(f"| Φ/giây {g} | " + " | ".join(f"{gg[f'phi_{p}'].mean() / s:+.3f}" for p, s in zip(PHASES, SECONDS)) + " |")
    L.append("| AUC tách nhóm | " + " | ".join(f"{roc_auc_score(y, df[f'phi_{p}']):.2f}" for p in PHASES) + " |")
    L += ["", "Pha đứng đầu: " + ", ".join(f"{k} {v}" for k, v in df.top.value_counts().items()),
          f"Tỉ trọng pha đầu trong Σ|Φ|: {q('top_share')}", ""]
    (D / "eval.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
