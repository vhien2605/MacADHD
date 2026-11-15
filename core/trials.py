"""
Trích đặc trưng cấp TRIAL (không phải cấp phiên).

Lý do làm hướng này: đặc trưng cấp phiên phần lớn là TRUNG BÌNH của 160 trial.
Trung bình xoá đúng thứ mà tài liệu ADHD coi là dấu hiệu cốt lõi — sự KHÔNG ỔN
ĐỊNH giữa các lần làm (intra-individual variability). Kofler và cộng sự (2013)
tổng hợp 319 nghiên cứu, thấy IIV tách nhóm mạnh hơn hiệu suất trung bình
(Hedges' g ~ 0,76). Nếu mô hình chấm điểm TỪNG trial rồi mới tổng hợp, ta giữ
được cả trung vị lẫn độ tản mạn và độ lệch của phân bố điểm.

Mỗi hàng = một trial. Cột giữ đúng ba tiền tố pupil_ / gaze_ / behav_ để tái
dùng cơ chế chọn đặc trưng theo kênh của Specialist Agent.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from core import gaze as G
from core import pupil as P
from core.epochs import find_trial_onsets, window_slice
from core.loader import Session


def trial_rows(session: Session) -> List[Dict[str, float]]:
    clean, valid_p = P.preprocess(session.diameter)
    valid = G.valid_mask(session.gaze, valid_p)
    onsets = find_trial_onsets(session.events)
    n = clean.size

    enc_slices = [sl for sl in (window_slice(o, "encoding", n) for o in onsets) if sl is not None]
    center = G.estimate_task_center(session.gaze, valid, enc_slices)
    off_grid_all = G.off_grid(session.gaze, center)
    cells = G.grid_cell(session.gaze, center)

    trials = session.trials
    rows: List[Dict[str, float]] = []

    for k, onset in enumerate(onsets):
        r: Dict[str, float] = {
            "subject": session.subject,
            "group": session.group,
            "label": session.label if session.label is not None else np.nan,
            "trial_index": k,
            "trial_pos": k / max(len(onsets) - 1, 1),   # vị trí trong phiên -> bắt hiệu ứng mệt mỏi
        }

        # ---- điều kiện thiết kế (giống nhau ở mọi trẻ, nhưng phản ứng thì khác)
        for name, col in (("load", "Load"), ("distractor", "Distractor"),
                          ("probe_present", "CorrResponse")):
            arr = trials[col]
            r[f"cond_{name}"] = float(arr[k]) if k < arr.size else np.nan

        # ---- Pupillometry -------------------------------------------------
        sl_base = window_slice(onset, "baseline", n)
        base_mean = np.nan
        if sl_base is not None:
            seg = clean[sl_base]
            if np.isfinite(seg).any():
                base_mean = float(np.nanmean(seg))
        r["pupil_baseline"] = base_mean

        for name in ("encoding", "delay", "distractor", "probe"):
            sl = window_slice(onset, name, n)
            v = np.nan
            if sl is not None and np.isfinite(base_mean):
                seg = clean[sl]
                if np.isfinite(seg).any():
                    v = float(np.nanmean(seg)) - base_mean
            r[f"pupil_tepr_{name}"] = v

        sl_probe = window_slice(onset, "probe", n)
        r["pupil_peak_probe"] = np.nan
        r["pupil_slope_probe"] = np.nan
        r["pupil_valid_trial"] = np.nan
        if sl_probe is not None:
            seg = clean[sl_probe]
            m = np.isfinite(seg)
            r["pupil_valid_trial"] = float(valid_p[sl_probe].mean())
            if m.any() and np.isfinite(base_mean):
                r["pupil_peak_probe"] = float(np.nanmax(seg)) - base_mean
                # độ dốc giãn sau probe: LC-NE huy động nhanh hay chậm
                idx = np.arange(seg.size)[m]
                if idx.size > 50:
                    r["pupil_slope_probe"] = float(
                        np.polyfit(idx[: idx.size // 2], seg[m][: idx.size // 2], 1)[0] * 1000
                    )

        # ---- Oculomotor ---------------------------------------------------
        r.update({k2: np.nan for k2 in (
            "gaze_fix_stability_probe", "gaze_off_grid_probe", "gaze_n_fix_probe",
            "gaze_fix_dur_probe", "gaze_off_grid_distractor", "gaze_fix_stability_distractor",
            "gaze_cells_encoding", "gaze_revisit_encoding", "gaze_scanpath_encoding",
        )})

        if sl_probe is not None:
            m = valid[sl_probe]
            if m.sum() >= 300:
                gx, gy = session.gaze[0, sl_probe][m], session.gaze[1, sl_probe][m]
                r["gaze_fix_stability_probe"] = float(np.hypot(np.std(gx), np.std(gy)))
                r["gaze_off_grid_probe"] = float(off_grid_all[sl_probe][m].mean())
                fix = G.detect_fixations(session.gaze, valid, sl_probe.start, sl_probe.stop)
                r["gaze_n_fix_probe"] = float(len(fix))
                if fix:
                    r["gaze_fix_dur_probe"] = float(np.mean([b - a for a, b in fix]))

        sl_dist = window_slice(onset, "distractor", n)
        if sl_dist is not None:
            m = valid[sl_dist]
            if m.sum() >= 150:
                gx, gy = session.gaze[0, sl_dist][m], session.gaze[1, sl_dist][m]
                r["gaze_off_grid_distractor"] = float(off_grid_all[sl_dist][m].mean())
                r["gaze_fix_stability_distractor"] = float(np.hypot(np.std(gx), np.std(gy)))

        sl_enc = window_slice(onset, "encoding", n)
        if sl_enc is not None:
            m = valid[sl_enc]
            if m.sum() >= 500:
                seq = cells[sl_enc][m]
                inside = seq[seq >= 0]
                if inside.size:
                    r["gaze_cells_encoding"] = float(len(np.unique(inside)))
                    trans = inside[np.r_[True, np.diff(inside) != 0]]
                    if len(trans):
                        r["gaze_revisit_encoding"] = 1.0 - len(np.unique(trans)) / len(trans)
                gx, gy = session.gaze[0, sl_enc][m], session.gaze[1, sl_enc][m]
                r["gaze_scanpath_encoding"] = float(np.nansum(np.hypot(np.diff(gx), np.diff(gy))))

        # ---- Behavioral ---------------------------------------------------
        perf = trials["Perform"]
        rt = trials["Rtime"]
        p_k = float(perf[k]) if k < perf.size else np.nan
        rt_k = float(rt[k]) if k < rt.size else np.nan
        r["behav_correct"] = p_k
        r["behav_rt"] = rt_k
        r["behav_omission"] = 1.0 if not np.isfinite(p_k) else 0.0
        r["behav_slow"] = 1.0 if (np.isfinite(rt_k) and rt_k >= 1200) else 0.0
        # RT so với chính trẻ đó ở trial trước — nhịp làm bài có đều không
        r["behav_rt_prev"] = float(rt[k - 1]) if k > 0 and k - 1 < rt.size else np.nan
        r["behav_rt_delta"] = (
            abs(rt_k - r["behav_rt_prev"])
            if np.isfinite(rt_k) and np.isfinite(r["behav_rt_prev"]) else np.nan
        )
        rows.append(r)

    return rows
