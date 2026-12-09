"""
Trích đặc trưng cấp phiên cho ba specialist agent.

Trục phân rã theo KÊNH BẰNG CHỨNG, không theo nhiệm vụ (bộ dữ liệu chỉ có một
nhiệm vụ Sternberg duy nhất). Mỗi agent tính đặc trưng của mình cho từng giai
đoạn trial và từng điều kiện.

Tiền tố cột khớp cơ chế chọn đặc trưng theo prefix kế thừa từ MacDys:
    pupil_   Agent A — Pupillometry / Arousal
    gaze_    Agent B — Oculomotor / Gaze
    behav_   Agent C — Behavioral / Executive
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import norm, skew

from core.loader import Session
from core import gaze as G
from core import pupil as P
from core.trials import trial_rows
from core.epochs import WINDOWS, find_trial_onsets, window_slice

LOAD_LOW, LOAD_HIGH = 1, 2
DIST_NEUTRAL, DIST_EMPTY, DIST_TASK, DIST_EMOTIONAL = 3, 4, 5, 6
PROBE_PRESENT, PROBE_ABSENT = 1, 2

MIN_TRIALS_PER_CONDITION = 20  # dưới ngưỡng này thì đặc trưng theo điều kiện không tin được


def _nanmean(values) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).any():
        return np.nan
    return float(np.nanmean(arr))


def _safe_diff(a, b) -> float:
    """Hiệu hai nhóm, NaN nếu nhóm nào quá ít trial để tin."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.isfinite(a).sum() < MIN_TRIALS_PER_CONDITION or np.isfinite(b).sum() < MIN_TRIALS_PER_CONDITION:
        return np.nan
    return _nanmean(a) - _nanmean(b)


# =============================================================================
# Agent A — Pupillometry / Arousal
# =============================================================================

def pupil_features(session: Session, clean: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    onsets = find_trial_onsets(session.events)
    n = clean.size
    load = session.trials["Load"]
    distractor = session.trials["Distractor"]

    per_trial: Dict[str, list] = {k: [] for k in ("baseline", "encoding", "delay", "distractor", "probe", "peak")}
    trial_load, trial_dist = [], []

    for k, onset in enumerate(onsets):
        sl_base = window_slice(onset, "baseline", n)
        if sl_base is None:
            continue
        base = clean[sl_base]
        base_mean = np.nanmean(base) if np.isfinite(base).any() else np.nan
        if not np.isfinite(base_mean):
            continue

        per_trial["baseline"].append(base_mean)
        for name in ("encoding", "delay", "distractor", "probe"):
            sl = window_slice(onset, name, n)
            seg = clean[sl] if sl is not None else np.array([])
            per_trial[name].append(_nanmean(seg) - base_mean if np.isfinite(seg).any() else np.nan)

        sl_probe = window_slice(onset, "probe", n)
        probe_seg = clean[sl_probe] if sl_probe is not None else np.array([])
        per_trial["peak"].append(
            float(np.nanmax(probe_seg)) - base_mean if np.isfinite(probe_seg).any() else np.nan
        )

        trial_load.append(load[k] if k < load.size else np.nan)
        trial_dist.append(distractor[k] if k < distractor.size else np.nan)

    trial_load = np.asarray(trial_load, dtype=np.float64)
    trial_dist = np.asarray(trial_dist, dtype=np.float64)
    probe = np.asarray(per_trial["probe"], dtype=np.float64)

    # sEBR — tần suất chớp mắt tự phát; giữ ở Agent A vì thuộc câu chuyện dopamine
    blinks = P.detect_blinks(session.diameter)
    minutes = session.diameter.size / P.SAMPLE_RATE_HZ / 60.0

    feats = {
        "pupil_tepr_probe": _nanmean(probe),
        "pupil_tepr_peak": _nanmean(per_trial["peak"]),
        "pupil_tepr_encoding": _nanmean(per_trial["encoding"]),
        "pupil_tepr_delay": _nanmean(per_trial["delay"]),
        "pupil_tepr_distractor": _nanmean(per_trial["distractor"]),
        "pupil_tonic_baseline": _nanmean(per_trial["baseline"]),
        "pupil_load_effect": _safe_diff(probe[trial_load == LOAD_HIGH], probe[trial_load == LOAD_LOW]),
        "pupil_distractor_effect": _safe_diff(
            probe[trial_dist == DIST_EMOTIONAL], probe[trial_dist == DIST_EMPTY]
        ),
        "pupil_blink_rate_min": len(blinks) / minutes if minutes > 0 else np.nan,
        "pupil_valid_rate": float(valid.mean()),
        # số trial thực sự đóng góp — Board/Critic cần để biết độ tin cậy của
        # từng phát hiện theo điều kiện (mỗi loại nhiễu chỉ có 40 trial)
        "n_trials_pupil": int(np.isfinite(probe).sum()),
        "n_trials_load_low": int(np.isfinite(probe[trial_load == LOAD_LOW]).sum()),
        "n_trials_load_high": int(np.isfinite(probe[trial_load == LOAD_HIGH]).sum()),
        "n_trials_dist_emotional": int(np.isfinite(probe[trial_dist == DIST_EMOTIONAL]).sum()),
        "n_trials_dist_none": int(np.isfinite(probe[trial_dist == DIST_EMPTY]).sum()),
    }
    return feats


# =============================================================================
# Agent B — Oculomotor / Gaze
# =============================================================================

def gaze_features(session: Session, pupil_valid: np.ndarray) -> Dict[str, float]:
    valid = G.valid_mask(session.gaze, pupil_valid)
    onsets = find_trial_onsets(session.events)
    n = session.gaze.shape[1]

    # Gốc toạ độ ước lượng theo từng phiên, không giả định tâm màn hình:
    # dữ liệu thực lệch hiệu chuẩn 150-270 px theo trục y.
    enc_slices = [sl for sl in (window_slice(o, "encoding", n) for o in onsets) if sl is not None]
    center = G.estimate_task_center(session.gaze, valid, enc_slices)

    off_grid_all = G.off_grid(session.gaze, center)
    dist_center = G.distance_to_center(session.gaze, center)
    cells = G.grid_cell(session.gaze, center)

    probe_sd, probe_off, enc_cells, enc_revisit, enc_path = [], [], [], [], []
    n_fix, fix_dur = [], []
    dist_off, dist_sd = [], []
    trial_dist = session.trials["Distractor"]
    dist_off_emotional, dist_off_none = [], []

    for k, onset in enumerate(onsets):
        sl_probe = window_slice(onset, "probe", n)
        if sl_probe is not None:
            m = valid[sl_probe]
            if m.sum() >= 300:  # ít nhất 300 ms dữ liệu tốt trong cửa sổ 1,5 s
                gx = session.gaze[0, sl_probe][m]
                gy = session.gaze[1, sl_probe][m]
                probe_sd.append(float(np.hypot(np.std(gx), np.std(gy))))
                probe_off.append(float(off_grid_all[sl_probe][m].mean()))
                fixations = G.detect_fixations(session.gaze, valid, sl_probe.start, sl_probe.stop)
                n_fix.append(len(fixations))
                fix_dur.extend(end - start for start, end in fixations)

        # Cửa sổ distractor: T2 cho thấy gaze là kênh nhạy với thuốc nhất, mà
        # "distractibility" thì phải lộ rõ nhất ở đúng lúc có nhiễu.
        sl_dist = window_slice(onset, "distractor", n)
        if sl_dist is not None:
            m = valid[sl_dist]
            if m.sum() >= 150:  # cửa sổ chỉ dài 500 ms
                gx = session.gaze[0, sl_dist][m]
                gy = session.gaze[1, sl_dist][m]
                off_rate = float(off_grid_all[sl_dist][m].mean())
                dist_off.append(off_rate)
                dist_sd.append(float(np.hypot(np.std(gx), np.std(gy))))
                code = trial_dist[k] if k < trial_dist.size else np.nan
                if code == 6:
                    dist_off_emotional.append(off_rate)
                elif code == 4:
                    dist_off_none.append(off_rate)

        # Cửa sổ distractor: T2 cho thấy gaze là kênh nhạy với thuốc nhất, mà
        # "distractibility" thì phải lộ rõ nhất đúng lúc có nhiễu xuất hiện.
        sl_dist = window_slice(onset, "distractor", n)
        if sl_dist is not None:
            m = valid[sl_dist]
            if m.sum() >= 150:  # cửa sổ chỉ dài 500 ms
                gx = session.gaze[0, sl_dist][m]
                gy = session.gaze[1, sl_dist][m]
                off_rate = float(off_grid_all[sl_dist][m].mean())
                dist_off.append(off_rate)
                dist_sd.append(float(np.hypot(np.std(gx), np.std(gy))))
                code = trial_dist[k] if k < trial_dist.size else np.nan
                if code == DIST_EMOTIONAL:
                    dist_off_emotional.append(off_rate)
                elif code == DIST_EMPTY:
                    dist_off_none.append(off_rate)

        sl_enc = window_slice(onset, "encoding", n)
        if sl_enc is not None:
            m = valid[sl_enc]
            if m.sum() >= 500:
                seq = cells[sl_enc][m]
                inside = seq[seq >= 0]
                if inside.size:
                    enc_cells.append(len(np.unique(inside)))
                    transitions = inside[np.r_[True, np.diff(inside) != 0]]
                    enc_revisit.append(
                        1.0 - len(np.unique(transitions)) / len(transitions) if len(transitions) else np.nan
                    )
                gx = session.gaze[0, sl_enc][m]
                gy = session.gaze[1, sl_enc][m]
                enc_path.append(float(np.nansum(np.hypot(np.diff(gx), np.diff(gy)))))

    speed = G.sample_speed(session.gaze, valid)
    n_valid_pairs = np.isfinite(speed).sum()
    saccade_rate = (
        float(np.nansum(speed > G.SACCADE_SPEED_PX_PER_MS) / (n_valid_pairs / 1000.0))
        if n_valid_pairs > 0
        else np.nan
    )

    return {
        "gaze_fix_stability_probe": _nanmean(probe_sd),
        "gaze_off_grid_probe": _nanmean(probe_off),
        "gaze_off_grid_rate": float(off_grid_all[valid].mean()) if valid.any() else np.nan,
        "gaze_dist_center_mean": float(dist_center[valid].mean()) if valid.any() else np.nan,
        "gaze_dist_center_sd": float(dist_center[valid].std()) if valid.any() else np.nan,
        "gaze_saccade_rate": saccade_rate,
        "gaze_n_fix_probe": _nanmean(n_fix),
        "gaze_fix_dur_probe": _nanmean(fix_dur),
        "gaze_cells_encoding": _nanmean(enc_cells),
        "gaze_revisit_encoding": _nanmean(enc_revisit),
        "gaze_scanpath_encoding": _nanmean(enc_path),
        "gaze_center_offset": float(np.hypot(center[0] - G.CENTER_X, center[1] - G.CENTER_Y)),
        "gaze_off_grid_distractor": _nanmean(dist_off),
        "gaze_fix_stability_distractor": _nanmean(dist_sd),
        "gaze_distractor_cost": _safe_diff(dist_off_emotional, dist_off_none),
    }


# =============================================================================
# Agent C — Behavioral / Executive
# =============================================================================

def _dprime(correct: np.ndarray, probe_present: np.ndarray) -> tuple[float, float]:
    """d' và criterion từ CorrResponse x Perform.

    CorrResponse cho biết chấm probe CÓ xuất hiện (1) hay không (2); ghép với
    Perform (đúng/sai) là tái dựng được câu trả lời thật của trẻ:
        present & correct   -> hit            present & incorrect -> miss
        absent  & correct   -> correct reject absent  & incorrect -> false alarm
    """
    present = probe_present == PROBE_PRESENT
    absent = probe_present == PROBE_ABSENT
    hit = np.nansum(present & (correct == 1))
    miss = np.nansum(present & (correct == 0))
    corr_rej = np.nansum(absent & (correct == 1))
    false_alarm = np.nansum(absent & (correct == 0))

    if (hit + miss) == 0 or (corr_rej + false_alarm) == 0:
        return np.nan, np.nan
    # hiệu chỉnh log-linear để tránh vô cực khi tỉ lệ chạm 0 hoặc 1
    hit_rate = (hit + 0.5) / (hit + miss + 1)
    fa_rate = (false_alarm + 0.5) / (false_alarm + corr_rej + 1)
    z_hit, z_fa = norm.ppf(hit_rate), norm.ppf(fa_rate)
    return float(z_hit - z_fa), float(-0.5 * (z_hit + z_fa))


def _slow_tail(rt: np.ndarray, perform: np.ndarray) -> tuple[float, float]:
    """Thay thế cho ex-Gaussian tau, vì RT trong bộ này BỊ CẮT CỤT.

    Cửa sổ probe chỉ dài 1500 ms nên mọi phản hồi chậm hơn thế không được ghi:
    RT lớn nhất đo được là 1497 / 1489 / 1344 ms ở ba phiên đầu, và độ lệch
    (skew) âm ở 2/3 phiên. Ex-Gaussian giả định đuôi phải mũ — với dữ liệu
    bị kiểm duyệt bên phải thì tau không ước lượng được, method-of-moments
    trả về 0 một cách vô nghĩa.

    Đuôi chậm ở nhiệm vụ này biểu hiện thành TRIAL KHÔNG TRẢ LỜI (omission),
    chứ không thành RT lớn. Hai đại lượng dưới đây nắm phần đó:
      - slow_rate : tỉ lệ trial trả lời rất chậm (>= 1200 ms)
      - lapse_rate: tỉ lệ trial rất chậm HOẶC không kịp trả lời — đuôi thật sự
    """
    answered = np.isfinite(rt)
    n_total = rt.size
    if n_total == 0:
        return np.nan, np.nan
    slow = float(np.sum(rt[answered] >= 1200) / n_total)
    lapse = float((np.sum(rt[answered] >= 1200) + np.sum(~np.isfinite(perform))) / n_total)
    return slow, lapse


def behavioral_features(session: Session) -> Dict[str, float]:
    perform = session.trials["Perform"]
    rtime = session.trials["Rtime"]
    load = session.trials["Load"]
    corr_response = session.trials["CorrResponse"]

    answered = np.isfinite(perform)
    rt_valid = rtime[np.isfinite(rtime)]

    dprime, criterion = _dprime(perform, corr_response)
    dp_low, _ = _dprime(perform[load == LOAD_LOW], corr_response[load == LOAD_LOW])
    dp_high, _ = _dprime(perform[load == LOAD_HIGH], corr_response[load == LOAD_HIGH])
    slow_rate, lapse_rate = _slow_tail(rtime, perform)

    acc_low = _nanmean(perform[load == LOAD_LOW])
    acc_high = _nanmean(perform[load == LOAD_HIGH])

    return {
        "behav_dprime": dprime,
        "behav_dprime_load_low": dp_low,
        "behav_dprime_load_high": dp_high,
        "behav_dprime_load_cost": dp_low - dp_high if np.isfinite(dp_low) and np.isfinite(dp_high) else np.nan,
        "behav_accuracy": _nanmean(perform),
        "behav_acc_load_cost": acc_low - acc_high if np.isfinite(acc_low) and np.isfinite(acc_high) else np.nan,
        "behav_omission_rate": float((~answered).mean()),
        "behav_rt_mean": float(np.mean(rt_valid)) if rt_valid.size else np.nan,
        "behav_rt_sd": float(np.std(rt_valid, ddof=1)) if rt_valid.size > 1 else np.nan,
        "behav_rt_cv": float(np.std(rt_valid, ddof=1) / np.mean(rt_valid)) if rt_valid.size > 1 else np.nan,
        "behav_slow_rate": slow_rate,
        "behav_lapse_rate": lapse_rate,
    }


# Đặc trưng cấp phiên ở trên đều là TRUNG BÌNH của 160 trial. Trung bình xoá
# mất đúng thứ tài liệu ADHD coi là dấu hiệu cốt lõi: sự không ổn định giữa các
# lần làm (intra-individual variability). Kofler và cộng sự (2013) tổng hợp 319
# nghiên cứu, thấy IIV tách nhóm mạnh hơn cả hiệu suất trung bình (g ~ 0,76).
#
# Bốn thống kê dưới đây đo "trẻ làm có ĐỀU không", bổ sung cho "làm TỐT đến đâu".
# Đo được là nhờ mỗi phiên có 160 trial — đủ để ước lượng phân bố.
IIV_EXCLUDE = {"pupil_valid_trial"}   # biến chất lượng ghi, không phải đặc điểm trẻ
MIN_TRIALS_FOR_IIV = 20


def iiv_features(session: Session) -> Dict[str, float]:
    """Độ tản mạn của từng đại lượng GIỮA CÁC TRIAL trong cùng một phiên."""
    rows = trial_rows(session)
    if not rows:
        return {}
    keys = [k for k in rows[0]
            if k.split("_")[0] in ("pupil", "gaze", "behav") and k not in IIV_EXCLUDE]
    out: Dict[str, float] = {}
    for key in keys:
        v = np.asarray([r[key] for r in rows], dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size < MIN_TRIALS_FOR_IIV:
            out.update({f"{key}_{k}": np.nan for k in ("sd", "cv", "skew", "iqr")})
            continue
        sd, mean = float(v.std()), float(v.mean())
        out[f"{key}_sd"] = sd
        out[f"{key}_cv"] = sd / abs(mean) if abs(mean) > 1e-9 else np.nan
        out[f"{key}_skew"] = float(skew(v))
        out[f"{key}_iqr"] = float(np.quantile(v, 0.75) - np.quantile(v, 0.25))
    return out


def extract_all(session: Session) -> Dict[str, float]:
    """Một hàng đặc trưng cho một phiên."""
    row: Dict[str, float] = {
        "subject": session.subject,
        "group": session.group,
        "age": session.age,
        "label": session.label if session.label is not None else np.nan,
    }
    # tiền xử lý đồng tử chạy một lần; mặt nạ chớp mắt dùng chung cho cả A và B
    clean, valid = P.preprocess(session.diameter)
    row.update(pupil_features(session, clean, valid))
    row.update(gaze_features(session, valid))
    row.update(behavioral_features(session))
    row.update(iiv_features(session))
    return row
