"""
Specialist agent — ba kênh bằng chứng.

Kiến trúc bên trong giữ nguyên từ MacDys (RandomForest + SHAP) để mọi khác biệt
kết quả quy được về trục phân rã agent, không lẫn với việc đổi model. Ba điều
siết lại cho n=50:
  1. RF giảm capacity (MacDys để độ sâu không giới hạn)
  2. SHAP trung bình qua các fold CV, kèm độ ổn định — SHAP từ một model duy
     nhất trên 50 mẫu là nhiễu
  3. TreeExplainer chạy trên RF GỐC; nếu bọc calibrator thì phải gỡ ra trước

Specialist CHỈ báo cáo quan sát. Không đề xuất can thiệp — đó là việc của Board.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import shap
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .schemas import AgentName, EvidenceItem, LocalizedFinding, SeqPhaseFinding, SpecialistReport

# n_jobs=1 cố ý — dữ liệu quá nhỏ, thread pool tốn hơn việc huấn luyện
RF_PARAMS = dict(
    n_estimators=300, max_depth=4, min_samples_leaf=5, max_features="sqrt",
    class_weight="balanced", random_state=42, n_jobs=1,
)

# Pipeline (27/10/2026; bản trước lưu ở outputs/_backup/code_before_latest_*.tar.gz). Toàn hệ tầng luật:
# seed 40–44 acc 0,804 -> 0,840, seed 60–62 0,793 -> 0,840 nhờ thêm Choi (outputs/exp_pupil_choi_sys).
#
# Gaze agent theo Papanikolaou et al. (2024): CHỈ 5 đặc trưng số mũ Lévy (gaze_levy_*, core/lit_features.py)
# với LogisticRegression như bài. scripts/exp_lit_methods.py: Gaze agent AUC 0,752 -> 0,817.
LEVY_PREFIX = "gaze_levy_"
# Hiệu chỉnh tuổi cho Gaze-Lévy: α ngang tăng theo tuổi (r=+0,32), γ giảm (r=−0,30), mà nhóm Ctrl lớn hơn ADHD
# ~1 tuổi -> Lévy chưa hiệu chỉnh đo lẫn tuổi. Hồi quy x ~ tuổi + nhãn trên TRAIN, trừ phần tuổi. Tuổi chỉ là
# biến hiệu chỉnh: không là bằng chứng, không có SHAP. scripts/exp_improve_acc.py: acc +0,015/+0,019.
AGE_COL = "age"
# THỬ NGHIỆM (mặc định tắt, không đổi benchmark): thêm chỉ số ánh nhìn "gốc" (vị trí / độ vững / quét, không lấy các
# dẫn xuất _sd/_cv/_skew/_iqr, không lấy cột QC) vào Gaze agent bên cạnh 5 số mũ Lévy. MASADHD_GAZE_EXTRA = "" | "base" |
# danh sách cột cách nhau dấu phẩy; MASADHD_GAZE_EXTRA_K = k > 0 -> chỉ giữ k chỉ số thêm có F (ANOVA) cao nhất trên
# TRAIN (5 cột Lévy luôn giữ). scripts/exp_gaze_extra.py
GAZE_EXTRA = os.environ.get("MASADHD_GAZE_EXTRA", "")
GAZE_EXTRA_K = int(os.environ.get("MASADHD_GAZE_EXTRA_K", "0"))
GAZE_DERIVED = ("_sd", "_cv", "_skew", "_iqr")
# Behavioral giữ k đặc trưng ANOVA tốt nhất, chọn trên TRAIN. Cùng hiệu chỉnh tuổi Gaze: acc +0,021 / +0,025
# trên seed 40-59 / 60-79.
BEHAV_TOPK = 10
# PIPELINE 1b (11/11/2026): Pupillometry chỉ dùng điểm mạng chuỗi Choi, bỏ trung bình với RF. Căn cứ
# pipelines/pipeline1_validation/pupil_rf_vs_choi.py (cùng fold, 8 seed): hệ chỉ Choi 0,920 vs RF + Choi 0,917,
# hiệu −0,004 [−0,029; 0,020]; SHAP RF chỉ ổn định ~30 % ca. RF vẫn được fit để giữ bằng chứng mô tả (tạm thời),
# KHÔNG còn góp vào điểm nguy cơ / phân vị / nhãn. Thiếu điểm Choi -> quay về RF và cảnh báo như cũ.
PUPIL_CHOI_ONLY = True
# Pupillometry + mạng chuỗi đồng tử của Choi et al. (2023) (core/pupil_seq.py): risk = trung bình xác suất RF và
# Choi. scripts/exp_paper_pupil.py: AUC riêng kênh 0,781 -> 0,893, thắng 7/7 seed (40-43, 60-62). Mạng cần GPU nên
# điểm được tính sẵn theo TẬP TRẺ TRAIN (scripts/choi_jobs.py) và tra lại ở đây: trẻ ngoài tập train nhận điểm
# out-of-fold. Thiếu job cho một tập train thì agent chỉ dùng RF và cảnh báo. SHAP / bằng chứng vẫn từ RF.
PUPIL_SEQ = os.environ.get("MASADHD_PUPIL_SEQ", str(Path(__file__).resolve().parent.parent / "outputs" / "choi_jobs"))
# Giải thích phần điểm Choi theo PHA của trial (core/pupil_explain.py): Shapley chính xác trên 6 pha, mốc = trial Ctrl
# thật của tập train. Tính sẵn trên Kaggle cho model ngoài của từng bucket (scripts/choi_explain_jobs.py) và đánh giá ở
# scripts/choi_explain_eval.py -> eval_per_child.csv (Φ từng pha, cổng ổn định, chiều tín hiệu). Mới có cho seed 40;
# thiếu thì phần Choi vẫn ghi "không quy được về đặc trưng" như trước. Không đổi điểm hay nhãn.
SEQ_EXPLAIN = os.environ.get("MASADHD_SEQ_EXPLAIN", str(Path(__file__).resolve().parent.parent / "outputs"
                                                        / "choi_explain_v6" / "eval_per_child.csv"))
SEQ_PHASES = ["encoding", "delay", "distractor", "wait", "probe", "feedback"]
SEQ_PHASE_TEXT = {"encoding": "while memorising the dots", "delay": "in the short pause after the dots",
                  "distractor": "while the distracting picture is shown", "wait": "just before the test dot",
                  "probe": "while recalling the answer", "feedback": "after answering"}
SEQ_MIN_SHARE, SEQ_MAX_PHASES = 0.2, 2      # chỉ nêu pha chiếm ≥ 20 % Σ|Φ|, tối đa 2 pha
# tín hiệu thật của từng pha = chỉ số ĐÃ CÓ cùng cửa sổ (core/features.py, đã trừ mức nghỉ, trung bình qua lượt) để một
# đại lượng chỉ có một con số trong báo cáo; hai pha chưa có chỉ số (chờ trước chấm thử, sau khi trả lời) lấy từ
# data/processed/pupil_phase_signal.csv (scripts/choi_phase_signal.py)
SEQ_SIGNAL_FEATURE = {"encoding": "pupil_tepr_encoding", "delay": "pupil_tepr_delay",
                      "distractor": "pupil_tepr_distractor", "probe": "pupil_tepr_probe",
                      "wait": "choiphase_wait", "feedback": "choiphase_feedback"}
# Lý do theo HÌNH DẠNG (outputs/choi_explain_v6/shape): chỉ những pha mà đặc trưng vừa tương quan ổn định với Φ (trong và
# giữa trẻ) vừa được can thiệp xác nhận (sửa riêng đặc trưng, giữ mức trung bình -> điểm của mạng đổi đúng chiều).
# probe giải thích được bằng mức; delay chưa có đặc trưng nào. Giá trị tính trên đầu vào z của mạng
# (data/processed/pupil_phase_shape.csv, scripts/choi_phase_shape.py); chiều = dấu đặc trưng -> Φ.
SEQ_SHAPE = os.environ.get("MASADHD_SEQ_SHAPE", str(Path(__file__).resolve().parent.parent / "data" / "processed"
                                                    / "pupil_phase_shape.csv"))
SEQ_SHAPE_FEATURE = {"encoding": ("wiggle", +1), "wait": ("rise", +1), "feedback": ("rise", +1)}
SEQ_SHAPE_MIN_RANK = 0.6     # trẻ phải vượt ≥ 60 % trẻ Ctrl tham chiếu theo chiều đó mới nêu là lý do
SEQ_SHAPE_TEXT = {("wiggle", True): "the pupil trace had more small ups and downs here",
                  ("wiggle", False): "the pupil trace was steadier here",
                  ("rise", True): "the pupil kept widening through this part instead of levelling off",
                  ("rise", False): "the pupil levelled off or fell back more through this part"}


def seq_direction(p: SeqPhaseFinding) -> str:
    return f"pushing the score toward ADHD {'more' if p.raises_risk else 'less'} than in control children"


def seq_reason(p: SeqPhaseFinding, level_consistent: Optional[bool] = None) -> str:
    """Vì sao mạng dựa vào pha này: mức trung bình khớp chiều -> nói vậy; không thì hình dạng đã xác nhận (nếu khớp);
    không thì nói thẳng là chưa rõ. Đây là điều KHỚP với hành vi của mạng, không phải nguyên nhân sinh lý."""
    if p.signal_consistent if level_consistent is None else level_consistent:
        return "the average pupil level here points the same way"
    if p.shape_explains:
        return f"the curve shape fits: {SEQ_SHAPE_TEXT[(p.shape_feature, p.shape_higher)]} ({p.shape_rank})"
    return "neither the average pupil level nor the curve shapes checked show why"

AGENTS: Dict[AgentName, str] = {
    "Pupillometry": "pupil_",
    "Oculomotor": "gaze_",
    "Behavioral": "behav_",
}

EVIDENCE_TYPE = {
    "Pupillometry": "pupillometry",
    "Oculomotor": "oculomotor",
    "Behavioral": "accuracy",
}

# biến đo chất lượng ghi, không phải đặc điểm của trẻ
QC_COLS = {"pupil_valid_rate", "gaze_center_offset"}

FEATURE_NOTES = {
    "pupil_tepr_probe": "đáp ứng đồng tử theo sự kiện ở cửa sổ probe (đã trừ baseline)",
    "pupil_tonic_baseline": "đường kính đồng tử nền — chỉ dấu arousal tonic",
    "pupil_load_effect": "mức giãn thêm của đồng tử khi tải nhớ tăng",
    "pupil_distractor_effect": "phản ứng đồng tử với nhiễu cảm xúc so với không nhiễu",
    "pupil_blink_rate_min": "tần suất chớp mắt tự phát",
    "gaze_fix_stability_probe": "độ phân tán gaze khi định thị lúc probe",
    "gaze_off_grid_probe": "tỉ lệ gaze rời khỏi lưới nhiệm vụ lúc probe",
    "gaze_off_grid_distractor": "tỉ lệ gaze rời lưới đúng lúc có nhiễu",
    "gaze_distractor_cost": "mức rời lưới thêm khi nhiễu là ảnh cảm xúc",
    "gaze_saccade_rate": "tần suất saccade",
    "behav_dprime": "độ nhạy trí nhớ làm việc theo lý thuyết phát hiện tín hiệu",
    "behav_rt_cv": "biến thiên nội cá thể của thời gian phản ứng",
    "behav_omission_rate": "tỉ lệ trial không kịp trả lời",
    "behav_lapse_rate": "tỉ lệ trial rất chậm hoặc không trả lời",
}


# Mô tả đặc trưng gửi cho LLM (tiếng Anh). FEATURE_NOTES tiếng Việt vẫn dùng cho giao diện báo cáo.
FEATURE_NOTES_EN = {
    "pupil_tepr_probe": "task-evoked pupil response at the probe (baseline-corrected)",
    "pupil_tonic_baseline": "baseline pupil diameter — tonic arousal marker",
    "pupil_load_effect": "additional pupil dilation under higher memory load",
    "pupil_distractor_effect": "pupil response to emotional versus no distractor",
    "pupil_blink_rate_min": "spontaneous blink rate",
    "gaze_fix_stability_probe": "gaze dispersion during fixation at the probe",
    "gaze_off_grid_probe": "proportion of gaze off the task grid at the probe",
    "gaze_off_grid_distractor": "proportion of gaze off the task grid during distractors",
    "gaze_distractor_cost": "extra off-grid gaze when the distractor is emotional",
    "gaze_saccade_rate": "saccade rate",
    "behav_dprime": "working-memory sensitivity (signal detection d')",
    "behav_rt_cv": "trial-to-trial reaction-time variability",
    "behav_omission_rate": "rate of missed responses",
    "behav_lapse_rate": "rate of very slow or missed trials",
    # Lévy flight (Papanikolaou et al. 2024): α nhỏ = bước nhảy ánh nhìn đuôi nặng, hay nhảy xa
    "gaze_levy_alpha_pdf": "Lévy exponent α of gaze step lengths (tail of step PDF); lower α = more long jumps",
    "gaze_levy_alpha_pdf_x": "Lévy exponent α of horizontal gaze steps; lower α = more long horizontal jumps",
    "gaze_levy_alpha_pdf_y": "Lévy exponent α of vertical gaze steps; lower α = more long vertical jumps",
    "gaze_levy_alpha_dfa": "Lévy exponent α estimated from detrended fluctuation analysis of the gaze path",
    "gaze_levy_gamma_msd": "diffusion exponent γ of gaze (mean-squared displacement); higher γ = gaze spreads faster",
}
# WISC-III (dataset Rojas-Líbano 2019) đưa vào Behavioral agent với tiền tố behav_wisc_
FEATURE_NOTES_EN.update({
    f"behav_wisc_{k}": f"WISC-III {v} score" for k, v in {
        "Information": "Information subtest", "Similarities": "Similarities subtest",
        "Arithmetic": "Arithmetic subtest", "Vocabulary": "Vocabulary subtest",
        "Comprehension": "Comprehension subtest", "Digit_span": "Digit Span subtest (working memory)",
        "Verbal_score": "verbal raw sum", "Verbal_IQ": "Verbal IQ",
        "Picture_completion": "Picture Completion subtest", "Picturearrangement": "Picture Arrangement subtest",
        "Block_design": "Block Design subtest", "Object_assembly": "Object Assembly subtest",
        "Cues": "Coding subtest", "Mazes": "Mazes subtest", "Symbol_search": "Symbol Search subtest",
        "Performance_score": "performance raw sum", "Performance_IQ": "Performance IQ",
        "Verbal_comprehension": "Verbal Comprehension index", "Perceptual_organization": "Perceptual Organization index",
        "Processing_speed": "Processing Speed index",
        "Freedom_from_distractibility": "Freedom from Distractibility index",
        "Full_Scale_IQ": "Full-Scale IQ"}.items()})


def feature_columns(df: pd.DataFrame, agent: AgentName, drop_qc: bool = True) -> List[str]:
    prefix = AGENTS[agent]
    cols = [c for c in df.columns if c.startswith(prefix)]
    if agent == "Oculomotor":
        levy = [c for c in cols if c.startswith(LEVY_PREFIX)]
        assert levy, "file đặc trưng không có cột gaze_levy_* (scripts/build_features_v2.py)"
        extra = []
        if GAZE_EXTRA == "base":
            extra = [c for c in cols if not c.startswith(LEVY_PREFIX) and c not in QC_COLS
                     and not c.endswith(GAZE_DERIVED)]
        elif GAZE_EXTRA:
            extra = [c for c in GAZE_EXTRA.split(",") if c in df.columns]
        # cột tuổi đặt CUỐI để AgeAdjust tiêu thụ rồi bỏ; mặc định mọi mảng SHAP / bằng chứng chỉ có 5 cột Lévy
        return levy + extra + [AGE_COL]
    return [c for c in cols if c not in QC_COLS] if drop_qc else cols


_INPUT_CACHE: Dict[tuple, List[str]] = {}


def model_input_columns(df: pd.DataFrame, agent: AgentName) -> List[str]:
    """Các cột mô hình của agent THẬT SỰ dùng khi fit trên `df` (tập train): bỏ cột tuổi (chỉ để hiệu chỉnh) và, nếu
    pipeline có bước chọn cột (Behavioral top-k ANOVA), chỉ giữ các cột được chọn. Khớp scripts/model_inputs.py."""
    key = (agent, tuple(df.index))
    if key not in _INPUT_CACHE:
        cols = feature_columns(df, agent)
        used = cols[:-1] if agent == "Oculomotor" else cols
        model = make_model(agent)
        if "sel" in model.named_steps:
            lab = df["label"].to_numpy(dtype=float)
            ok = np.isfinite(lab)
            model.fit(df.loc[ok, cols].to_numpy(dtype=float), lab[ok].astype(int))
            used = [used[j] for j in model.named_steps["sel"].keep_]
        _INPUT_CACHE[key] = list(used)
    return _INPUT_CACHE[key]


class AgeAdjust(BaseEstimator, TransformerMixin):
    """Cột cuối là tuổi. Hồi quy từng đặc trưng x ~ tuổi + nhãn trên dữ liệu fit (tách hiệu ứng nhóm khỏi tuổi),
    rồi trừ phần do tuổi và bỏ cột tuổi."""

    def fit(self, X, y):
        A, Xf = X[:, -1:], X[:, :-1]
        D = np.column_stack([A, y])
        self.b_ = np.array([LinearRegression().fit(D, Xf[:, j]).coef_[0] for j in range(Xf.shape[1])])
        self.a0_ = float(np.mean(A))
        return self

    def transform(self, X):
        return X[:, :-1] - (X[:, -1:] - self.a0_) * self.b_


class TopK(BaseEstimator, TransformerMixin):
    """Giữ k cột có F (ANOVA) cao nhất trên dữ liệu fit."""

    def __init__(self, k: int = 10):
        self.k = k

    def fit(self, X, y):
        f, _ = f_classif(X, y)
        self.keep_ = np.sort(np.argsort(-np.nan_to_num(f))[:self.k])
        self.n_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X[:, self.keep_]


class KeepFirstTopK(TopK):
    """Giữ nguyên n cột đầu (Lévy), chọn k cột còn lại có F (ANOVA) cao nhất trên dữ liệu fit."""

    def __init__(self, n_first: int = 5, k: int = 3):
        self.n_first, self.k = n_first, k

    def fit(self, X, y):
        f, _ = f_classif(X[:, self.n_first:], y)
        rest = self.n_first + np.argsort(-np.nan_to_num(f))[:self.k]
        self.keep_ = np.concatenate([np.arange(self.n_first), np.sort(rest)])
        self.n_in_ = X.shape[1]
        return self


def make_model(agent: Optional[AgentName] = None) -> Pipeline:
    gaze = agent == "Oculomotor"
    clf = (LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", random_state=42)
           if gaze else RandomForestClassifier(**RF_PARAMS))
    steps = [("impute", SimpleImputer(strategy="median"))]
    if gaze:
        steps.append(("age", AgeAdjust()))
    steps.append(("scale", StandardScaler()))
    if agent == "Behavioral":
        steps.append(("sel", TopK(BEHAV_TOPK)))
    if gaze and GAZE_EXTRA and GAZE_EXTRA_K > 0:
        steps.append(("sel", KeepFirstTopK(5, GAZE_EXTRA_K)))
    steps.append(("clf", clf))
    return Pipeline(steps)


@dataclass
class FittedAgent:
    """Một specialist đã huấn luyện, kèm SHAP đã tổng hợp qua nhiều fold."""

    name: AgentName
    columns: List[str]
    model: Pipeline
    shap_mean: np.ndarray      # (n_features,) đóng góp trung bình có dấu
    shap_std: np.ndarray       # (n_features,) độ biến thiên giữa các fold
    ref_scores: np.ndarray     # điểm nguy cơ của NHÓM THAM CHIẾU, đã sắp xếp
    adhd_auc: Dict[str, float] = field(default_factory=dict)   # AUC ADHD vs Ctrl trên tập train
    X_train: Optional[np.ndarray] = None      # tập train đã impute + chuẩn hoá (cho tìm trẻ giống nhất)
    y_train: Optional[np.ndarray] = None
    dir_stability: Dict[str, float] = field(default_factory=dict)  # tỉ lệ fold nội bộ giữ cùng chiều ADHD
    seq_scores: Optional[pd.Series] = None    # điểm Choi theo subject, của mạng train trên đúng tập train này
    seq_job: Optional[str] = None             # mã job Choi của tập train này (tra giải thích theo pha)

    def percentile(self, risk: float) -> float:
        """Vị trí của điểm này trong phân bố điểm của nhóm tham chiếu.

        Ba kênh có thang xác suất rất khác nhau — Oculomotor hiếm khi vượt 0,6
        trong khi Behavioral trải rộng gần hết [0,1]. Lấy trung bình trực tiếp
        ba xác suất đó là cộng ba thước đo khác đơn vị. Phân vị đưa cả ba về
        cùng một thang trước khi Board hợp nhất.

        Nhóm tham chiếu là tập huấn luyện, lưu kèm model — nên chạy được cho
        từng ca đơn lẻ, không cần cả một mẻ trẻ để so.
        """
        if self.ref_scores.size == 0:
            return float(risk)
        return float(np.searchsorted(self.ref_scores, risk, side="right") / self.ref_scores.size)

    def stability(self, j: int) -> float:
        """1 = ổn định qua các fold, 0 = ngẫu nhiên. Board chỉ nên tin bằng chứng ổn định."""
        if self.shap_std[j] <= 0:
            return 1.0
        return float(np.clip(abs(self.shap_mean[j]) / (abs(self.shap_mean[j]) + self.shap_std[j]), 0.0, 1.0))


def _seq_job_id(subjects) -> str:
    # trùng scripts/choi_jobs.job_id
    return hashlib.sha1(",".join(map(str, sorted(int(s) for s in subjects))).encode()).hexdigest()[:12]


def seq_scores(train_subjects) -> Optional[pd.Series]:
    """Điểm Choi (subject -> xác suất ADHD) của mạng huấn luyện trên đúng `train_subjects`, None nếu chưa có."""
    path = Path(PUPIL_SEQ) / "scores" / f"{_seq_job_id(train_subjects)}.csv"
    return pd.read_csv(path, index_col="subject").score if path.exists() else None


@lru_cache(maxsize=1)
def _seq_explain_table() -> Optional[pd.DataFrame]:
    return pd.read_csv(SEQ_EXPLAIN).set_index(["job", "subject"]) if SEQ_EXPLAIN and Path(SEQ_EXPLAIN).exists() else None


@lru_cache(maxsize=1)
def _seq_shape_table() -> Optional[pd.DataFrame]:
    return pd.read_csv(SEQ_SHAPE, index_col="subject") if SEQ_SHAPE and Path(SEQ_SHAPE).exists() else None


@lru_cache(maxsize=1)
def _seq_jobs() -> dict:
    path = Path(PUPIL_SEQ) / "jobs.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _shape_finding(job: str, subject: int, phase: str, raises: bool, groups: pd.Series) -> dict:
    """Hình dạng đường cong của trẻ ở pha này so với trẻ Ctrl của tập train (cùng đầu vào z mà mạng thấy)."""
    tab = _seq_shape_table()
    if phase not in SEQ_SHAPE_FEATURE or tab is None or subject not in tab.index:
        return {}
    feat, sign = SEQ_SHAPE_FEATURE[phase]
    col = f"{phase}__{feat}"
    ref_ids = [s for s in _seq_jobs().get(job, {}).get("train", []) if groups.get(s) == "Ctrl" and s in tab.index]
    ref = tab.loc[ref_ids, col].dropna().to_numpy()
    v = tab.loc[subject, col]
    if len(ref) < 5 or not np.isfinite(v):
        return {}
    med = np.median(ref)
    higher = bool(v > med)
    k = int((ref < v).sum() if higher else (ref > v).sum())
    halves = [tab.loc[subject, f"{col}__h{h}"] - med for h in (0, 1)]
    stable = all(np.isfinite(x) and (x > 0) == higher for x in halves)
    toward = (1 if higher else -1) * sign > 0             # hình dạng này đẩy mạng về phía ADHD
    return {"shape_feature": feat, "shape_higher": higher,
            "shape_rank": f"{'higher' if higher else 'lower'} than {k} of {len(ref)} control children",
            "shape_explains": bool(toward == raises and stable and k >= SEQ_SHAPE_MIN_RANK * len(ref))}


def seq_phase_findings(job: Optional[str], subject) -> tuple[Optional[bool], List[SeqPhaseFinding]]:
    """(đạt cổng?, các pha mạng Choi dựa vào) cho trẻ `subject` dưới model của `job`; (None, []) nếu chưa tính.

    Chiều (raises_risk) so với trẻ Ctrl mạng CHƯA thấy: Φ − trung vị Φ của các trẻ Ctrl khác trong bảng (mốc Shapley là
    trial Ctrl mạng đã học nên Φ > 0 ở 64–77 % trẻ Ctrl — dấu Φ tuyệt đối không có nghĩa "giống ADHD hơn trẻ bình thường").
    """
    tab = _seq_explain_table()
    if job is None or tab is None or (job, int(subject)) not in tab.index:
        return None, []
    r = tab.loc[(job, int(subject))]
    if not bool(r.gate):
        return False, []
    phi = np.array([r[f"phi_{p}"] for p in SEQ_PHASES])
    others = tab[(tab.group == "Ctrl") & (tab.index.get_level_values("subject") != int(subject))]
    phi_c = phi - np.array([others[f"phi_{p}"].median() for p in SEQ_PHASES])
    share = np.abs(phi) / (np.abs(phi).sum() + 1e-12)
    groups = tab.reset_index().groupby("subject").group.first()
    out = []
    for k in np.argsort(-share)[:SEQ_MAX_PHASES]:
        if share[k] < SEQ_MIN_SHARE:
            continue
        p = SEQ_PHASES[k]
        toward_adhd = bool(r[f"e2_{p}"]) == bool(phi[k] > 0)    # e2 tính theo dấu Φ tuyệt đối -> lấy lại chiều tín hiệu
        raises = bool(phi_c[k] > 0)
        out.append(SeqPhaseFinding(phase=p, share=round(float(share[k]), 4), raises_risk=raises,
                                   signal_feature=SEQ_SIGNAL_FEATURE[p], signal_consistent=toward_adhd == raises,
                                   **_shape_finding(job, int(subject), p, raises, groups)))
    return True, out


def fit_agent(df: pd.DataFrame, y: np.ndarray, agent: AgentName,
              folds: Optional[Sequence[np.ndarray]] = None) -> FittedAgent:
    """Huấn luyện một agent và tổng hợp SHAP qua các fold.

    `folds` là danh sách các mảng chỉ số train. Nếu None thì chỉ fit một lần
    (SHAP khi đó không có ước lượng độ ổn định).
    """
    cols = feature_columns(df, agent)
    X = df[cols].to_numpy(dtype=float)

    all_idx = np.arange(len(X))
    subjects = df.subject.to_numpy()
    seq = {}
    if PUPIL_SEQ and agent == "Pupillometry":
        seq = {"full": seq_scores(subjects), **{i: seq_scores(subjects[t]) for i, t in enumerate(folds or [])}}
        if any(v is None for v in seq.values()):
            warnings.warn(f"thiếu điểm Choi cho tập train này ({PUPIL_SEQ}, scripts/choi_jobs.py make) "
                          "-> Pupillometry chỉ dùng RF", stacklevel=2)
            seq = {}
    per_fold, oof, seen = [], np.full(len(X), np.nan), np.zeros(len(X), dtype=bool)
    for train_idx in folds or []:
        model = make_model(agent)
        model.fit(X[train_idx], y[train_idx])
        per_fold.append(_shap_contributions(model, X))
        # phần bù của fold train là phần giữ ngoài — dùng làm NHÓM THAM CHIẾU
        held = np.setdiff1d(all_idx, np.asarray(train_idx))
        oof[held] = model.predict_proba(X[held])[:, 1]
        if seq:
            i = len(per_fold) - 1
            s_ = seq[i].loc[subjects[held]].to_numpy()
            oof[held] = s_ if PUPIL_CHOI_ONLY else (oof[held] + s_) / 2
        seen[held] = True

    model = make_model(agent)
    model.fit(X, y)
    if not per_fold:
        per_fold = [_shap_contributions(model, X)]

    stacked = np.stack(per_fold)  # (n_folds, n_samples, n_features)
    shap_mean = stacked.mean(axis=(0, 1))
    shap_std = stacked.mean(axis=1).std(axis=0)

    # Nhóm tham chiếu phải gồm điểm OUT-OF-FOLD. Xác suất in-sample của RF cực
    # đoan hơn hẳn (cây nhớ mẫu đã học), nên nếu lấy in-sample thì thang phân vị
    # của nhóm tham chiếu lệch hẳn so với thang của một trẻ mới.
    ref = np.sort(oof[seen]) if seen.any() else np.sort(model.predict_proba(X)[:, 1])
    loc = [m for m, *_ in localized_specs(agent) if m in df.columns]
    all_cols = list(dict.fromkeys(cols + loc))
    auc = adhd_auc_table(df, np.asarray(y), all_cols)
    # chiều ADHD có giữ nguyên trên từng fold nội bộ không (chỉ dùng tập train, không rò rỉ)
    stab = {}
    if folds:
        per = [adhd_auc_table(df.iloc[np.asarray(t)], np.asarray(y)[np.asarray(t)], all_cols) for t in folds]
        for c, a_full in auc.items():
            signs = [np.sign(p_[c] - 0.5) for p_ in per if c in p_]
            stab[c] = float(np.mean([sg == np.sign(a_full - 0.5) for sg in signs])) if signs else float("nan")
    return FittedAgent(agent, cols, model, shap_mean, shap_std, ref, auc,
                       X_train=model[:-1].transform(X), y_train=np.asarray(y), dir_stability=stab,
                       seq_scores=seq.get("full"), seq_job=_seq_job_id(subjects) if seq else None)


def _shap_contributions(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """SHAP cho lớp dương. Chạy trên RF GỐC, sau các bước tiền xử lý của pipeline."""
    rf = model.named_steps["clf"]
    X_t = model[:-1].transform(X)      # mọi bước trước bộ phân lớp (impute, hiệu chỉnh tuổi, chuẩn hoá, chọn cột)
    sel = model.named_steps.get("sel")
    if sel is not None:
        # SHAP tính trên k cột được chọn rồi trải lại đúng vị trí; cột không được chọn đóng góp 0
        full = np.zeros((X_t.shape[0], sel.n_in_))
        full[:, sel.keep_] = _shap_core(rf, X_t)
        return full
    return _shap_core(rf, X_t)


def _shap_core(rf, X_t: np.ndarray) -> np.ndarray:
    if isinstance(rf, LogisticRegression):
        # SHAP của mô hình tuyến tính (đặc trưng độc lập): coef_j · (x_j − E[x_j]); sau StandardScaler fit trên
        # train thì E[x_j] = 0. Đơn vị đó là log-odds (~±1), còn TreeExplainer của RF ở thang xác suất (~±0,07) —
        # Board sẽ đọc nhầm Gaze mạnh gấp ~10 lần. Quy về thang xác suất bằng đạo hàm sigmoid p(1−p) tại điểm dự đoán.
        p = rf.predict_proba(X_t)[:, 1]
        return X_t * rf.coef_[0] * (p * (1 - p))[:, None]
    values = shap.TreeExplainer(rf).shap_values(X_t)
    if isinstance(values, list):          # API cũ: một mảng mỗi lớp
        return np.asarray(values[1])
    values = np.asarray(values)
    if values.ndim == 3:                  # API mới: (n, features, classes)
        return values[:, :, 1]
    return values


def _severity(magnitude: float) -> str:
    if magnitude >= 0.8:
        return "high"
    if magnitude >= 0.4:
        return "medium"
    return "low"


# Cách chuẩn hoá z của phát hiện định vị (trường `contrast`, Board trích thành "z=...").
#   "rank"   (mặc định) vị trí của trẻ trong nhóm Ctrl tham chiếu, đổi sang thang z:
#            z = Φ⁻¹((#ref < x + 0,5·#ref = x + 0,5) / (n + 1))  — normal score kiểu Blom (1958)
#   "meansd" (x - mean) / SD — hành vi cũ, giữ để tái lập kết quả trước đây
#   "robust" (x - median) / (1,4826·MAD) — đã thử, KHÔNG dùng (xem dưới)
#
# Vì sao đổi: nhóm tham chiếu là Ctrl của fold TRAIN, chỉ ~18 trẻ. Khi bucket test lấy đi vài
# Ctrl ở đuôi cao, SD của nhóm còn lại tụt mạnh và z bị thổi phồng — trẻ 43, seed 40:
# gaze_off_grid_distractor z = +5,40 theo 18 Ctrl train nhưng +1,62 theo cả 22 Ctrl; Board chép
# nguyên số đó. Đo trên 1332 cặp (trẻ x đặc trưng), seed 40-42 (scripts/exp_robust_z.py),
# |z_train - z_22Ctrl| lớn nhất: meansd 6,49 · robust 11,49 · log+meansd 2,75 · rank 0,92;
# số ca "phóng đại" (≥ 1 đơn vị và ≥ 1,5 lần): 18 · 20 · 20 · 0; AUC ADHD/Ctrl 0,697 · 0,698 ·
# 0,695 · 0,693. MAD tệ hơn SD vì phân bố gaze lệch phải: MAD chỉ nhìn phần lõi dồn gần 0, bỏ qua
# đuôi vốn là biến thiên BÌNH THƯỜNG của Ctrl, nên Ctrl ở đuôi bị đẩy thành "cực đoan". Rank bị
# chặn theo cỡ nhóm (18 Ctrl -> |z| ≤ 1,94 = "cao hơn cả 18 trẻ") — đúng mức mạnh nhất mà 18 trẻ
# tham chiếu chứng minh được.
Z_NORM = os.environ.get("MASADHD_Z_NORM", "rank")

# Chiều ADHD của từng đặc trưng, học từ FOLD TRAIN: ở trẻ train, ADHD thường cao hơn hay thấp hơn Ctrl
# (AUC ADHD vs Ctrl). z chỉ nói trẻ lệch cao / thấp so với Ctrl, không nói lệch đó có GIỐNG ADHD không —
# Board phải tự đoán và hay đoán ngược (scripts/exp_reasoning_direction.py). Bật: MASADHD_ADHD_DIRECTION=1.
ADHD_DIRECTION = os.environ.get("MASADHD_ADHD_DIRECTION", "0") == "1"
ADHD_DIR_MIN_AUC = 0.1   # |AUC − 0,5| dưới ngưỡng này: không có chiều ADHD đáng tin
ADHD_DIR_MIN_Z = 0.5     # |z| dưới ngưỡng này: trẻ trong dải bình thường, không chỉ về phía nào


def adhd_auc_table(df: pd.DataFrame, y: np.ndarray, cols) -> Dict[str, float]:
    """AUC ADHD vs Ctrl của từng cột trên đúng tập đưa vào (fold train). > 0,5 = ADHD thường cao hơn."""
    from sklearn.metrics import roc_auc_score
    out = {}
    for c in cols:
        v = df[c].to_numpy(dtype=float)
        ok = np.isfinite(v)
        if ok.sum() > 4 and len(set(y[ok])) == 2 and np.unique(v[ok]).size > 1:
            out[c] = float(roc_auc_score(y[ok], v[ok]))
    return out


def adhd_pattern(auc: Optional[float], z: float) -> dict:
    """Ba trường gắn vào evidence: chiều ADHD, AUC, và độ lệch CỦA TRẺ NÀY chỉ về nguy cơ nào."""
    if not ADHD_DIRECTION or auc is None:
        return {}
    direction = "unclear" if abs(auc - 0.5) < ADHD_DIR_MIN_AUC else ("higher" if auc > 0.5 else "lower")
    if direction == "unclear" or not np.isfinite(z) or abs(z) < ADHD_DIR_MIN_Z:
        points = "unclear"
    else:
        points = "higher_risk" if (z > 0) == (direction == "higher") else "lower_risk"
    return {"adhd_direction": direction, "adhd_auc": round(auc, 3), "points_to": points}


def z_params(values, how: str = None):
    """(tâm, thang) cho meansd / robust. Thang = 0 nghĩa là không chuẩn hoá được."""
    v = pd.Series(values, dtype=float).dropna().to_numpy()
    if v.size == 0:
        return np.nan, 0.0
    if how == "meansd":
        return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    if mad == 0:   # hơn nửa nhóm cùng một giá trị -> độ lệch tuyệt đối trung bình
        mad = 1.2533 * float(np.mean(np.abs(v - med)))
    return med, mad


def z_of(value: float, ref, how: str = None) -> float:
    """z của `value` so với nhóm tham chiếu `ref`, theo Z_NORM (hoặc `how`). NaN nếu không tính được."""
    how = how or Z_NORM
    r = pd.Series(ref, dtype=float).dropna().to_numpy()
    if r.size < 2 or not np.isfinite(value):
        return float("nan")
    if how == "rank":
        p = (np.sum(r < value) + 0.5 * np.sum(r == value) + 0.5) / (r.size + 1)
        return float(norm.ppf(p))
    c, sc = z_params(r, how)
    return float((value - c) / sc) if sc else float("nan")


# Mỗi phát hiện định vị: (metric, điều kiện, giai đoạn, cột số trial,
#   chủ ngữ, câu khi trẻ CAO hơn nhóm chứng, câu khi trẻ THẤP hơn nhóm chứng).
# Bản cũ chỉ có MỘT câu mẫu cố định, luôn khẳng định bất thường bất kể z âm hay dương
# (vd. «đồng tử không giãn thêm khi tải nhớ tăng» cả khi z = +2) — 29% lỗi diễn giải của Board
# là chép lại câu đó. Nay câu được chọn theo dấu và độ lớn của z (xem deviation()).
LOCALIZED_SPECS = {
    "Pupillometry": [
        ("pupil_load_effect", "load_high", "probe", "n_trials_load_high", "mức giãn thêm của đồng tử khi tải nhớ tăng",
         "the pupil dilates MORE than controls under higher memory load",
         "the pupil dilates LESS than controls under higher memory load"),
        ("pupil_distractor_effect", "distractor_emotional", "distractor", "n_trials_dist_emotional",
         "pupil response to emotional distractors",
         "the pupil response to emotional distractors is LARGER than in controls",
         "the pupil response to emotional distractors is SMALLER than in controls"),
        ("pupil_tepr_probe", "overall", "probe", "n_trials_pupil", "task-evoked pupil response at retrieval",
         "the task-evoked pupil response at retrieval is LARGER than in controls",
         "the task-evoked pupil response at retrieval is SMALLER than in controls (blunted)"),
    ],
    "Oculomotor": [
        ("gaze_off_grid_distractor", "overall", "distractor", "n_trials_pupil", "proportion of gaze off the task grid during distractors",
         "gaze leaves the task area during distractors MORE than in controls",
         "gaze leaves the task area during distractors LESS than in controls"),
        ("gaze_fix_stability_probe", "overall", "probe", "n_trials_pupil", "gaze dispersion during fixation at retrieval",
         "gaze is MORE dispersed than in controls during fixation at retrieval (less stable fixation)",
         "gaze is LESS dispersed than in controls during fixation at retrieval (more stable fixation)"),
        ("gaze_distractor_cost", "distractor_emotional", "distractor", "n_trials_dist_emotional",
         "mức rời lưới thêm khi nhiễu là ảnh cảm xúc",
         "for this child, emotional distractors pull gaze off the task MORE than in controls",
         "for this child, emotional distractors pull gaze off the task LESS than in controls"),
    ],
    "Behavioral": [
        ("behav_dprime_load_high", "load_high", "whole_trial", "n_trials_load_high", "memory sensitivity (d') under high load",
         "memory sensitivity under high load is BETTER than in controls",
         "memory sensitivity under high load is WORSE than in controls"),
        ("behav_rt_cv", "overall", "whole_trial", "n_trials_pupil", "trial-to-trial reaction-time variability",
         "reaction time varies across trials MORE than in controls",
         "reaction time varies across trials LESS than in controls"),
        ("behav_lapse_rate", "overall", "whole_trial", "n_trials_pupil", "tỉ lệ trial rất chậm hoặc không trả lời",
         "the rate of very slow or missed trials is HIGHER than in controls",
         "the rate of very slow or missed trials is LOWER than in controls"),
    ],
}

# Chế độ MASADHD_GAZE=levy: Gaze agent chỉ nhìn đặc trưng Lévy, nên phát hiện định vị cũng phải là
# đặc trưng Lévy — tính trên trial MỘT chấm (load thấp), lúc lưới có chấm hiển thị (encoding).
LEVY_LOCALIZED = [
    ("gaze_levy_alpha_pdf_x", "load_low", "encoding", "n_trials_load_low", "Lévy exponent of horizontal gaze steps",
     "horizontal gaze steps have FEWER long jumps than in controls (higher Lévy α)",
     "horizontal gaze steps have MORE long jumps than in controls (lower Lévy α)"),
    ("gaze_levy_alpha_pdf", "load_low", "encoding", "n_trials_load_low", "Lévy exponent of gaze steps",
     "gaze steps have FEWER long jumps than in controls (higher Lévy α)",
     "gaze steps have MORE long jumps than in controls (lower Lévy α)"),
    ("gaze_levy_gamma_msd", "load_low", "encoding", "n_trials_load_low", "diffusion exponent of the gaze path",
     "gaze spreads over the screen FASTER than in controls (higher γ)",
     "gaze spreads over the screen SLOWER than in controls (lower γ)"),
]


def localized_specs(agent: AgentName) -> list:
    if agent == "Oculomotor":
        return LEVY_LOCALIZED
    return LOCALIZED_SPECS.get(agent, [])


# |z| dưới ngưỡng này = trong dải bình thường của nhóm chứng
NORMAL_BAND = 0.5


def deviation(z: float) -> str:
    if not np.isfinite(z):
        return "unknown"
    if abs(z) < NORMAL_BAND:
        return "within_normal"
    return "higher" if z > 0 else "lower"


def ctrl_rank(value: float, ref) -> Optional[str]:
    """Vị trí thật của trẻ trong nhóm tham chiếu, vd. 'cao hơn 12/18 trẻ Ctrl' — dễ đọc hơn z."""
    r = pd.Series(ref, dtype=float).dropna().to_numpy()
    if r.size == 0 or not np.isfinite(value):
        return None
    return f"higher than {int(np.sum(r < value))}/{r.size} control children"


LOCALIZED_METRICS = [m for items in LOCALIZED_SPECS.values() for m, *_ in items]


def _localized_findings(agent: AgentName, row: pd.Series, norms: pd.DataFrame,
                        adhd_auc: Optional[Dict[str, float]] = None) -> List[LocalizedFinding]:
    """Định vị khó khăn theo ĐIỀU KIỆN x GIAI ĐOẠN.

    Thay cho khối 'đơn vị văn bản khó' của MacDys, vốn không chuyển được: nhiệm vụ
    Sternberg không có từ, không có âm tiết. Độ lớn được chuẩn hoá theo nhóm chứng
    (z rank, xem Z_NORM) chứ không dùng bộ trọng số tuỳ ý 0,4/0,4/0,2 như MacDys.
    """
    findings: List[LocalizedFinding] = []
    for metric, condition, phase, n_col, subject, text_high, text_low in localized_specs(agent):
        if metric not in row or not np.isfinite(row.get(metric, np.nan)):
            continue
        z = z_of(row[metric], norms[metric])
        if not np.isfinite(z):
            continue
        n_trials = int(row.get(n_col, 0) or 0)
        if n_trials < 20:  # dưới ngưỡng thì không đủ tin để báo cáo
            continue
        dev = deviation(z)
        note = {"higher": text_high, "lower": text_low}.get(dev, f"{subject} is within the normal range of controls")
        findings.append(LocalizedFinding(
            condition=condition, phase=phase, locus=None, metric=metric,
            contrast=round(z, 3), n_trials=n_trials,
            severity=_severity(abs(z)), data_deviation=dev,
            ctrl_rank=ctrl_rank(row[metric], norms[metric]), note=note,
            **adhd_pattern((adhd_auc or {}).get(metric), z),
        ))
    findings.sort(key=lambda f: abs(f.contrast), reverse=True)
    return findings[:3]


def run_specialist(agent_fit: FittedAgent, row: pd.Series, norms: pd.DataFrame,
                   top_k: int = 3) -> SpecialistReport:
    X = row[agent_fit.columns].to_numpy(dtype=float).reshape(1, -1)
    rf_risk = risk = float(agent_fit.model.predict_proba(X)[0, 1])
    seq = None
    if agent_fit.seq_scores is not None and row.subject in agent_fit.seq_scores.index:
        seq = float(agent_fit.seq_scores.loc[row.subject])
        risk = seq if PUPIL_CHOI_ONLY else (rf_risk + seq) / 2
    contributions = _shap_contributions(agent_fit.model, X)[0]
    explained, phases = seq_phase_findings(agent_fit.seq_job, row.subject) if seq is not None else (None, [])

    order = np.argsort(-np.abs(contributions))[:top_k]
    evidence = []
    for j in order:
        name = agent_fit.columns[j]
        value = row.get(name, np.nan)
        # z của CHÍNH giá trị này so với Ctrl tham chiếu — trước đây Board không nhận con số này
        z = z_of(value, norms[name]) if name in norms and np.isfinite(value) else float("nan")
        evidence.append(EvidenceItem(
            feature=name,
            value=round(float(value), 4) if np.isfinite(value) else "thiếu dữ liệu",
            shap_value=round(float(contributions[j]), 4),
            shap_stability=round(agent_fit.stability(j), 3),
            evidence_type=EVIDENCE_TYPE[agent_fit.name],
            shap_direction="risk_up" if contributions[j] > 0 else "risk_down",
            data_deviation=deviation(z),
            contrast=round(z, 3) if np.isfinite(z) else None,
            ctrl_rank=ctrl_rank(value, norms[name]) if name in norms else None,
            note=FEATURE_NOTES_EN.get(name, name),
            **adhd_pattern(agent_fit.adhd_auc.get(name), z),
        ))

    available = float(np.isfinite(row[agent_fit.columns].to_numpy(dtype=float)).mean())
    quality = available * float(row.get("pupil_valid_rate", 1.0) or 1.0)

    pct = agent_fit.percentile(risk)
    return SpecialistReport(
        agent_name=agent_fit.name,
        predicted_label="high_risk" if risk >= 0.5 else "low_risk",
        risk_score=round(risk, 4),
        cohort_percentile=round(pct, 4),
        confidence=round(abs(pct - 0.5) * 2, 4),
        data_quality=round(min(quality, 1.0), 3),
        top_evidence=evidence,
        localized_findings=_localized_findings(agent_fit.name, row, norms, agent_fit.adhd_auc),
        seq_net_phases=phases, seq_net_explained=explained,
        seq_net_score=None if seq is None else round(seq, 4),
        feature_model_score=None if seq is None else round(rf_risk, 4),
        explanation=(
            f"The {agent_fit.name} channel gives a risk score of {risk:.2f} from "
            f"{len(agent_fit.columns)} features; the strongest evidence is "
            f"{evidence[0].feature if evidence else 'none'}."
            if seq is None else
            f"The {agent_fit.name} channel gives a risk score of {risk:.2f} = mean of a feature model "
            f"({rf_risk:.2f}, {len(agent_fit.columns)} features; strongest evidence "
            f"{evidence[0].feature if evidence else 'none'}) and a pupil-sequence network on the raw pupil traces "
            f"({seq:.2f}, not attributable to individual features"
            + (f"; it relies most on the pupil response " + " and ".join(
                f"{SEQ_PHASE_TEXT[p.phase]} ({100 * p.share:.0f}% of its contribution, {seq_direction(p)}; "
                f"{seq_reason(p)})" for p in phases) if phases else "")
            + ")."
        ),
    )
