"""
Schema đầu ra của ba tầng agent.

Ràng buộc vai trò được mã hoá ngay trong schema, kế thừa từ MacDys:
  - Specialist CHỈ báo cáo quan sát, KHÔNG đề xuất can thiệp
  - Board là agent DUY NHẤT được sinh intervention_suggestions
  - Critic CHỈ review bản nháp của Board, KHÔNG ra quyết định cuối

Khác MacDys ở chỗ đơn vị định vị khó khăn: không còn AOI văn bản (từ/âm tiết),
mà là ĐIỀU KIỆN x GIAI ĐOẠN của trial — xem LocalizedFinding.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field

AgentName = Literal["Pupillometry", "Oculomotor", "Behavioral"]
Severity = Literal["low", "medium", "high"]
RiskLevel = Literal["low_risk", "high_risk"]
DataDeviation = Literal["higher", "lower", "within_normal", "unknown"]

Condition = Literal[
    "overall", "load_low", "load_high",
    "distractor_none", "distractor_neutral", "distractor_task", "distractor_emotional",
]
Phase = Literal["baseline", "encoding", "delay", "distractor", "probe", "whole_trial"]


class EvidenceItem(BaseModel):
    """Một đặc trưng kèm đóng góp SHAP."""

    feature: str
    value: Union[float, str]
    shap_value: float
    shap_stability: float = Field(
        ..., ge=0.0,
        description="Độ ổn định của SHAP giữa các fold CV. Thấp = bằng chứng ngẫu nhiên, đừng tin.",
    )
    evidence_type: Literal["pupillometry", "oculomotor", "timing_variability", "accuracy", "data_quality"]
    # Hai chiều KHÁC NHAU, tách riêng. Bản cũ chỉ có `direction` = dấu SHAP, và Board đọc nhầm nó
    # thành "giá trị cao / thấp" — 49% lỗi diễn giải của Board ở seed 40 đến từ đây.
    shap_direction: Literal["risk_up", "risk_down"] = Field(
        ..., description="Đặc trưng ĐẨY điểm nguy cơ của model lên hay xuống (dấu SHAP). KHÔNG nói gì về giá trị.")
    data_deviation: DataDeviation = Field(
        ..., description="Giá trị của trẻ so với Ctrl tham chiếu: cao hơn / thấp hơn / trong dải bình thường.")
    contrast: Optional[float] = Field(None, description="z (rank) của trẻ so với Ctrl tham chiếu")
    ctrl_rank: Optional[str] = Field(None, description='vd. "cao hơn 12/18 trẻ Ctrl"')
    # Chiều ADHD học từ fold train (chỉ điền khi MASADHD_ADHD_DIRECTION=1, xem specialist.adhd_pattern)
    adhd_direction: Optional[Literal["higher", "lower", "unclear"]] = None
    adhd_auc: Optional[float] = None
    points_to: Optional[Literal["higher_risk", "lower_risk", "unclear"]] = None
    note: str


class LocalizedFinding(BaseModel):
    """Thay thế cho DifficultyItem của MacDys.

    Nhiệm vụ Sternberg không có "từ khó", nên định vị theo điều kiện và giai đoạn.
    n_trials là BẮT BUỘC: mỗi loại nhiễu chỉ có 40 trial, sau khi loại trial hỏng
    còn ít hơn, nên Board và Critic phải biết phát hiện này dựa trên bao nhiêu trial.
    """

    condition: Condition
    phase: Phase
    locus: Optional[str] = Field(None, description="Ô lưới 4x4 cho Oculomotor; None cho hai agent kia")
    metric: str
    contrast: float = Field(..., description="Độ lớn đã chuẩn hoá so với điều kiện đối chứng")
    n_trials: int = Field(..., ge=0)
    severity: Severity
    data_deviation: DataDeviation = "unknown"
    ctrl_rank: Optional[str] = None
    note: str = Field(..., description="Câu mô tả SINH THEO z: đúng chiều, 'trong dải bình thường' khi |z| < 0,5")
    adhd_direction: Optional[Literal["higher", "lower", "unclear"]] = None
    adhd_auc: Optional[float] = None
    points_to: Optional[Literal["higher_risk", "lower_risk", "unclear"]] = None


class SeqPhaseFinding(BaseModel):
    """Pha của trial mà mạng chuỗi đồng tử Choi dựa vào (Shapley theo pha, core/pupil_explain.py).

    Hai tầng TÁCH RIÊNG: `share` / `raises_risk` là bằng chứng VỀ MÔ HÌNH (mạng dựa vào đâu); `signal_*` là tín hiệu
    đồng tử thật ở pha đó so với Ctrl. `signal_consistent` = chiều tín hiệu khớp chiều đóng góp — nếu False thì mức
    trung bình của pha KHÔNG giải thích được điều mạng thấy (mạng đọc hình dạng trong pha), không được nói là lý do.
    """

    phase: Literal["encoding", "delay", "distractor", "wait", "probe", "feedback"]
    share: float = Field(..., ge=0.0, le=1.0, description="Tỉ trọng của pha trong Σ|Φ| — dùng THỨ HẠNG / tỉ trọng, "
                                                          "không dùng độ lớn tuyệt đối (lẫn hiệu ứng ghép đoạn)")
    raises_risk: bool = Field(..., description="pha này đẩy điểm về ADHD NHIỀU hơn ở trẻ Ctrl mạng chưa thấy (Φ − trung "
                                               "vị Φ của trẻ Ctrl khác > 0); không dùng dấu Φ tuyệt đối vì mốc là trial "
                                               "Ctrl mạng đã học")
    signal_feature: str = Field(..., description="cột tín hiệu thô của pha (data/processed/pupil_phase_signal.csv)")
    signal_consistent: bool
    shape_feature: Optional[str] = Field(None, description="đặc trưng hình dạng đã xác nhận cho pha (rise / wiggle), "
                                                           "None nếu pha chưa có")
    shape_higher: Optional[bool] = Field(None, description="giá trị của trẻ cao hơn trung vị Ctrl tham chiếu")
    shape_rank: Optional[str] = Field(None, description="'higher than k of n control children'")
    shape_explains: Optional[bool] = Field(None, description="hình dạng lệch so với Ctrl đúng chiều đóng góp, ổn định ở "
                                                             "hai nửa trial, và vượt ≥ 60 % trẻ Ctrl")


class SpecialistReport(BaseModel):
    agent_name: AgentName
    predicted_label: RiskLevel
    risk_score: float = Field(..., ge=0.0, le=1.0)
    cohort_percentile: float = Field(
        ..., ge=0.0, le=1.0,
        description="Vị trí của trẻ trong phân bố điểm của nhóm tham chiếu (tập huấn luyện). "
                    "Ba kênh có thang xác suất khác nhau nên Board hợp nhất trên thang này.",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    data_quality: float = Field(..., ge=0.0, le=1.0, description="Tỉ lệ dữ liệu dùng được của kênh này")
    top_evidence: List[EvidenceItem] = Field(default_factory=list)
    localized_findings: List[LocalizedFinding] = Field(default_factory=list)
    seq_net_score: Optional[float] = Field(
        None, ge=0.0, le=1.0,
        description="Điểm mạng chuỗi đồng tử Choi (chỉ Pupillometry). risk_score = trung bình của nó và feature_model_score; "
                    "phần này KHÔNG có bằng chứng theo đặc trưng — SHAP / top_evidence chỉ giải thích feature_model_score.",
    )
    feature_model_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Xác suất của RF trên đặc trưng thủ công")
    seq_net_phases: List[SeqPhaseFinding] = Field(
        default_factory=list, description="Pha mạng chuỗi dựa vào nhiều nhất (rỗng nếu chưa có / không đủ ổn định)")
    seq_net_explained: Optional[bool] = Field(
        None, description="True: có giải thích theo pha đạt cổng ổn định; False: có tính nhưng không đạt; None: chưa có")
    explanation: str


class InterventionSuggestion(BaseModel):
    focus_area: str
    reason: str
    suggested_action: str
    priority: Severity


class BoardReport(BaseModel):
    final_risk_level: RiskLevel
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    weighted_risk: float = Field(
        ..., ge=0.0, le=1.0,
        description="Điểm nguy cơ liên tục do tầng LUẬT tính. Dùng để đo AUC ở cấp hệ thống; LLM không đụng tới.",
    )
    agreement_level: Literal["low", "medium", "high"]
    integrated_rationale: str
    converging_evidence: List[str] = Field(default_factory=list)
    conflicting_evidence: List[str] = Field(default_factory=list)
    intervention_suggestions: List[InterventionSuggestion] = Field(default_factory=list)
    uncertainty_note: str
    recommendation: str


class CriticIssue(BaseModel):
    issue_type: Literal[
        "calibration", "agreement", "confidence", "evidence_consistency",
        "safety", "data_quality", "small_sample", "intervention",
    ]
    severity: Literal["minor", "major", "blocking"]
    message: str
    evidence: str
    required_board_action: str


class CriticReport(BaseModel):
    verdict: Literal["pass", "revise"]
    issues: List[CriticIssue] = Field(default_factory=list)
    overall_comment: str


class EvidenceRef(BaseModel):
    """Một bằng chứng trong báo cáo cho bác sĩ: lời thường + số liệu kiểm toán (Clinical Reporter)."""
    id: str
    domain: str
    meaning: str = Field(..., description="Ý nghĩa bằng lời thường, gắn với bài test")
    finding: str = Field("", description="Trẻ khác đối chứng thế nào, bằng lời (theo chiều lệch)")
    child: Optional[str] = Field(None, description="Giá trị của trẻ theo đơn vị tự nhiên; None nếu chỉ có xếp hạng")
    typical: Optional[str] = Field(None, description="Trung vị và khoảng 10–90% của trẻ đối chứng")
    comparison: str = Field(..., description="'thấp hơn 16/17 trẻ đối chứng'")
    link: str = Field(..., description="Giống kiểu ADHD / giống trẻ điển hình / chưa rõ")
    strength: Literal["rõ", "vừa", "nhẹ"]
    reliability: str
    n_trials: Optional[int] = None
    feature: str
    z: Optional[float] = None
    adhd_auc: Optional[float] = None
    points_to: Literal["higher_risk", "lower_risk", "unclear"] = "unclear"
    added: bool = Field(False, description="Bổ sung ở tầng báo cáo (MASADHD_FULL_COVERAGE): Specialist KHÔNG đưa lên Board, "
                                           "nên không góp vào kết luận")
    in_model: bool = Field(True, description="Đặc trưng có trong mô hình của Specialist (False = chỉ để mô tả)")
    model_reliance: Optional[str] = Field(None, description="Mục từ mạng chuỗi đồng tử: tỉ trọng mạng dựa vào pha này, "
                                                            "vd 'about 36% of the pupil-pattern model's contribution'")


class ClinicalObservation(BaseModel):
    domain: str
    text: str = Field(..., description="Câu quan sát bằng lời thường, kết thúc bằng mã bằng chứng [E#]")


class ClinicalIntervention(BaseModel):
    focus_area: str
    reason: str
    suggested_action: str
    priority: Literal["high", "medium", "low"] = "medium"


class ClinicalReport(BaseModel):
    """Báo cáo cuối cho bác sĩ: ánh xạ 1-1 từng mục của Board-final sang lời thường (tiếng Anh) + mã [E#]."""
    risk_level: RiskLevel
    confidence: float
    agreement: str = ""
    summary: str = Field(..., description="Integrated rationale bằng lời thường")
    profile: List[str] = Field(default_factory=list,
                               description="Tổng kết biểu hiện theo dấu hiệu sinh lý đã nghiên cứu (agents/mechanism.py, "
                                           "tất định, không trích dẫn bài báo)")
    observations: List[ClinicalObservation] = Field(default_factory=list, description="Converging evidence")
    other_observations: List[ClinicalObservation] = Field(default_factory=list,
                                                          description="Quan sát bổ sung, KHÔNG dùng để ra kết luận")
    against: List[str] = Field(default_factory=list, description="Conflicting evidence")
    interventions: List[ClinicalIntervention] = Field(default_factory=list)
    uncertainty: str = ""
    next_steps: List[str] = Field(default_factory=list)
    recommendation: str = ""
    model: str = ""
    evidence: List[EvidenceRef] = Field(default_factory=list)
    source: Literal["llm", "template"] = "llm"
    repair_rounds: int = 0
    check_errors: List[str] = Field(default_factory=list, description="Lỗi của bản cuối (rỗng = đạt)")
    llm_errors: List[str] = Field(default_factory=list, description="Lỗi bản LLM còn lại trước khi quyết định dùng")
    style_warnings: List[str] = Field(default_factory=list, description="Vi phạm quy tắc trình bày (không chặn)")


class AssessmentReport(BaseModel):
    subject_id: str
    group_truth: Optional[str] = None
    specialist_reports: List[SpecialistReport]
    board_draft: BoardReport
    critic_report: CriticReport
    board_final: BoardReport
    clinical_report: Optional[ClinicalReport] = None
