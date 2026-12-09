"""
Đọc kết quả ablation Critic và tách bảng theo thứ Critic SỬA ĐƯỢC và không.

Vì sao cần bước tách này: bộ 8 kiểm tra trong `agents/critic.py` gồm hai loại
khác hẳn nhau về bản chất, mà nếu gộp chung thì bảng kết quả vô nghĩa.

  SỬA ĐƯỢC BẰNG VIẾT LẠI — Board có thể xử lý trong vòng revision:
    safety        ngôn ngữ chẩn đoán
    agreement     ba kênh lệch nhau mà không nêu mâu thuẫn
    intervention  kết luận nguy cơ cao mà không có đề xuất bước tiếp theo
    calibration   không nhắc giới hạn cỡ mẫu

  KHÔNG SỬA ĐƯỢC BẰNG VIẾT LẠI — là tính chất của SỐ LIỆU, không của câu chữ:
    confidence           độ tin cậy tính bằng luật thấp
    data_quality         phiên ghi mất nhiều mẫu
    evidence_consistency SHAP không ổn định giữa các fold
    small_sample         phát hiện dựa trên quá ít trial

Gộp hai loại rồi so tổng số vấn đề nháp/cuối sẽ luôn ra "Critic không cải thiện
gì", nhưng đó là hiện vật của cách đếm: 4 trong 8 kiểm tra không thể giảm dù
Board viết lại thế nào. Bảng đúng phải tách riêng.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

FIXABLE = ["safety", "agreement", "intervention", "calibration"]
STRUCTURAL = ["confidence", "data_quality", "evidence_consistency", "small_sample"]


def col(df: pd.DataFrame, stage: str, kind: str) -> pd.Series:
    """Cột issue_<kind> vắng mặt nghĩa là không ca nào dính lỗi đó -> 0."""
    name = f"{stage}_issue_{kind}"
    return df[name].fillna(0) if name in df.columns else pd.Series(0.0, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="outputs/exp_critic/quality.csv")
    ap.add_argument("--out", default="outputs/exp_critic/report.json")
    args = ap.parse_args()

    q_all = pd.read_csv(args.quality)

    # LỌC BẮT BUỘC: khi lời gọi LLM thất bại (429 hết lượt thử lại), run_board
    # trả về `_fallback_report` — báo cáo thuần luật, intervention_suggestions
    # luôn rỗng. Những ca đó không nói được gì về chất lượng diễn giải của LLM,
    # nên phải loại khỏi trục chất lượng thay vì làm loãng trung bình. Trục số
    # ở mục A không bị ảnh hưởng vì nó vốn chạy ở tầng luật.
    llm_both = (q_all.draft_n_interventions > 0) & (q_all.final_n_interventions > 0)
    n_fallback = int((~llm_both).sum())
    q = q_all[llm_both].reset_index(drop=True)
    n = len(q)
    if n_fallback:
        print(f"[!] Loại {n_fallback}/{len(q_all)} ca có báo cáo fallback thuần luật "
              f"(lời gọi LLM thất bại). Trục chất lượng đo trên {n} ca.\n")
    print(f"Tầng LLM · {n} ca có đầu ra LLM thật · Critic yêu cầu sửa "
          f"{int(q.revised.sum())}/{n} ({q.revised.mean():.0%})\n")

    print("A. TRỤC SỐ  (tính trên cả {} ca, kể cả ca fallback)".format(len(q_all)))
    print(f"   Điểm nguy cơ bản nháp == bản cuối: {int(q_all.risk_identical.sum())}"
          f"/{len(q_all)} ca ({q_all.risk_identical.mean():.0%})")
    print(f"   -> Critic không đổi accuracy / F1 / AUC. Theo thiết kế của "
          f"agents/board.py, không phải ngẫu nhiên.\n")

    print("B. TRỤC CHẤT LƯỢNG — vấn đề Critic SỬA ĐƯỢC bằng viết lại")
    print(f"   {'Loại vấn đề':<26}{'Bỏ Critic':>12}{'Có Critic':>12}{'Δ':>10}{'% giảm':>10}")
    print("   " + "-" * 70)
    rows = {}
    for kind in FIXABLE:
        a, b = col(q, "draft", kind).sum(), col(q, "final", kind).sum()
        pct = f"{(a - b) / a:.0%}" if a > 0 else "—"
        print(f"   {kind:<26}{a:>12.0f}{b:>12.0f}{b - a:>+10.0f}{pct:>10}")
        rows[kind] = {"nocritic": float(a), "full": float(b)}
    fa = sum(col(q, "draft", k).sum() for k in FIXABLE)
    fb = sum(col(q, "final", k).sum() for k in FIXABLE)
    print("   " + "-" * 70)
    print(f"   {'TỔNG sửa được':<26}{fa:>12.0f}{fb:>12.0f}{fb - fa:>+10.0f}"
          f"{((fa - fb) / fa if fa else 0):>10.0%}")

    print("\nC. Vấn đề KHÔNG sửa được bằng viết lại (tính chất của số liệu)")
    print(f"   {'Loại vấn đề':<26}{'Bỏ Critic':>12}{'Có Critic':>12}{'Δ':>10}")
    print("   " + "-" * 60)
    for kind in STRUCTURAL:
        a, b = col(q, "draft", kind).sum(), col(q, "final", kind).sum()
        print(f"   {kind:<26}{a:>12.0f}{b:>12.0f}{b - a:>+10.0f}")
        rows[kind] = {"nocritic": float(a), "full": float(b)}
    sa = sum(col(q, "draft", k).sum() for k in STRUCTURAL)
    sb = sum(col(q, "final", k).sum() for k in STRUCTURAL)
    print("   " + "-" * 60)
    print(f"   {'TỔNG không sửa được':<26}{sa:>12.0f}{sb:>12.0f}{sb - sa:>+10.0f}")

    print("\nD. Các chỉ số khác của bản báo cáo")
    print(f"   {'Chỉ số':<34}{'Bỏ Critic':>12}{'Có Critic':>12}{'Δ':>10}")
    print("   " + "-" * 68)
    other = [("diagnostic_language", "Có ngôn ngữ chẩn đoán (tỉ lệ ca)"),
             ("has_conflict_section", "Có nêu mâu thuẫn (tỉ lệ ca)"),
             ("mentions_sample_limit", "Có nhắc cỡ mẫu (tỉ lệ ca)"),
             ("n_interventions", "Số đề xuất can thiệp / ca"),
             ("text_len", "Độ dài báo cáo (ký tự)")]
    for key, label in other:
        a, b = q[f"draft_{key}"].mean(), q[f"final_{key}"].mean()
        fmt = "{:>12.0f}" if key == "text_len" else "{:>12.2f}"
        print(f"   {label:<34}" + fmt.format(a) + fmt.format(b) +
              ("{:>+10.0f}".format(b - a) if key == "text_len"
               else "{:>+10.2f}".format(b - a)))
        rows[key] = {"nocritic": float(a), "full": float(b)}

    print("\nE. Cái giá phải trả")
    extra = int(q.revised.sum())
    print(f"   Lời gọi LLM thêm cho Critic       : {n} (review) + {extra} (Board viết lại) "
          f"= {n + extra}")
    print(f"   So với chỉ chạy Board             : {n}")
    print(f"   Bội số chi phí LLM                : x{(n + extra + n) / n:.1f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "n_cases_llm": n, "n_cases_total": int(len(q_all)),
        "n_fallback": n_fallback, "revise_rate": float(q.revised.mean()),
        "risk_identical_rate": float(q.risk_identical.mean()),
        "fixable_total": {"nocritic": float(fa), "full": float(fb)},
        "structural_total": {"nocritic": float(sa), "full": float(sb)},
        "by_kind": rows,
        "llm_calls": {"nocritic": n, "full": n + n + extra},
    }, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"\nĐã ghi: {args.out}")


if __name__ == "__main__":
    main()
