"""features.csv + 5 cột Lévy (Gaze agent) + 22 cột WISC (Behavioral agent) -> features_v2.csv.

  gaze_levy_*   từ data/processed/features_lit.csv (scripts/extract_lit_features.py) — dùng khi MASADHD_GAZE=levy;
                ở chế độ gaze cũ feature_columns tự loại các cột này
  behav_wisc_*  từ data/processed/wisc.csv (scripts/extract_wisc.py) — tiền tố behav_ nên Behavioral agent tự nhận
"""
import pandas as pd

base = pd.read_csv("data/processed/features.csv")
lit = pd.read_csv("data/processed/features_lit.csv")
wisc = pd.read_csv("data/processed/wisc.csv")
levy = lit[["subject", "group"] + [c for c in lit.columns if c.startswith("gaze_levy_")]]
W = [c for c in wisc.columns if c not in ("subject", "group", "Age", "WISC", "Gender")]
wisc = wisc[["subject", "group"] + W].rename(columns={c: f"behav_wisc_{c}" for c in W})
out = base.merge(levy, on=["subject", "group"], how="left").merge(wisc, on=["subject", "group"], how="left")
assert len(out) == len(base)
out.to_csv("data/processed/features_v2.csv", index=False)
print(f"{out.shape} | +{levy.shape[1] - 2} Lévy, +{len(W)} WISC")
