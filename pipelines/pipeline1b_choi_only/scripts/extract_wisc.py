"""Trích bảng WISC của từng phiên từ Pupil_dataset.mat -> data/processed/wisc.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from core.loader import load_sessions

rows = [{"subject": s.subject, "group": s.group, **s.wisc} for s in load_sessions("../dataset/Pupil_dataset.mat")]
df = pd.DataFrame(rows)
df.to_csv("data/processed/wisc.csv", index=False)
print(df.shape); print(df.drop(columns=["subject"]).head(3).T.to_string())
