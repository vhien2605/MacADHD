"""Tách nguồn gốc quyết định `revise` của Critic: luật ép, LLM tự nêu, hay cả hai.

Critic gộp issue của luật và của LLM rồi áp "có major/blocking -> revise". Nên
một ca `revise` có thể là LLM không đóng góp gì — luật đã tự quyết.
"""
import json, sys
from collections import Counter
from pathlib import Path

root = Path("outputs/exp_mas_trace_macdys")
for tag in sys.argv[1:] or ["gptoss", "nemotron"]:
    cs = list(json.loads((root / tag / "cases.json").read_text()).values())
    c = Counter()
    for r in cs:
        iss = r["critic_report"]["issues"]
        hard = lambda src: any(i["source"] == src and i["severity"] in ("major", "blocking") for i in iss)
        rule, llm = hard("rules"), hard("llm")
        c["revise: chỉ luật" if rule and not llm else "revise: chỉ LLM" if llm and not rule
          else "revise: cả hai" if rule and llm else "pass"] += 1
        c["text_changed"] += r["text_changed"]
        c["label_changed"] += r["board_draft"]["final_risk_level"] != r["board_final"]["final_risk_level"]
    print(tag, len(cs), dict(c))
