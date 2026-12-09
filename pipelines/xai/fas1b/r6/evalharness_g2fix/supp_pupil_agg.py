"""Tổng hợp phân tích bổ sung Pupillometry (addendum R6_SUPP_ADDENDUM_20261202, dev 31 ca, 13 lượt).
Gate 3 (A_w, X_w): đọc iw_items_scope.csv của từng lượt (do supp_pupil_iw.py ghi), tính theo ca rồi bootstrap (ec_score.boot_mean).
Gate 2 (Comp theo kênh): by_agent.Pupillometry trong eraser.json của từng lượt (median_ctrl, đã có sẵn).
Gate 1 (theo kênh): gán fact của gate1_facts.tsv (pass_a) qua (subject, eid) ↔ map_table; S/NS/UK.
Không đổi metric. Không đọc held-out. Chỉ ghi reports/R6_SUPP_pupil_iw/dev/.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipelines/xai/fas1b/gate3_ec"))
import ec_score as EC  # noqa: E402
import iw_arm as IW  # noqa: E402  (chỉ dùng metrics_w, không chạy run())

OUT = ROOT / "reports" / "R6_SUPP_pupil_iw" / "dev"
G1 = ROOT / "reports" / "R6_P5_gate1_per_arm"
MAP = ROOT / "pipelines/xai/fas1b/gate3_iw/out_map/map_table.csv"
ARMS = ["S1a", "S1", "S2", "S3", "B0_r1", "B0_r2", "B0_r3", "B1_r1", "B1_r2", "B1_r3", "B2_r1", "B2_r2", "B2_r3"]
CH = "Pupillometry"


def load_map():
    return {(r["subject"], r["id"]): r for r in csv.DictReader(MAP.open())}


def eligible_dev_pupil(mp):
    """Mẫu số đủ điều kiện (chỉ metadata map): 31 ca dev, kênh Pupillometry, đủ điều kiện."""
    dev = {s for s, _ in mp}
    return [r for r in mp.values() if r["channel"] == CH and r["eligible_in_model_not_added"] == "True"
            and r["subject"] in dev_subjects]


dev_subjects = set()


def gate3(arm, mp):
    items_path = OUT / arm / "iw" / "iw_items_scope.csv"
    summ = json.loads((OUT / arm / "iw" / "iw_summary.json").read_text(encoding="utf8"))
    rows = [r for r in csv.DictReader(items_path.open()) if r["channel"] == CH]
    by_sub = defaultdict(list)
    for r in rows:
        by_sub[r["subject"]].append(r)
    cells = {}
    for sid, rs in by_sub.items():
        w = [float(r["w_main"]) for r in rs]
        s = [int(r["s"]) for r in rs]
        cells[sid] = {"source": rs[0]["source"], **IW.metrics_w(w, s)}
    feas = summ["feasibility"][CH]
    out = []
    for src in ("llm", "template", "all"):
        sel = [c for sid, c in cells.items() if src == "all" or c["source"] == src]
        aw = [c["A_w"] if c["A_w"] is not None else float("nan") for c in sel]
        xw = [c["X_w"] if c["X_w"] is not None else float("nan") for c in sel]
        ab, xb = EC.boot_mean(aw), EC.boot_mean(xw)
        out.append({"arm": arm, "fonte": src, "du_dieu_kien_item": len(eligible_dev_pupil(mp)),
                    "da_ANH_XA_item": feas["items_mapped"], "duoc_danh_gia_item": sum(len(v) for k, v in by_sub.items()
                                                                                   if src == "all" or cells[k]["source"] == src),
                    "ca_co_cell": len(sel), "ca_NA_integrity": feas["cells_NA_integrity"],
                    "A_w": ab["mean"], "A_w_ci95": ab["ci95"], "X_w": xb["mean"], "X_w_ci95": xb["ci95"],
                    "ca_undefined": sum(1 for c in sel if not c["defined"]),
                    "ly_do": ("NE-TEMPLATE-ONLY" if src == "llm" and not any(c["source"] == "llm" for c in cells.values()) else
                              "NA-NO-ELIGIBLE" if not sel else "")})
    return out


def gate2(arm):
    """Comp Pupillometry (median_ctrl) trên 31 ca DEV, tính lại từ eraser_per_case.csv của lượt (không dùng by_agent 50 ca)."""
    import statistics
    from scipy.stats import wilcoxon
    with (OUT / arm / "eraser" / "eraser_per_case.csv").open() as fh:
        per = [r for r in csv.DictReader(fh) if r["subject"] in dev_subjects]
    elig = [r for r in per if int(r[f"{CH}_n_cited"]) > 0]
    comp = [float(r[f"{CH}_comp"]) for r in elig]
    rnd = [float(r[f"{CH}_comp_random"]) for r in elig]
    n = len(comp)
    ci = EC.boot_mean(comp)["ci95"] if n else None
    pw = float(wilcoxon(comp, rnd, alternative="greater", zero_method="wilcox").pvalue) if n >= 2 and any(a != b for a, b in zip(comp, rnd)) else None
    return {"arm": arm, "du_dieu_kien_ca": len(elig), "duoc_danh_gia_ca": n, "do_phu": round(n / len(elig), 4) if elig else None,
            "comp_mean": statistics.fmean(comp) if n else None, "comp_ci95": ci,
            "comp_duong_share": sum(c > 0 for c in comp) / n if n else None,
            "comp_hon_ngau_nhien_share": sum(c > r for c, r in zip(comp, rnd)) / n if n else None, "p_wilcoxon_1_duoi": pw,
            "ly_do": "NA-NO-ELIGIBLE" if not elig else ""}


def gate1(arm, mp):
    facts = list(csv.DictReader((G1 / arm / "pass_a" / "gate1_facts.tsv").open(encoding="utf8"), delimiter="\t"))
    cnt = Counter(); unlinked = Counter(); unmapped = Counter(); tmpl = Counter()
    for f in facts:
        key = (f["subject"], f["eid"])
        row = mp.get(key) if f["eid"] else None
        if row is None or row["channel"] != CH:
            if row is not None:
                continue                      # kênh khác: không tính vào kênh Pupillometry
            unlinked[f["kind"] or "?"] += 1
            continue
        if row["mapped_to_model_column"] != "True":
            unmapped[f["kind"]] += 1
            continue
        cnt[f["label"]] += 1
        tmpl[f["item_source"]] += 1
    S, NS, UK = cnt["S"], cnt["NS"], cnt["UK"]
    total = S + NS + UK
    ev = S + NS
    return {"arm": arm, "fact_lien_ket_kenh": total, "S": S, "NS": NS, "UK": UK, "duoc_danh_gia_S_NS": ev,
            "do_phu": round(ev / total, 4) if total else None, "diem_S_tren_S_NS": round(S / ev, 4) if ev else None,
            "fact_kenh_khong_anh_xa": sum(unmapped.values()), "fact_khong_gan_kenh_theo_loai": dict(unlinked),
            "ly_do": "NA-NO-ELIGIBLE" if not total else ("NE-TEMPLATE-ONLY" if tmpl and set(tmpl) == {"template"} else "")}


def write(name, rows):
    if not rows:
        return
    path = OUT / name
    keys = list(rows[0])
    with path.open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    print(name, len(rows), "dòng")


def main(arms):
    mp = load_map()
    dev_subjects.update(json.loads((OUT / "inputs" / "S1a.json").read_text(encoding="utf8")).keys())
    g3, g2, g1 = [], [], []
    for arm in arms:
        if (OUT / arm / "iw" / "iw_items_scope.csv").exists():
            g3 += gate3(arm, mp)
        g2.append(gate2(arm))
        g1.append(gate1(arm, mp))
    write("supp_pupil_gate3_iw.tsv", g3)
    write("supp_pupil_gate2_comp.tsv", g2)
    write("supp_pupil_gate1_kenh.tsv", g1)


if __name__ == "__main__":
    main(sys.argv[1:] or ARMS)
