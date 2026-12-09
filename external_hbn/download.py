"""Tải dữ liệu eye tracking HBN (S3 công khai fcp-indi) cho tập trẻ có nhãn của Deng et al. (2022).

Chỉ tải các bài cần cho kiểm chứng ngoài:
  - vis_learn (nhớ chuỗi chấm, bài gần Sternberg nhất)  : Samples + Events + hành vi csv
  - Video-DM/FF/TP/WK (4 video Deng et al. dùng)         : Samples + Events (để so trực tiếp với bài)
  - SAIIT_2AFC Block1-3 (nhiều lượt + RT)                 : Samples + Events + hành vi csv
File đã có (cùng kích thước) thì bỏ qua -> chạy lại an toàn.

Dùng: python external_hbn/download.py [--labels data/external/hbn/labels/sub_sel_classif.csv] [--workers 16]
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BUCKET = "https://fcp-indi.s3.amazonaws.com"
PREFIX = "data/Projects/HBN/EEG"
KEEP = re.compile(r"(Eyetracking/txt/.*_(vis_learn|Video-(DM|FF|TP|WK)|SAIIT_2AFC_Block[123])_(Samples|Events)\.txt"
                  r"|Behavioral/csv_format/.*_(vis_learn|SAIIT_2AFC_Block[123])\.csv)$")


def list_keys(sub: str) -> list[tuple[str, int]]:
    url = f"{BUCKET}/?list-type=2&prefix={PREFIX}/{sub}/&max-keys=1000"
    xml = urllib.request.urlopen(url, timeout=60).read().decode()
    return [(k, int(s)) for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml)]


def fetch(sub: str, out: Path) -> tuple[str, int, int]:
    got = skipped = 0
    try:
        keys = [(k, s) for k, s in list_keys(sub) if KEEP.search(k)]
    except Exception as e:  # mạng lỗi -> báo, chạy lại sau
        print(f"[list-fail] {sub}: {e}", flush=True)
        return sub, -1, 0
    for key, size in keys:
        dst = out / sub / Path(key).name
        if dst.exists() and dst.stat().st_size == size:
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            urllib.request.urlretrieve(f"{BUCKET}/{key}", tmp)
            tmp.rename(dst)
            got += 1
        except Exception as e:
            print(f"[get-fail] {key}: {e}", flush=True)
    return sub, got, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "data/external/hbn/labels/sub_sel_classif.csv"))
    ap.add_argument("--out", default=str(ROOT / "data/external/hbn/raw"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    subs = pd.read_csv(a.labels, sep="\t").Patient_ID.tolist()
    out = Path(a.out)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for sub, got, skipped in ex.map(lambda s: fetch(s, out), subs):
            done += 1
            if done % 25 == 0 or got < 0:
                print(f"{done}/{len(subs)} {sub}: +{got} (đã có {skipped})", flush=True)
    print("xong", flush=True)


if __name__ == "__main__":
    sys.exit(main())
