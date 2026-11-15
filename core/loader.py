"""
Đọc Pupil_dataset.mat (MATLAB v7.3 / HDF5).

scipy.io.loadmat không đọc được v7.3, và h5py một mình cũng chưa đủ:
Task_data / Task_epocs / Wisc là MATLAB `table`, Group là `categorical` —
đều là object MCOS lưu dưới dạng mảng uint32 tham chiếu vào #subsystem#/MCOS.
Module này giải mã lớp MCOS đó. Cấu trúc blob metadata xem Phụ lục A của báo cáo.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

import h5py
import numpy as np

CLASS_TABLE = 1
CLASS_CATEGORICAL = 2


class Mat73Reader:
    """Giải mã MATLAB table / categorical trong file v7.3."""

    def __init__(self, path: str):
        self.f = h5py.File(path, "r")
        self.mcos = list(self.f["#subsystem#"]["MCOS"][()].flat)

        blob = self.f[self.mcos[0]][()].tobytes()
        hdr = struct.unpack_from("<8I", blob, 0)
        if hdr[0] != 2:
            raise ValueError(f"Chỉ hỗ trợ MCOS version 2, file này là {hdr[0]}")

        self.names = [b.decode() for b in blob[40 : hdr[2]].split(b"\x00") if b]
        self.obj_table = np.frombuffer(blob[hdr[3] : hdr[5]], dtype="<u4").reshape(-1, 6)
        self.blocks = self._parse_property_blocks(blob, hdr[5], hdr[6])

    def _parse_property_blocks(self, blob: bytes, start: int, end: int) -> List[Dict[str, tuple]]:
        blocks: List[Dict[str, tuple]] = []
        off = start
        while off + 4 <= end:
            (n_props,) = struct.unpack_from("<I", blob, off)
            off += 4
            if n_props > 100:  # sanity — khối hợp lệ không bao giờ nhiều thế
                break
            props: Dict[str, tuple] = {}
            for _ in range(n_props):
                name_idx, type_id, value = struct.unpack_from("<III", blob, off)
                off += 12
                props[self.names[name_idx - 1]] = (type_id, value)
            blocks.append(props)
            if off % 8:
                off += 8 - (off % 8)
        return blocks

    # ---------- đọc dataset thô ----------

    def _read(self, dset) -> Any:
        if not isinstance(dset, h5py.Dataset):
            return dset
        cls = dset.attrs.get("MATLAB_class", b"").decode()
        if cls == "char":
            return "".join(chr(c) for c in dset[()].flat)
        if cls == "cell":
            if dset.attrs.get("MATLAB_empty"):
                return []
            return [self._read(self.f[r]) for r in dset[()].flat]
        if dset.attrs.get("MATLAB_empty"):
            return None
        if dset.dtype == object:
            return [self._read(self.f[r]) for r in dset[()].flat]
        return dset[()]

    def _prop(self, block: Dict[str, tuple], key: str) -> Any:
        _type_id, value = block[key]
        return self._read(self.f[self.mcos[value + 2]])

    # ---------- giải mã object ----------

    def decode(self, ref_array) -> Any:
        """Giải mã một MATLAB table (-> dict cột) hoặc categorical (-> list chuỗi)."""
        arr = np.asarray(ref_array).ravel()
        obj_id = int(arr[-2])
        class_id = int(self.obj_table[obj_id][0])
        block = self.blocks[int(self.obj_table[obj_id][4])]

        if class_id == CLASS_CATEGORICAL:
            cats = self._prop(block, "categoryNames")
            codes = np.asarray(self._prop(block, "codes")).ravel().astype(int)
            return [cats[c - 1] if 0 < c <= len(cats) else None for c in codes]

        if class_id == CLASS_TABLE:
            varnames = self._prop(block, "varnames")
            data = self._prop(block, "data")
            return dict(zip(varnames, data))

        raise ValueError(f"Class MCOS chưa hỗ trợ: {class_id}")

    def close(self) -> None:
        self.f.close()


@dataclass
class Session:
    """Một phiên đo (67 phiên, 50 người — 17 trẻ ADHD có 2 phiên on/off)."""

    index: int
    subject: int
    group: str          # 'Ctrl' | 'off-ADHD' | 'on-ADHD'
    age: float          # số nguyên trong file — tuổi đã bị cắt phần thập phân
    time: np.ndarray    # (N,) ms @ 1 kHz
    diameter: np.ndarray  # (N,) đơn vị tuỳ ý; 0 = mất dữ liệu / chớp mắt
    gaze: np.ndarray    # (2, N) px trên màn 1920x1080
    events: np.ndarray  # (N,) 0 = không có; 1..10 = mã sự kiện
    trials: Dict[str, np.ndarray]  # Trial, Load, Distractor, CorrResponse, Perform, Rtime
    wisc: Dict[str, Any]

    @property
    def label(self) -> Optional[int]:
        if self.group == "Ctrl":
            return 0
        if self.group == "off-ADHD":
            return 1
        return None  # on-ADHD: không thuộc bài toán T1


def _scalar(x) -> float:
    return float(np.asarray(x).ravel()[0])


def load_sessions(path: str, indices: Optional[List[int]] = None) -> Iterator[Session]:
    """Đọc lần lượt từng phiên. Dùng generator vì mỗi phiên ~1,45 triệu mẫu."""
    reader = Mat73Reader(path)
    f = reader.f
    root = f["Pupil_data"]
    n = root["Subject"].shape[0]

    for i in indices if indices is not None else range(n):
        group = "".join(chr(c) for c in f[root["Group"][i, 0]][()].flat)
        td = reader.decode(f[root["Task_data"][i, 0]][()])
        te = reader.decode(f[root["Task_epocs"][i, 0]][()])
        wisc_raw = reader.decode(f[root["Wisc"][i, 0]][()])

        wisc: Dict[str, Any] = {}
        for key, val in wisc_raw.items():
            if key in ("Gender", "WISC"):  # categorical lồng trong table
                decoded = reader.decode(np.asarray(val))
                wisc[key] = decoded[0] if decoded else None
            else:
                wisc[key] = _scalar(val)

        # Subject 6 thiếu toàn bộ WISC nhưng Verbal_score / Performance_score
        # bị ghi 0 thay vì NaN — đổi lại để không tạo outlier giả.
        if wisc.get("Full_Scale_IQ") is None or np.isnan(wisc.get("Full_Scale_IQ", np.nan)):
            for key in ("Verbal_score", "Performance_score"):
                if wisc.get(key) == 0:
                    wisc[key] = float("nan")

        yield Session(
            index=i,
            subject=int(_scalar(f[root["Subject"][i, 0]][()])),
            group=group,
            age=_scalar(f[root["Age"][i, 0]][()]),
            time=np.asarray(td["Time"]).ravel().astype(np.float64),
            diameter=np.asarray(td["Diameter"]).ravel().astype(np.float64),
            gaze=np.asarray(td["Position"]).astype(np.float64),
            events=np.asarray(td["Events"]).ravel().astype(np.int16),
            trials={k: np.asarray(v).ravel().astype(np.float64) for k, v in te.items() if k != "Pupil"},
            wisc=wisc,
        )

    reader.close()
