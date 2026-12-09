"""
Máy khách LLM cho Board và Critic (endpoint tương thích OpenAI).

Mặc định dùng Groq + openai/gpt-oss-120b. Khoá đọc từ macadhd/.env (biến `key`)
hoặc biến môi trường GROQ_API_KEY / OPENAI_API_KEY.

Mọi phản hồi được CACHE theo hash của prompt. Ở khoá luận điều này quan trọng:
kết quả phải tái lập được, và cache giúp không đốt quota khi chạy lại 50 ca.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


def np_isfinite(x: float) -> bool:
    return isinstance(x, float) and math.isfinite(x)

from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# LLM_CACHE_DIR: chạy lại "sạch" (mọi lượt gọi mới) mà vẫn lưu để tiếp tục được khi bị ngắt — vd kiểm tra một kết quả
# có tái lập không. Không đặt thì dùng cache chung như cũ.
CACHE_DIR = Path(os.getenv("LLM_CACHE_DIR", PROJECT_ROOT / "outputs" / "llm_cache"))

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
TEMPERATURE = 0.0  # cố định để tái lập được

# Tiền tố chèn vào đầu system prompt. Cần cho các model reasoning: Nemotron của
# NVIDIA mặc định xuất chuỗi suy luận vào `content`, nên `response_format=
# json_object` không cứu được và json.loads hỏng. Cờ "/no_think" tắt chế độ đó.
# Để rỗng với model thường (Groq gpt-oss).
SYSTEM_PREFIX = os.getenv("LLM_SYSTEM_PREFIX", "")
# Tham số riêng theo model, dạng JSON, gửi qua `extra_body`. Dùng để TẮT chế độ suy nghĩ của model
# suy luận không hiểu "/no_think" — vd. GLM 5.3 trên NVIDIA:
#   LLM_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
# Khi bật thinking, một lời gọi rất ngắn mất ~200 s và 15 phút chưa xong nổi một ca.
EXTRA_BODY = json.loads(os.getenv("LLM_EXTRA_BODY", "") or "null")
MAX_RETRIES = 8
# Chống treo. Client OpenAI mặc định timeout 600 s và tự thử lại ngầm 2 lần, rồi vòng lặp dưới thử lại thêm 8 lần:
# một request treo giữ tiến trình hàng giờ mà log không nhúc nhích (báo cáo trẻ 18, 14/10). Nay: SDK không tự thử lại,
# mỗi request tối đa LLM_TIMEOUT giây, cả lượt gọi (mọi lần thử) tối đa LLM_CALL_BUDGET giây; LLM_HEARTBEAT=1 in một
# dòng mỗi request để bộ giám sát (scripts/watch_run.sh) phân biệt "đang chờ model" với "treo".
REQUEST_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))
CALL_BUDGET = float(os.getenv("LLM_CALL_BUDGET", "2400"))
HEARTBEAT = os.getenv("LLM_HEARTBEAT", "0") == "1"
# Groq báo "try again in 622ms", nhưng con số đó chỉ là lúc bộ đếm trượt qua một
# nhịp — vấn đề thật là CẠN NGÂN SÁCH TOKEN CẢ PHÚT (8000 TPM, mỗi lời gọi ~3300).
# Chờ đúng con số nó báo thì lần sau vẫn 429. Phải chờ đủ lâu để ngân sách nạp lại.
# Chỉnh được qua biến môi trường vì mức đúng phụ thuộc cách chạy. Mặc định
# 25 s hợp khi chấm lẻ vài ca. Khi chạy cả mẻ 50 ca thì 25 s là quá tay: đo
# được ~6 phút/ca, trong khi 8000 TPM với ~5300 token mỗi lời gọi cho phép
# ~1,5 lời gọi/phút. Hạ xuống ~8 s để vòng thử lại tự tìm nhịp — một lần 429
# thừa rẻ hơn nhiều so với chờ thừa 20 s.
MIN_BACKOFF_S = float(os.getenv("LLM_MIN_BACKOFF_S", "25"))
MAX_BACKOFF_S = float(os.getenv("LLM_MAX_BACKOFF_S", "90"))


def _read_keys() -> List[str]:
    """Mọi khoá dùng được, theo thứ tự ưu tiên. Nhiều khoá = xoay vòng khi 429.

    Biến môi trường thắng .env. Trong file (mặc định macadhd/.env, đổi bằng
    LLM_ENV_FILE), LLM_KEY_NAMES="key1,key2" chọn các tên; bỏ trống thì lấy mọi
    dòng có tên bắt đầu bằng "key" hoặc là groq_api_key / openai_api_key.
    Gói free của Groq giới hạn token THEO KHOÁ, nên hai khoá gần như gấp đôi
    thông lượng — chuyển khoá khi 429 rẻ hơn nhiều so với ngủ chờ nạp ngân sách.
    """
    for var in ("GROQ_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY"):
        if os.getenv(var):
            return [os.getenv(var)]
    names = [n.strip().lower() for n in os.getenv("LLM_KEY_NAMES", "").split(",") if n.strip()]
    # LLM_ENV_FILE có thể là nhiều file cách nhau bởi dấu phẩy (".glm.env,.env.bak") -> gộp khoá để
    # xoay vòng khi 429 trên cùng một endpoint (mỗi tài khoản NVIDIA có hạn mức riêng)
    files = [Path(f.strip()) for f in os.getenv("LLM_ENV_FILE", str(PROJECT_ROOT / ".env")).split(",") if f.strip()]
    found: Dict[str, str] = {}
    for env_file in files:
        if not env_file.is_absolute():
            env_file = PROJECT_ROOT / env_file
        if not env_file.exists():
            continue
        for line in env_file.read_text(encoding="utf8").splitlines():
            if "=" in line:
                name, _, value = line.partition("=")
                name = name.strip().lower()
                ok = (name in names) if names else (
                    name.startswith("key") or name in ("groq_api_key", "openai_api_key"))
                if ok and value.strip():
                    found[f"{env_file.name}:{name}"] = value.strip()
    if names:   # LLM_KEY_NAMES chọn theo tên khoá, ở bất kỳ file nào
        return [v for n in names for k, v in found.items() if k.split(":", 1)[1] == n]
    return [found[k] for k in sorted(found)]


def _read_key() -> Optional[str]:
    keys = _read_keys()
    return keys[0] if keys else None


def extract_json_object(text: str):
    """Rút JSON từ phản hồi LLM, chịu được nhiễu và cắt cụt.

    Cần vì không phải model nào cũng tôn trọng `response_format=json_object`.
    Đo được với nvidia/nemotron-3-super-120b: một số phản hồi lẫn ký tự ngoài
    JSON hoặc bị cắt giữa chừng, `json.loads` thẳng hỏng với
    "Expecting property name enclosed in double quotes".

    Ba bước, dừng ở bước đầu tiên thành công:
      1. parse thẳng
      2. gỡ rào ```json ... ``` rồi cắt từ '{' đầu tới '}' cuối  (cách MacDys dùng)
      3. nếu vẫn hỏng vì bị CẮT CỤT: đóng nốt chuỗi và ngoặc còn dở rồi parse lại
    """
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start:end + 1]
    try:
        return json.loads(text)
    except Exception:
        pass

    # vá phản hồi bị cắt cụt: đóng chuỗi đang mở, rồi đóng nốt ngoặc
    start = text.find("{")
    if start < 0:
        return None
    buf = text[start:]
    in_str, esc, depth = False, False, 0
    for ch in buf:
        if esc:
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == '"':
            in_str = not in_str
        elif not in_str:
            if ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
    if in_str:
        buf += '"'
    buf = buf.rstrip().rstrip(",")
    buf += "}" * max(depth, 0)
    try:
        return json.loads(buf)
    except Exception:
        return None



class LLMClient:
    """Bọc một endpoint tương thích OpenAI, có cache và chế độ chạy khô."""

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_BASE_URL,
                 use_cache: bool = True):
        self.model = os.getenv("LLM_MODEL", model)
        self.base_url = os.getenv("LLM_BASE_URL", base_url)
        self.use_cache = use_cache
        keys = _read_keys()
        self.available = bool(keys)
        self.n_called = 0   # đếm để báo cáo trung thực: bao nhiêu ca thật sự dùng LLM
        self.n_cached = 0
        self.n_failed = 0
        self.n_key_switch = 0
        self._tl = threading.local()   # siêu dữ liệu từng lời gọi theo luồng (không ảnh hưởng cache/khoá/prompt)
        self.clients = [OpenAI(api_key=k, base_url=self.base_url, timeout=REQUEST_TIMEOUT, max_retries=0) for k in keys]
        self._key_idx = 0
        self._key_lock = threading.Lock()
        self.client = self.clients[0] if self.clients else None
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _switch_key(self, tried: set) -> bool:
        """Chuyển sang khoá chưa thử trong lời gọi này. False nếu đã thử hết."""
        with self._key_lock:
            for step in range(1, len(self.clients)):
                idx = (self._key_idx + step) % len(self.clients)
                if idx not in tried:
                    self._key_idx = idx
                    self.client = self.clients[idx]
                    self.n_key_switch += 1
                    tried.add(idx)
                    self._reset_window()   # ngân sách phút tính riêng theo khoá
                    return True
        return False

    def _drop_key(self) -> bool:
        """Bỏ khoá hiện tại khỏi vòng xoay (khoá hỏng). False nếu không còn khoá nào khác."""
        with self._key_lock:
            if len(self.clients) <= 1:
                return False
            self.clients.pop(self._key_idx)
            self._key_idx %= len(self.clients)
            self.client = self.clients[self._key_idx]
            self.n_key_dropped = getattr(self, "n_key_dropped", 0) + 1
            print(f"  [LLM] loại một khoá hỏng (401), còn {len(self.clients)} khoá")
            return True

    def _cache_path(self, system: str, user: str) -> Path:
        digest = hashlib.sha256(
            f"{self.model}\n{SYSTEM_PREFIX}\n{system}\n{user}"
            # chỉ thêm vào khoá khi có tham số riêng -> khoá cache của các lượt cũ giữ nguyên
            f"{chr(10) + json.dumps(EXTRA_BODY, sort_keys=True) if EXTRA_BODY else ''}".encode()).hexdigest()[:24]
        return CACHE_DIR / f"{digest}.json"

    def begin_meta(self) -> None:
        """Xoá nhật ký lời gọi của luồng hiện tại (gọi trước mỗi ca)."""
        self._tl.calls = []

    def take_meta(self) -> list:
        return list(getattr(self._tl, "calls", []))

    def _log_meta(self, **kw) -> None:
        if not hasattr(self._tl, "calls"):
            self._tl.calls = []
        self._tl.calls.append(kw)

    @staticmethod
    def _retry_after(exc: Exception) -> float:
        """Groq báo thời gian chờ ngay trong thông điệp lỗi — đọc ra thay vì đoán."""
        match = re.search(r"try again in ([\d.]+)(ms|s)", str(exc))
        if not match:
            return MIN_BACKOFF_S
        value = float(match.group(1))
        return value / 1000.0 if match.group(2) == "ms" else value


    # --- token bucket: tự đếm token đã tiêu trong cửa sổ phút ----------------
    # Bản trước điều tiết bằng header `x-ratelimit-remaining-tokens`, nhưng hỏng
    # ngay khi gặp lời gọi lỗi: header nằm trong EXCEPTION chứ không phải
    # response, nên ngân sách không được cập nhật; và sau khi chờ thì biến đếm
    # bị gán None, tắt luôn điều tiết. Một lỗi là rơi về chờ-mù 25->90s x 8 lần
    # = 10 phút cho một lời gọi rồi vẫn hỏng. Đo được: kẹt ở 4/50 ca sau 27 phút.
    #
    # Cách chắc chắn hơn: tự đếm. Trước mỗi lời gọi, cộng chi phí ước tính vào
    # ngân sách của cửa sổ phút hiện tại; nếu vượt trần thì ngủ tới hết cửa sổ.
    # Không phụ thuộc header nên lỗi hay thành công đều đếm đúng. Header vẫn
    # được đọc khi có, để hiệu chỉnh lại cho sát.
    TPM = float(os.getenv("LLM_TPM_LIMIT", "8000"))

    def _reset_window(self) -> None:
        self._window_start = time.time()
        self._spent = 0.0

    def _wait_for_budget(self, need: int) -> None:
        if not hasattr(self, "_window_start"):
            self._reset_window()
        # Ước tính theo mức tiêu THẬT đã quan sát, không theo max_tokens. Lấy
        # max_tokens làm chi phí là quá thận trọng: phần trả lời thực của Board
        # /Critic ngắn hơn trần nhiều, nên bucket sẽ chặn gấp đôi mức cần thiết
        # (đo được: hai lời gọi 5300 đã vượt 8000 -> ngủ 60s giữa mỗi lời gọi).
        cost = getattr(self, "_avg_cost", 4200.0)
        now = time.time()
        if now - self._window_start >= 60.0:
            self._reset_window()
        if self._spent + cost > self.TPM:
            sleep_for = 60.0 - (now - self._window_start) + 1.0
            if sleep_for > 0:
                time.sleep(min(sleep_for, 65.0))
            self._reset_window()
        self._spent += cost

    def _note_budget(self, headers, response=None) -> None:
        """Hiệu chỉnh bộ đếm theo số liệu thật: header hạn mức + usage của lời gọi."""
        usage = getattr(response, "usage", None)
        total = getattr(usage, "total_tokens", None)
        if total:
            prev = getattr(self, "_avg_cost", float(total))
            self._avg_cost = 0.7 * prev + 0.3 * float(total)   # trung bình trượt
        try:
            left = float(headers.get("x-ratelimit-remaining-tokens", "nan"))
        except (AttributeError, TypeError, ValueError):
            return
        if left == left:
            self._spent = max(self.TPM - left, 0.0)

    @staticmethod
    def _parse_duration(text: str) -> float:
        """'577ms' / '12.3s' / '1m30s' -> giây."""
        if not text:
            return 0.0
        total, num, i = 0.0, "", 0
        while i < len(text):
            c = text[i]
            if c.isdigit() or c == ".":
                num += c; i += 1
            elif text[i:i + 2] == "ms":
                total += float(num or 0) / 1000.0; num = ""; i += 2
            elif c == "s":
                total += float(num or 0); num = ""; i += 1
            elif c == "m":
                total += float(num or 0) * 60.0; num = ""; i += 1
            else:
                i += 1
        return total + (float(num) if num else 0.0)

    def complete_json(self, system: str, user: str, max_tokens: int = 2000) -> Optional[Dict[str, Any]]:
        """Gọi LLM và trả về JSON đã parse. None nếu không gọi được hoặc phản hồi hỏng.

        Có backoff cho lỗi 429: gói free của Groq giới hạn 8000 token/phút, mà mỗi
        lời gọi Board/Critic tốn ~3300 token. Không chờ thì phần lớn ca sẽ rơi về
        báo cáo thuần luật một cách âm thầm — kết quả trộn lẫn, không dùng được.
        """
        if not self.available:
            return None
        # Model suy luận (vd. GLM 5.3) tính cả phần "suy nghĩ" vào token trả về: trần 2000 có thể cắt
        # cụt JSON. Nâng riêng qua LLM_MAX_TOKENS; không đặt thì giữ nguyên hành vi cũ.
        max_tokens = int(os.getenv("LLM_MAX_TOKENS", max_tokens))

        cache_file = self._cache_path(system, user)
        if self.use_cache and cache_file.exists():
            self.n_cached += 1
            self._log_meta(cache=cache_file.stem, cached=True)
            return json.loads(cache_file.read_text(encoding="utf8"))

        tried = {self._key_idx}
        # Đổi khoá khi 429 KHÔNG tính vào MAX_RETRIES. Bản trước dùng `for attempt in range(...)` rồi `continue`
        # sau mỗi lần đổi khoá: với 6 khoá Groq, 8 lượt bị tiêu hết cho việc đổi khoá, vòng lặp kết thúc và hàm
        # âm thầm trả None — ca rơi về báo cáo thuần luật mà không in lỗi (gptoss_holdout_fullev2, trẻ 4 và 23).
        attempt, switches = 0, 0
        t_call = time.time()
        while attempt < MAX_RETRIES:
            if time.time() - t_call > CALL_BUDGET:
                print(f"  [LLM] gọi thất bại: quá {CALL_BUDGET:.0f}s cho một lượt gọi (sau {attempt} lần thử)", flush=True)
                self.n_failed += 1
                return None
            self._wait_for_budget(max_tokens)
            t_req = time.time()
            if HEARTBEAT:
                print(f"  [LLM] {time.strftime('%H:%M:%S')} gửi request (lần {attempt + 1})", flush=True)
            try:
                raw = self.client.chat.completions.with_raw_response.create(
                    model=self.model,
                    temperature=TEMPERATURE,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    **({"extra_body": EXTRA_BODY} if EXTRA_BODY else {}),
                    messages=[
                        {"role": "system", "content": SYSTEM_PREFIX + system},
                        {"role": "user", "content": user},
                    ],
                )
                response = raw.parse()
                if HEARTBEAT:
                    print(f"  [LLM] {time.strftime('%H:%M:%S')} nhận phản hồi sau {time.time() - t_req:.0f}s", flush=True)
                self._note_budget(raw.headers, response)
                _u = getattr(response, "usage", None)
                _d = getattr(_u, "completion_tokens_details", None)
                self._log_meta(cache=cache_file.stem, cached=False, attempt=attempt, max_tokens=max_tokens,
                               finish_reason=response.choices[0].finish_reason,
                               prompt_tokens=getattr(_u, "prompt_tokens", None),
                               completion_tokens=getattr(_u, "completion_tokens", None),
                               reasoning_tokens=getattr(_d, "reasoning_tokens", None),
                               seconds=round(time.time() - t_req, 1))
                parsed = extract_json_object(response.choices[0].message.content)
                if parsed is None:
                    if os.getenv("LLM_DUMP_DIR"):   # gỡ lỗi: giữ phản hồi thô không rút được JSON
                        d = Path(os.environ["LLM_DUMP_DIR"])
                        d.mkdir(parents=True, exist_ok=True)
                        (d / f"bad_{cache_file.stem}_{attempt}.txt").write_text(
                            f"finish_reason={response.choices[0].finish_reason}\n"
                            f"usage={getattr(response, 'usage', None)}\n---\n"
                            f"{response.choices[0].message.content}", encoding="utf8")
                    raise ValueError("không rút được JSON từ phản hồi")
            except RateLimitError as exc:
                # Còn khoá chưa thử thì đổi khoá và gọi lại ngay, không ngủ.
                if self._switch_key(tried) and switches < 10 * len(self.clients):
                    switches += 1
                    continue
                tried = {self._key_idx}   # hết khoá: chờ rồi xoay vòng lại từ đầu
                # Header hạn mức nằm trong exception, không phải response — đây
                # chính là chỗ bản trước bỏ sót, khiến bộ đếm không bao giờ được
                # cập nhật sau một lời gọi lỗi.
                hdrs = getattr(getattr(exc, "response", None), "headers", None)
                reset = self._parse_duration(
                    hdrs.get("x-ratelimit-reset-tokens", "") if hdrs else "")
                self._reset_window()
                wait = reset + 1.0 if reset > 0 else min(
                    max(self._retry_after(exc), MIN_BACKOFF_S) * (attempt + 1), MAX_BACKOFF_S)
                if attempt == MAX_RETRIES - 1:
                    print(f"  [LLM] hết lượt thử lại sau {MAX_RETRIES} lần chờ 429")
                    self.n_failed += 1
                    return None
                time.sleep(wait)
                attempt += 1
                continue
            except AuthenticationError as exc:
                # Khoá bị thu hồi / sai (401): loại khỏi vòng xoay và thử khoá khác NGAY. Bản trước chỉ
                # đổi khoá khi 429, nên một khoá hỏng làm lời gọi thất bại và ca rơi về báo cáo thuần luật.
                if self._drop_key():
                    tried = {self._key_idx}
                    continue
                print(f"  [LLM] gọi thất bại: AuthenticationError: {exc}")
                self.n_failed += 1
                return None
            except Exception as exc:
                # Lỗi TẠM THỜI thì phải thử lại, không được bỏ ngay. Bản trước
                # gộp mọi lỗi ngoài 429 vào một nhánh rồi return None, nên một
                # cú 503 "Service temporarily overloaded" của endpoint là ca đó
                # rơi fallback vĩnh viễn. Đo được với NVIDIA: 3/12 ca hỏng chỉ
                # vì 503, trong khi thử lại sau vài giây là được.
                msg = str(exc)
                transient = (
                    isinstance(exc, (APIConnectionError, APITimeoutError))
                    or any(c in msg for c in ("503", "502", "504", "overloaded",
                                              "Timeout", "Connection",
                                              # NVIDIA Nemotron-3.5: 500 "Inference connection error" chập chờn
                                              "500", "Internal Server Error"))
                    # JSON hỏng cũng đáng thử lại: cùng prompt, lần sau có thể
                    # sinh ra phản hồi cắt cụt khác và parse được
                    or isinstance(exc, ValueError)
                )
                if transient and attempt < MAX_RETRIES - 1:
                    if HEARTBEAT:
                        print(f"  [LLM] {time.strftime('%H:%M:%S')} lỗi tạm sau {time.time() - t_req:.0f}s: "
                              f"{type(exc).__name__} -> thử lại", flush=True)
                    time.sleep(min(2.0 * (attempt + 1), 20.0))
                    attempt += 1
                    continue
                print(f"  [LLM] gọi thất bại: {type(exc).__name__}: {exc}")
                self.n_failed += 1
                return None

            self._note_budget(response)
            self.n_called += 1
            if self.use_cache:
                cache_file.write_text(json.dumps(parsed, ensure_ascii=False, indent=1), encoding="utf8")
            return parsed
        print(f"  [LLM] gọi thất bại: hết {MAX_RETRIES} lượt thử")
        self.n_failed += 1
        return None
