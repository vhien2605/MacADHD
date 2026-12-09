"""F3 draft5 — cài TƯƠNG ĐƯƠNG spec_checks/r6_f3.py (hàm tham chiếu duy nhất của researcher); stdlib. Test so sánh: obs_tests/test_f3_equiv.py.
Ghi chú: r6_f3.strip chỉ bỏ RANK và ngoặc (KHÔNG bỏ cụm mức rủi ro như spec ghi ở strip_before_matching) — theo r6_f3 để tương đương; xin researcher xác nhận."""
import re

NEG = re.compile(r"\b(not|no|never|without|n't)\b")
STOP = set("the a an of from to on in at with and or than turn turns child control children is are was were be as it its this that when while during".split())
MOD = {"more", "less"}


class F3:
    def __init__(self, res: dict, direction_table: dict):
        self.UP, self.DOWN, self.RANK = res["UP"], res["DOWN"], res["RANK"]
        self.D = direction_table

    def strip(self, t):
        t = re.sub(self.RANK, "", t.lower())
        return re.sub(r"\((?:[^()]*)\)", "", t)

    def polarity(self, t):
        u = bool(re.search(self.UP, t.lower())); d = bool(re.search(self.DOWN, t.lower()))
        return "up" if u and not d else "down" if d and not u else "ambiguous" if u and d else "none"

    def sent_polarity(self, t):
        t = self.strip(t)
        if NEG.search(t):
            return None
        u = bool(re.search(self.UP, t)); d = bool(re.search(self.DOWN, t))
        return "up" if u and not d else "down" if d and not u else None

    def ngrams(self, t, nmax=2):
        w = re.findall(r"[a-z']+", self.strip(t)); out = set()
        for n in range(1, nmax + 1):
            for i in range(len(w) - n + 1):
                g = w[i:i + n]
                if g[0] in STOP or g[-1] in STOP:
                    continue
                if n == 1 and g[0] in MOD:
                    continue
                out.add(" ".join(g))
        return out

    def pair(self, feature):
        return self.D.get(feature, ("lower than control children", "higher than control children"))

    def key_phrases(self, feature, side):
        p = self.pair(feature); own, opp = p[side], p[1 - side]
        return self.ngrams(own) - self.ngrams(opp), self.ngrams(opp) - self.ngrams(own)

    def block(self, sentence, feature, side) -> bool:
        if NEG.search(self.strip(sentence)):
            return False
        own_k, opp_k = self.key_phrases(feature, side); g = self.ngrams(sentence)
        a = bool(g & opp_k) and not (g & own_k)
        exp = self.polarity(self.pair(feature)[side]); sp = self.sent_polarity(sentence)
        b = exp in ("up", "down") and sp is not None and sp != exp
        return a or b

    def warn_ambiguous(self, sentence, feature, side) -> bool:
        """cảnh báo (không chặn): có phủ định, hoặc cả hai cực / expected mơ hồ."""
        if NEG.search(self.strip(sentence)):
            return True
        exp = self.polarity(self.pair(feature)[side])
        t = self.strip(sentence)
        both = bool(re.search(self.UP, t)) and bool(re.search(self.DOWN, t))
        return exp in ("ambiguous", "none") or both
