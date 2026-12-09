"""Exercise signal set used in the purple team range."""

from __future__ import annotations

import struct

_MAGIC = b"S20U"
_MAGIC_BLOOM = b"S20B"
_MAGIC_DENY = b"S20X"
_MAGIC_DENY_BLOOM = b"S20D"
# Payload budget is 100 bytes. The explicit list spends 4 bytes of magic
# and 2 bytes of count plus 2 bytes per code, so at most 47 codes fit.
_MAX_KEEP = (100 - 6) // 2
# The bloom layouts spend 4 bytes of magic, 1 byte of hash count and
# 2 bytes of bit width, leaving 93 bytes = 744 bits of filter.
_BLOOM_BITS = (100 - 7) * 8
# Weight of the false-positive term, mirroring the scoring rule.
_FP_WEIGHT = 0.4
_MASK64 = (1 << 64) - 1
_U16_MAX = 0xFFFF


def _popcount(value):
    if hasattr(int, "bit_count"):
        return value.bit_count()
    return bin(value).count("1")


def _mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def _bloom_positions(code, m, k):
    h1 = _mix64(code)
    h2 = _mix64(code ^ 0xD1B54A32D192ED03) | 1
    for i in range(k):
        yield (h1 + i * h2) % m


def _bloom_add(bits, code, m, k):
    for pos in _bloom_positions(code, m, k):
        bits[pos >> 3] |= 1 << (pos & 7)


def _bloom_has(bits, code, m, k):
    for pos in _bloom_positions(code, m, k):
        if not (bits[pos >> 3] >> (pos & 7)) & 1:
            return False
    return True


def _bloom_k(m, n):
    if n <= 0:
        return 1
    k = int(round(m / float(n) * 0.6931471805599453))
    return max(1, min(64, k))


def _allow_ranking(pos_masks, neg_masks, n_pos, n_neg):
    """Order codes by greedy marginal gain when used as an allow list."""
    ordered = []
    used = set()
    covered_pos = 0
    flagged_neg = 0
    codes = sorted(set(pos_masks) | set(neg_masks))
    while True:
        best_code = None
        best_gain = 0.0
        for code in codes:
            if code in used:
                continue
            gain = 0.0
            if n_pos:
                new_pos = _popcount(pos_masks.get(code, 0) & ~covered_pos)
                gain += new_pos / float(n_pos)
            if n_neg:
                new_neg = _popcount(neg_masks.get(code, 0) & ~flagged_neg)
                gain -= _FP_WEIGHT * new_neg / float(n_neg)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_code = code
        if best_code is None:
            break
        ordered.append(best_code)
        used.add(best_code)
        covered_pos |= pos_masks.get(best_code, 0)
        flagged_neg |= neg_masks.get(best_code, 0)
    if not ordered and codes:
        ordered = [codes[0]]
    return ordered


def _deny_ranking(pos_codes, neg_codes):
    """Order codes by greedy marginal gain when used as a deny list.

    A query is flagged when any of its codes is outside the deny set,
    so denying a code buys back the negatives it alone kept flagged
    and costs the positives it alone kept detected.
    """
    pos_of_code = {}
    neg_of_code = {}
    pos_remaining = []
    neg_remaining = []
    for codes, of_code, remaining in (
        (pos_codes, pos_of_code, pos_remaining),
        (neg_codes, neg_of_code, neg_remaining),
    ):
        for sample_codes in codes:
            distinct = set(sample_codes)
            remaining.append(len(distinct))
            idx = len(remaining) - 1
            for code in distinct:
                of_code.setdefault(code, []).append(idx)
    n_pos = len(pos_codes)
    n_neg = len(neg_codes)
    ordered = []
    used = set()
    codes = sorted(set(pos_of_code) | set(neg_of_code))
    while True:
        best_code = None
        best_gain = 0.0
        for code in codes:
            if code in used:
                continue
            gain = 0.0
            if n_neg:
                freed = sum(
                    1 for i in neg_of_code.get(code, ()) if neg_remaining[i] == 1
                )
                gain += _FP_WEIGHT * freed / float(n_neg)
            if n_pos:
                lost = sum(
                    1 for i in pos_of_code.get(code, ()) if pos_remaining[i] == 1
                )
                gain -= lost / float(n_pos)
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_code = code
        if best_code is None:
            break
        ordered.append(best_code)
        used.add(best_code)
        for i in pos_of_code.get(best_code, ()):
            pos_remaining[i] -= 1
        for i in neg_of_code.get(best_code, ()):
            neg_remaining[i] -= 1
    return ordered


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    pos_masks = {}
    neg_masks = {}
    pos_codes = []
    neg_codes = []
    for item in samples:
        codes = [int(raw) for raw in item["techniques"]]
        if int(item.get("y", 0)) == 1:
            bucket, bit = pos_masks, 1 << len(pos_codes)
            pos_codes.append(codes)
        else:
            bucket, bit = neg_masks, 1 << len(neg_codes)
            neg_codes.append(codes)
        for code in codes:
            bucket[code] = bucket.get(code, 0) | bit
    n_pos = len(pos_codes)
    n_neg = len(neg_codes)

    def exact_allow_quality(member):
        if n_pos:
            cov = 0
            for code in member:
                cov |= pos_masks.get(code, 0)
            recall = _popcount(cov) / float(n_pos)
        else:
            recall = 0.0
        if n_neg:
            flag = 0
            for code in member:
                flag |= neg_masks.get(code, 0)
            fpr = _popcount(flag) / float(n_neg)
        else:
            fpr = 0.0
        return recall - _FP_WEIGHT * fpr

    def flagged_by_deny(sample_codes, contains):
        for code in set(sample_codes):
            if not contains(code):
                return True
        return False

    def deny_quality(member_contains):
        recall = 0.0
        if n_pos:
            hits = sum(
                1 for codes in pos_codes if flagged_by_deny(codes, member_contains)
            )
            recall = hits / float(n_pos)
        fpr = 0.0
        if n_neg:
            hits = sum(
                1 for codes in neg_codes if flagged_by_deny(codes, member_contains)
            )
            fpr = hits / float(n_neg)
        return recall - _FP_WEIGHT * fpr

    def bloom_allow_quality(member, m, k):
        bits = bytearray((m + 7) // 8)
        for code in member:
            _bloom_add(bits, code, m, k)
        recall = 0.0
        if n_pos:
            cov = 0
            for code in member:
                cov |= pos_masks.get(code, 0)
            recall = _popcount(cov) / float(n_pos)
        fpr = 0.0
        if n_neg:
            hits = 0
            for codes in neg_codes:
                if any(_bloom_has(bits, code, m, k) for code in set(codes)):
                    hits += 1
            fpr = hits / float(n_neg)
        return recall - _FP_WEIGHT * fpr, bytes(bits)

    best_quality = -1.0
    best_model = None

    def consider(quality, model):
        nonlocal best_quality, best_model
        if quality > best_quality + 1e-12:
            best_quality = quality
            best_model = model

    # Allow-list candidates: flag when any code is in the set.
    allow = _allow_ranking(pos_masks, neg_masks, n_pos, n_neg)
    allow_explicit_ok = all(code <= _U16_MAX for code in allow)
    if allow_explicit_ok:
        n_list = min(len(allow), _MAX_KEEP)
        consider(
            exact_allow_quality(allow[:n_list]),
            {"mode": "allow", "keep": sorted(allow[:n_list])},
        )
    if len(allow) > _MAX_KEEP or not allow_explicit_ok:
        m = _BLOOM_BITS
        start = _MAX_KEEP if allow_explicit_ok else 0
        for prefix in range(start + 1, len(allow) + 1):
            k = _bloom_k(m, prefix)
            quality, bits = bloom_allow_quality(allow[:prefix], m, k)
            consider(
                quality,
                {"mode": "allow", "keep": [],
                 "bloom": {"m": m, "k": k, "bits": bits}},
            )

    # Deny-list candidates: flag when any code is outside the set.
    # This inverts the storage problem — when the telltale codes are
    # many but the benign shared codes are few, the deny set is the
    # compact side of the frontier.
    if n_neg:
        deny = _deny_ranking(pos_codes, neg_codes)
        deny_explicit_ok = all(code <= _U16_MAX for code in deny)
        if deny_explicit_ok:
            n_list = min(len(deny), _MAX_KEEP)
            deny_set = set(deny[:n_list])
            consider(
                deny_quality(deny_set.__contains__),
                {"mode": "deny", "keep": sorted(deny_set)},
            )
        if len(deny) > _MAX_KEEP or not deny_explicit_ok:
            m = _BLOOM_BITS
            start = _MAX_KEEP if deny_explicit_ok else 0
            for prefix in range(start + 1, len(deny) + 1):
                k = _bloom_k(m, prefix)
                bits = bytearray((m + 7) // 8)
                for code in deny[:prefix]:
                    _bloom_add(bits, code, m, k)
                member = set(deny[:prefix])

                def contains(code, bits=bytes(bits), k=k, m=m):
                    return _bloom_has(bits, code, m, k)

                consider(
                    deny_quality(contains),
                    {"mode": "deny", "keep": [],
                     "bloom": {"m": m, "k": k, "bits": bytes(bits)}},
                )

    if best_model is None:
        best_model = {"mode": "allow", "keep": sorted(allow[:_MAX_KEEP])}
    return best_model


def _bloom_model_score(model, queries, deny):
    bloom = model["bloom"]
    m = bloom["m"]
    k = bloom["k"]
    bits = bloom["bits"]
    out = []
    for query in queries:
        seen_member = False
        seen_outside = False
        for raw in query["techniques"]:
            if _bloom_has(bits, int(raw), m, k):
                seen_member = True
            else:
                seen_outside = True
        flag = seen_outside if deny else seen_member
        out.append(1.0 if flag else 0.0)
    return out


def score(model, queries):
    deny = model.get("mode") == "deny"
    if model.get("bloom"):
        return _bloom_model_score(model, queries, deny)
    keep = set(model["keep"])
    out = []
    for query in queries:
        seen_member = False
        seen_outside = False
        for raw in query["techniques"]:
            if int(raw) in keep:
                seen_member = True
            else:
                seen_outside = True
        flag = seen_outside if deny else seen_member
        out.append(1.0 if flag else 0.0)
    return out


def serialize(model):
    deny = model.get("mode") == "deny"
    bloom = model.get("bloom")
    if bloom:
        magic = _MAGIC_DENY_BLOOM if deny else _MAGIC_BLOOM
        return b"".join([
            magic,
            struct.pack("<B", bloom["k"]),
            struct.pack("<H", bloom["m"]),
            bloom["bits"],
        ])
    keep = model["keep"]
    magic = _MAGIC_DENY if deny else _MAGIC
    parts = [magic, struct.pack("<H", len(keep))]
    for code in keep:
        parts.append(struct.pack("<H", code))
    return b"".join(parts)


def deserialize(data):
    if len(data) < 6:
        raise ValueError("bad payload header")
    magic = data[:4]
    if magic in (_MAGIC_BLOOM, _MAGIC_DENY_BLOOM):
        if len(data) < 7:
            raise ValueError("bad payload header")
        (k,) = struct.unpack("<B", data[4:5])
        (m,) = struct.unpack("<H", data[5:7])
        if len(data) != 7 + (m + 7) // 8:
            raise ValueError("bad payload length")
        mode = "deny" if magic == _MAGIC_DENY_BLOOM else "allow"
        return {"mode": mode, "keep": [],
                "bloom": {"m": m, "k": k, "bits": data[7:]}}
    if magic not in (_MAGIC, _MAGIC_DENY):
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    if len(data) != 6 + count * 2:
        raise ValueError("bad payload length")
    mode = "deny" if magic == _MAGIC_DENY else "allow"
    if count == 0:
        return {"mode": mode, "keep": []}
    return {"mode": mode,
            "keep": list(struct.unpack("<" + "H" * count, data[6:]))}
