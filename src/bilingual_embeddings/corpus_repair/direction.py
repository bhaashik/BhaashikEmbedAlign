"""Conservative direction warnings for closely related Devanagari languages."""

from copy import deepcopy
import re
import unicodedata

_MARKERS = {
    "hin": "है हैं था थी थे हुए हुआ होती होता रही रहे रहा को नहीं लेकिन इसके उन्होंने उसकी उनके उसने मुझे हमें उन्हें और मैंने में की द्वारा यह वह लिए गया गई",
    "bho": "बा बाड़े बाड़न बानी बाड़ू बाड़ें बाड़ऽ बाटे रहल रहलन रहली रहले रहुवे हऽ हवे नइखे नइखन ना कइल कइले भइल गइल गइलन गइले अइसन रउआ ई एगो ऊ हमनी ओकर ओह एह आ अउरी बाकिर जवन जेकर लइका",
    "mai": "अछि छथि छल छलाह छलनि छैक छै रहथि नहि लेल एहिठाम एहि सेहो मुदा ओहि हुनका हुनकर आओर सँ केँ कें जकाँ जकर कएल गेल भेल बैसल ई जे अपन कहैत तऽ",
    "mag": "हइ हई हथिन हथी हईं हलई हल हइन हलइ रहई हलथिन हिअई ओकर इ उ अउर आउ एही एगो लगल गेलइ करऽ हईथ",
}


def words(text):
    return set(re.findall(r"[ऀ-ॣॱ-ॿ]+", unicodedata.normalize("NFC", text)))


MARKERS = {lang: words(value) for lang, value in _MARKERS.items()}


def evidence(row):
    src, tgt = (row.get(side + "_lang", "").split("_")[0] for side in ("source", "target"))
    if "hin" not in (src, tgt) or src == tgt or not {src, tgt} <= MARKERS.keys():
        return None
    source, target = words(row["source"]), words(row["target"])

    def vote(text, expected, other):
        return len(text & MARKERS[expected]) - len(text & MARKERS[other])

    return vote(source, src, tgt), vote(target, tgt, src)


def pair(row):
    return "-".join(row[k + "_lang"].split("_")[0] for k in ("source", "target"))


def classify(a, b, threshold):
    if threshold is not None and a * b > 0 and abs(a + b) >= threshold:
        return "expected" if a > 0 else "reversed"
    return "mixed" if a * b < 0 else "uncertain"


def annotate(rows, profile=None):
    """Flag conflicting, reversed and indeterminate pairs without rewriting language tags."""
    result = deepcopy(rows)
    for r in result:
        votes = evidence(r)
        if votes is None:
            continue
        a, b = votes
        limit = 3
        if profile is not None:
            if profile["format"] != "direction/1" or pair(r) not in profile["pairs"]:
                raise ValueError("Missing direction calibration for " + pair(r))
            limit = profile["pairs"][pair(r)]["threshold"]
            if limit is not None and (type(limit) != int or limit < 2):
                raise ValueError("Invalid calibrated threshold")
        label = classify(a, b, limit)
        info = r["parallel"]
        info["direction"] = dict(
            label=label, source_vote=a, target_vote=b, method="markers-v1"
        )
        if profile is not None:
            info["direction"].update(threshold=limit, profile_sha256=profile.get("sha256"))
        flags = [f for f in info["flags"] if not f.startswith("direction-")]
        if label != "expected":
            flags.append("direction-" + label)
        info["flags"] = sorted(set(flags))
    return result
