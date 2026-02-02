import re
from typing import List

import pyopenjtalk


PROSODY_SYMBOLS = "^$?_#[]"


def _numeric_feature_by_regex(regex: str, s: str) -> int:
    match = re.search(regex, s)
    if match is None:
        return -50
    return int(match.group(1))


def _extract_fullcontext_label(text: str, run_marine: bool = False):
    if hasattr(pyopenjtalk, "make_label"):
        return pyopenjtalk.make_label(pyopenjtalk.run_frontend(text, run_marine=run_marine))
    return pyopenjtalk.run_frontend(text, run_marine=run_marine)[1]


def pyopenjtalk_g2p_prosody(
    text: str, drop_unvoiced_vowels: bool = True, run_marine: bool = False
) -> List[str]:
    labels = _extract_fullcontext_label(text, run_marine=run_marine)
    n_labels = len(labels)

    phones: List[str] = []
    for idx in range(n_labels):
        lab_curr = labels[idx]

        # current phoneme
        p3 = re.search(r"-(.*?)\+", lab_curr).group(1)

        # deal unvoiced vowels as normal vowels
        if drop_unvoiced_vowels and p3 in "AEIOU":
            p3 = p3.lower()

        # deal with sil at the beginning and the end of text
        if p3 == "sil":
            if idx == 0:
                phones.append("^")
            elif idx == n_labels - 1:
                # check question form or not
                e3 = _numeric_feature_by_regex(r"!(\d+)_", lab_curr)
                if e3 == 0:
                    phones.append("$")
                elif e3 == 1:
                    phones.append("?")
            continue
        if p3 == "pau":
            phones.append("_")
            continue

        phones.append(p3)

        # accent type and position info (forward or backward)
        a1 = _numeric_feature_by_regex(r"/A:([0-9\-]+)\+", lab_curr)
        a2 = _numeric_feature_by_regex(r"\+(\d+)\+", lab_curr)
        a3 = _numeric_feature_by_regex(r"\+(\d+)/", lab_curr)

        # number of mora in accent phrase
        f1 = _numeric_feature_by_regex(r"/F:(\d+)_", lab_curr)

        a2_next = _numeric_feature_by_regex(r"\+(\d+)\+", labels[idx + 1])
        # accent phrase border
        if a3 == 1 and a2_next == 1 and p3 in "aeiouAEIOUNcl":
            phones.append("#")
        # pitch falling
        elif a1 == 0 and a2_next == a2 + 1 and a2 != f1:
            phones.append("]")
        # pitch rising
        elif a2 == 1 and a2_next == 2:
            phones.append("[")

    return phones
