#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import re
import urllib.request
from typing import Dict, Iterable, List, Set, Tuple

import pyopenjtalk

from jp_prosody import PROSODY_SYMBOLS, pyopenjtalk_g2p_prosody


WORD_RE = re.compile(r"^[A-Z']+$")


def _levenshtein(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _read_tsv(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        return list(reader)


def _load_mapping(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            mapping[parts[0].upper()] = parts[1]
    return mapping


def _download_lines(url: str) -> List[str]:
    with urllib.request.urlopen(url) as resp:
        data = resp.read()
    return data.decode("latin-1").splitlines()


def _load_arpabet_dict(lines: Iterable[str]) -> Dict[str, List[str]]:
    entries: Dict[str, List[str]] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith(";;;") or line.startswith("#"):
            continue
        if " #" in line:
            line = re.sub(r"\s+#.*$", "", line)
        parts = line.split()
        if len(parts) < 2:
            continue
        word = parts[0]
        phones = parts[1:]
        base = re.sub(r"\(\d+\)$", "", word).upper()
        if not WORD_RE.match(base):
            continue
        if base in entries:
            continue
        entries[base] = phones
    return entries


def _arpabet_to_ipa_and_stress(
    phones: List[str], mapping: Dict[str, str]
) -> Tuple[List[str], List[str]] | Tuple[None, None]:
    ipa_tokens: List[str] = []
    stress_tokens: List[str] = []
    for phone in phones:
        phone = phone.upper()
        stress_digit = None
        key = phone
        match = re.match(r"^([A-Z]+)([012])$", phone)
        if match:
            base = match.group(1)
            stress_digit = match.group(2)
            if phone not in mapping:
                key = base
        if key not in mapping:
            return None, None
        ipa_tokens.append(mapping[key])
        if stress_digit is not None:
            stress_tokens.append(stress_digit)
    return ipa_tokens, stress_tokens


def _prosody_indices(tokens: List[str], symbols: Set[str]) -> Set[Tuple[int, str]]:
    return {(i, tok) for i, tok in enumerate(tokens) if tok in symbols}


def _eval_per(ref: List[List[str]], hyp: List[List[str]]) -> Tuple[float, int, int]:
    total_dist = 0
    total_len = 0
    for r, h in zip(ref, hyp):
        total_dist += _levenshtein(r, h)
        total_len += len(r)
    per = total_dist / total_len if total_len else 0.0
    return per, total_dist, total_len


def _eval_stress(ref: List[List[str]], hyp: List[List[str]]) -> Tuple[float, float]:
    total_dist = 0
    total_len = 0
    for r, h in zip(ref, hyp):
        total_dist += _levenshtein(r, h)
        total_len += len(r)
    ser = total_dist / total_len if total_len else 0.0
    return ser, 1.0 - ser


def _eval_prosody(ref: List[List[str]], hyp: List[List[str]]) -> Tuple[float, float, float]:
    symbols = set(PROSODY_SYMBOLS)
    tp = fp = fn = 0
    for r, h in zip(ref, hyp):
        r_set = _prosody_indices(r, symbols)
        h_set = _prosody_indices(h, symbols)
        tp += len(r_set & h_set)
        fp += len(h_set - r_set)
        fn += len(r_set - h_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return f1, precision, recall


def _build_en_predictions(
    rows: List[dict],
    mapping: Dict[str, str],
    cmu_dict: Dict[str, List[str]],
    mfa_dict: Dict[str, List[str]],
) -> Tuple[List[List[str]], List[List[str]]]:
    phones_out: List[List[str]] = []
    stress_out: List[List[str]] = []
    for row in rows:
        word = row["grapheme"].upper()
        phones = cmu_dict.get(word) or mfa_dict.get(word)
        if not phones:
            raise SystemExit(f"Missing pronunciation for: {word}")
        ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(phones, mapping)
        if ipa_tokens is None or stress_tokens is None:
            raise SystemExit(f"Missing ARPAbet mapping for: {word}")
        phones_out.append(ipa_tokens)
        stress_out.append(stress_tokens)
    return phones_out, stress_out


def _build_ja_predictions(rows: List[dict]) -> Tuple[List[List[str]], List[List[str]]]:
    phones_out: List[List[str]] = []
    prosody_out: List[List[str]] = []
    for row in rows:
        text = row["grapheme"]
        prosody = pyopenjtalk_g2p_prosody(text)
        phones = [t for t in prosody if t not in PROSODY_SYMBOLS]
        phones_out.append(phones)
        prosody_out.append(prosody)
    return phones_out, prosody_out


def _write_report(
    path: str,
    en_per: float,
    en_ser: float,
    en_acc: float,
    ja_per: float,
    ja_f1: float,
    ja_p: float,
    ja_r: float,
    en_count: int,
    ja_count: int,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    today = dt.date.today().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ベースライン評価結果（辞書/pyopenjtalk）\n\n")
        f.write(f"作成日: {today}\n\n")
        f.write("## 注意事項\n")
        f.write("- 英語: CMUdict + MFA辞書による **辞書オラクル** ベースライン\n")
        f.write("- 日本語: pyopenjtalk による **辞書準拠** ベースライン\n\n")
        f.write("## 英語（EN）\n")
        f.write(f"- 評価件数: {en_count}\n")
        f.write(f"- PER: {en_per:.6f}\n")
        f.write(f"- Stress Error Rate: {en_ser:.6f}\n")
        f.write(f"- Stress Accuracy: {en_acc:.6f}\n\n")
        f.write("## 日本語（JA）\n")
        f.write(f"- 評価件数: {ja_count}\n")
        f.write(f"- PER: {ja_per:.6f}\n")
        f.write(f"- Prosody F1: {ja_f1:.6f} (P={ja_p:.6f}, R={ja_r:.6f})\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run baseline evaluation.")
    ap.add_argument("--en-ref", default="data/eval/en_test.tsv", help="EN ref TSV")
    ap.add_argument("--ja-ref", default="data/eval/ja_test.tsv", help="JA ref TSV")
    ap.add_argument(
        "--cmudict-url",
        default="https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict",
        help="CMUdict raw URL",
    )
    ap.add_argument(
        "--mfa-url",
        default="https://raw.githubusercontent.com/MontrealCorpusTools/mfa-models/main/dictionary/english/us_arpa/english_us_arpa.dict",
        help="MFA English US ARPA dictionary URL",
    )
    ap.add_argument(
        "--mapping",
        default="configs/arpabet_to_ipa.tsv",
        help="ARPAbet to IPA mapping TSV",
    )
    ap.add_argument(
        "--report",
        default="docs/eval/baseline_results.md",
        help="Report output path",
    )
    args = ap.parse_args()

    mapping = _load_mapping(args.mapping)
    cmu_dict = _load_arpabet_dict(_download_lines(args.cmudict_url))
    mfa_dict = _load_arpabet_dict(_download_lines(args.mfa_url))

    en_rows = _read_tsv(args.en_ref)
    ja_rows = _read_tsv(args.ja_ref)

    en_ref_phones = [r["phones"].split() for r in en_rows]
    en_ref_stress = [r["prosody_or_stress"].split() for r in en_rows]
    en_hyp_phones, en_hyp_stress = _build_en_predictions(
        en_rows, mapping, cmu_dict, mfa_dict
    )
    en_per, _, _ = _eval_per(en_ref_phones, en_hyp_phones)
    en_ser, en_acc = _eval_stress(en_ref_stress, en_hyp_stress)

    ja_ref_phones = [r["phones"].split() for r in ja_rows]
    ja_ref_prosody = [r["prosody_or_stress"].split() for r in ja_rows]
    ja_hyp_phones, ja_hyp_prosody = _build_ja_predictions(ja_rows)
    ja_per, _, _ = _eval_per(ja_ref_phones, ja_hyp_phones)
    ja_f1, ja_p, ja_r = _eval_prosody(ja_ref_prosody, ja_hyp_prosody)

    _write_report(
        args.report,
        en_per,
        en_ser,
        en_acc,
        ja_per,
        ja_f1,
        ja_p,
        ja_r,
        len(en_rows),
        len(ja_rows),
    )

    print(f"Wrote report to {args.report}")


if __name__ == "__main__":
    main()
