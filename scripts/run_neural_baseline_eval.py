#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import re
from typing import Dict, List, Sequence, Set, Tuple

from jp_prosody import PROSODY_SYMBOLS, pyopenjtalk_g2p_prosody


ARPABET_VOWELS = {
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "EH",
    "ER",
    "EY",
    "IH",
    "IY",
    "OW",
    "OY",
    "UH",
    "UW",
    "AX",
    "AXR",
    "IX",
    "UX",
}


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


def _arpabet_to_ipa_and_stress(
    phones: Sequence[str], mapping: Dict[str, str]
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


def _prosody_indices(tokens: List[str], symbols: Set[str]) -> Set[Tuple[int, str]]:
    return {(i, tok) for i, tok in enumerate(tokens) if tok in symbols}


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


def _run_g2p_en(
    rows: List[dict], mapping: Dict[str, str]
) -> Tuple[Tuple[float, float, float] | None, int, str | None]:
    try:
        from g2p_en import G2p
    except Exception as exc:
        return None, 0, f"import failed: {exc}"

    try:
        import nltk

        for pkg in (
            "averaged_perceptron_tagger_eng",
            "averaged_perceptron_tagger",
            "punkt",
        ):
            nltk.download(pkg, quiet=True)
    except Exception:
        pass

    g2p = G2p()
    valid_re = re.compile(r"^[A-Z]+[012]?$")
    failed = 0
    ref_phones: List[List[str]] = []
    ref_stress: List[List[str]] = []
    hyp_phones: List[List[str]] = []
    hyp_stress: List[List[str]] = []
    for row in rows:
        word = row["grapheme"]
        arpabet = [t for t in g2p(word) if valid_re.match(t)]
        ipa_tokens, stress_tokens = _arpabet_to_ipa_and_stress(arpabet, mapping)
        if ipa_tokens is None or stress_tokens is None:
            failed += 1
            continue
        ref_phones.append(row["phones"].split())
        ref_stress.append(row["prosody_or_stress"].split())
        hyp_phones.append(ipa_tokens)
        hyp_stress.append(stress_tokens)

    if not hyp_phones:
        return None, failed, "no valid outputs"
    per, _, _ = _eval_per(ref_phones, hyp_phones)
    ser, acc = _eval_stress(ref_stress, hyp_stress)
    return (per, ser, acc), failed, None


def _build_ipa_tokenizer(mapping: Dict[str, str]) -> Tuple[List[str], Set[str]]:
    tokens = set(mapping.values())
    # Strip empty tokens if any
    tokens = {t for t in tokens if t}
    # Sort by length for greedy match
    sorted_tokens = sorted(tokens, key=len, reverse=True)
    vowel_tokens = {mapping[k] for k in mapping if re.match(r"^[A-Z]+$", k) and k in ARPABET_VOWELS}
    return sorted_tokens, vowel_tokens


def _tokenize_openphonemizer(
    text: str, ipa_tokens: List[str], vowel_tokens: Set[str]
) -> Tuple[List[str], List[str]]:
    s = text.replace(" ", "")
    s = s.replace("ː", "").replace("ˑ", "")
    tokens: List[str] = []
    stress_seq: List[str] = []
    pending_stress: str | None = None
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "-":
            i += 1
            continue
        if ch in ("ˈ", "ˌ"):
            pending_stress = "1" if ch == "ˈ" else "2"
            i += 1
            continue
        match = None
        for tok in ipa_tokens:
            if s.startswith(tok, i):
                match = tok
                break
        if match is None:
            match = ch

        # normalize tokens to target IPA set
        if match == "ɡ":
            match = "g"
        elif match == "ᵻ":
            match = "ɨ"
        elif match == "e":
            match = "eɪ"
        elif match == "o":
            match = "oʊ"
        elif match == "ɐ":
            match = "ʌ" if pending_stress else "ə"
        elif match == "ɜ":
            match = "ɝ" if pending_stress else "ɚ"

        tokens.append(match)
        if match in vowel_tokens:
            stress_seq.append(pending_stress or "0")
            pending_stress = None
        i += len(match)
    return tokens, stress_seq


def _run_openphonemizer(
    rows: List[dict], mapping: Dict[str, str]
) -> Tuple[Tuple[float, float, float] | None, int, str | None]:
    try:
        import torch
        from dp.preprocessing.text import LanguageTokenizer, Preprocessor, SequenceTokenizer
        from openphonemizer import OpenPhonemizer
    except Exception as exc:
        return None, 0, f"import failed: {exc}"

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([Preprocessor, LanguageTokenizer, SequenceTokenizer])

    try:
        phonemizer = OpenPhonemizer(disable_gpu=True)
    except Exception as exc:
        return None, 0, f"model load failed: {exc}"

    ipa_tokens, vowel_tokens = _build_ipa_tokenizer(mapping)

    failed = 0
    ref_phones: List[List[str]] = []
    ref_stress: List[List[str]] = []
    hyp_phones: List[List[str]] = []
    hyp_stress: List[List[str]] = []
    for row in rows:
        word = row["grapheme"]
        try:
            ipa = phonemizer(word)
        except Exception:
            failed += 1
            continue
        phones, stress = _tokenize_openphonemizer(ipa, ipa_tokens, vowel_tokens)
        ref_phones.append(row["phones"].split())
        ref_stress.append(row["prosody_or_stress"].split())
        hyp_phones.append(phones)
        hyp_stress.append(stress)

    if not hyp_phones:
        return None, failed, "no valid outputs"
    per, _, _ = _eval_per(ref_phones, hyp_phones)
    ser, acc = _eval_stress(ref_stress, hyp_stress)
    return (per, ser, acc), failed, None


def _run_ja_marine(
    rows: List[dict],
) -> Tuple[Tuple[float, float, float, float] | None, int, str | None, List[Tuple[str, str]]]:
    failed = 0
    failures: List[Tuple[str, str]] = []
    ref_phones: List[List[str]] = []
    ref_prosody: List[List[str]] = []
    hyp_phones: List[List[str]] = []
    hyp_prosody: List[List[str]] = []
    for row in rows:
        text = row["grapheme"]
        try:
            prosody = pyopenjtalk_g2p_prosody(text, run_marine=True)
        except Exception:
            failed += 1
            failures.append((text, "exception"))
            continue
        phones = [t for t in prosody if t not in PROSODY_SYMBOLS]
        if not phones:
            failed += 1
            failures.append((text, "empty"))
            continue
        ref_phones.append(row["phones"].split())
        ref_prosody.append(row["prosody_or_stress"].split())
        hyp_phones.append(phones)
        hyp_prosody.append(prosody)

    if not hyp_phones:
        return None, failed, "no valid outputs", failures
    per, _, _ = _eval_per(ref_phones, hyp_phones)
    f1, p, r = _eval_prosody(ref_prosody, hyp_prosody)
    return (per, f1, p, r), failed, None, failures


def _write_report(
    path: str,
    en_count: int,
    ja_count: int,
    g2p_en_result: Tuple[float, float, float] | None,
    g2p_en_failed: int,
    g2p_en_note: str | None,
    openphonemizer_result: Tuple[float, float, float] | None,
    openphonemizer_failed: int,
    openphonemizer_note: str | None,
    marine_result: Tuple[float, float, float, float] | None,
    marine_failed: int,
    marine_note: str | None,
    marine_failures_path: str | None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    today = dt.date.today().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ニューラルG2P ベースライン評価\n\n")
        f.write(f"作成日: {today}\n\n")
        f.write("## 対象\n")
        f.write("- 英語: g2p_en / OpenPhonemizer（利用可能なら）\n")
        f.write("- 日本語: pyopenjtalk + marine（利用可能なら）\n\n")
        f.write("## 英語（EN）\n")
        f.write(f"- 評価件数: {en_count}\n")
        if g2p_en_result:
            per, ser, acc = g2p_en_result
            f.write(f"- g2p_en PER: {per:.6f}\n")
            f.write(f"- g2p_en Stress Error Rate: {ser:.6f}\n")
            f.write(f"- g2p_en Stress Accuracy: {acc:.6f}\n")
            f.write(f"- g2p_en 失敗件数: {g2p_en_failed}\n")
        else:
            f.write("- g2p_en: 取得失敗\n")
            if g2p_en_note:
                f.write(f"- 失敗理由: {g2p_en_note}\n")
        if openphonemizer_result:
            per, ser, acc = openphonemizer_result
            f.write(f"- OpenPhonemizer PER: {per:.6f}\n")
            f.write(f"- OpenPhonemizer Stress Error Rate: {ser:.6f}\n")
            f.write(f"- OpenPhonemizer Stress Accuracy: {acc:.6f}\n")
            f.write(f"- OpenPhonemizer 失敗件数: {openphonemizer_failed}\n")
            f.write("- 注: IPAトークナイズはARPAbet由来の記号セットで近似\n")
        else:
            f.write("- OpenPhonemizer: 取得失敗\n")
            if openphonemizer_note:
                f.write(f"- 失敗理由: {openphonemizer_note}\n")
        f.write("\n## 日本語（JA）\n")
        f.write(f"- 評価件数: {ja_count}\n")
        if marine_result:
            per, f1, p, r = marine_result
            f.write(f"- marine PER: {per:.6f}\n")
            f.write(f"- marine Prosody F1: {f1:.6f} (P={p:.6f}, R={r:.6f})\n")
            f.write(f"- marine 失敗件数: {marine_failed}\n")
            if marine_failures_path and marine_failed:
                f.write(f"- 失敗一覧: {marine_failures_path}\n")
        else:
            f.write("- marine: 取得失敗\n")
            if marine_note:
                f.write(f"- 失敗理由: {marine_note}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run neural G2P baseline evaluation.")
    ap.add_argument("--en-ref", default="data/eval/en_test.tsv", help="EN ref TSV")
    ap.add_argument("--ja-ref", default="data/eval/ja_test.tsv", help="JA ref TSV")
    ap.add_argument(
        "--mapping",
        default="configs/arpabet_to_ipa.tsv",
        help="ARPAbet to IPA mapping TSV",
    )
    ap.add_argument(
        "--report",
        default="docs/eval/neural_baseline_results.md",
        help="Report output path",
    )
    ap.add_argument(
        "--marine-failures",
        default="docs/eval/marine_failures.tsv",
        help="Write marine failure list to this path",
    )
    args = ap.parse_args()

    mapping = _load_mapping(args.mapping)

    en_rows = _read_tsv(args.en_ref)
    ja_rows = _read_tsv(args.ja_ref)

    # g2p_en
    g2p_en_result, g2p_en_failed, g2p_en_note = _run_g2p_en(en_rows, mapping)

    # OpenPhonemizer
    open_result, open_failed, open_note = _run_openphonemizer(en_rows, mapping)

    # Japanese marine
    marine_result, marine_failed, marine_note, marine_failures = _run_ja_marine(ja_rows)

    if args.marine_failures:
        os.makedirs(os.path.dirname(args.marine_failures), exist_ok=True)
        with open(args.marine_failures, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["grapheme", "reason"])
            for text, reason in marine_failures:
                writer.writerow([text, reason])

    _write_report(
        args.report,
        len(en_rows),
        len(ja_rows),
        g2p_en_result,
        g2p_en_failed,
        g2p_en_note,
        open_result,
        open_failed,
        open_note,
        marine_result,
        marine_failed,
        marine_note,
        args.marine_failures,
    )
    print(f"Wrote report to {args.report}")


if __name__ == "__main__":
    main()
