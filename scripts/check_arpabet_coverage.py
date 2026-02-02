#!/usr/bin/env python3
import argparse
import datetime as dt
import os
import re
import urllib.request
from typing import Dict, Iterable, List, Set, Tuple


WORD_RE = re.compile(r"^[A-Z']+$")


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


def _collect_tokens(dicts: Iterable[Dict[str, List[str]]]) -> Set[str]:
    tokens: Set[str] = set()
    for d in dicts:
        for phones in d.values():
            tokens.update(p.upper() for p in phones)
    return tokens


def _coverage(tokens: Set[str], mapping: Dict[str, str]) -> Tuple[Set[str], Set[str]]:
    missing: Set[str] = set()
    resolved: Set[str] = set()
    for tok in tokens:
        if tok in mapping:
            resolved.add(tok)
            continue
        m = re.match(r"^([A-Z]+)([012])$", tok)
        if m and m.group(1) in mapping:
            resolved.add(tok)
            continue
        missing.add(tok)
    return resolved, missing


def _write_report(
    path: str,
    total_tokens: int,
    missing: Set[str],
    present: Set[str],
    cmu_count: int,
    mfa_count: int,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    today = dt.date.today().isoformat()
    missing_list = " ".join(sorted(missing)) if missing else "(なし)"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ARPAbet → IPA 変換表 カバレッジレポート\n\n")
        f.write(f"作成日: {today}\n\n")
        f.write("## 検証対象\n")
        f.write("- `configs/arpabet_to_ipa.tsv`\n\n")
        f.write("## 検証辞書\n")
        f.write("- CMUdict\n")
        f.write("- MFA English US ARPA dictionary\n\n")
        f.write("## 結果サマリー\n")
        f.write(f"- CMUdict語彙数: {cmu_count}\n")
        f.write(f"- MFA語彙数: {mfa_count}\n")
        f.write(f"- 収集ARPAbetトークン数: {total_tokens}\n")
        f.write(f"- 変換可能トークン数: {len(present)}\n")
        f.write(f"- 未対応トークン数: {len(missing)}\n\n")
        f.write("## 未対応トークン\n")
        f.write(f"- {missing_list}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Check ARPAbet mapping coverage.")
    ap.add_argument(
        "--mapping",
        default="configs/arpabet_to_ipa.tsv",
        help="ARPAbet to IPA mapping TSV",
    )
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
        "--report",
        default="docs/specs/arpabet_mapping_report.md",
        help="Report output path",
    )
    args = ap.parse_args()

    mapping = _load_mapping(args.mapping)
    cmu_lines = _download_lines(args.cmudict_url)
    mfa_lines = _download_lines(args.mfa_url)
    cmu_dict = _load_arpabet_dict(cmu_lines)
    mfa_dict = _load_arpabet_dict(mfa_lines)
    tokens = _collect_tokens([cmu_dict, mfa_dict])
    present, missing = _coverage(tokens, mapping)

    _write_report(
        args.report, len(tokens), missing, present, len(cmu_dict), len(mfa_dict)
    )
    if missing:
        print("Missing tokens:", " ".join(sorted(missing)))
    else:
        print("All tokens covered.")


if __name__ == "__main__":
    main()
