#!/usr/bin/env python3
"""
Clean ambiguous kanji from training data.

Removes or flags samples containing kanji with multiple common readings
that may cause model confusion during training.
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Kanji with multiple common readings that cause confusion
# Format: {kanji: [list of common readings]}
AMBIGUOUS_KANJI: Dict[str, List[str]] = {
    # Most problematic - very different kun/on readings
    "生": ["なま", "い", "う", "は", "き", "せい", "しょう"],
    "行": ["い", "ゆ", "おこな", "ぎょう", "こう", "あん"],
    "下": ["した", "しも", "もと", "くだ", "さ", "お", "か", "げ"],
    "上": ["うえ", "うわ", "かみ", "あ", "のぼ", "じょう", "しょう"],
    "分": ["わ", "ぶん", "ふん", "ぶ"],
    "大": ["おお", "だい", "たい"],
    "小": ["こ", "ちい", "しょう"],
    "中": ["なか", "ちゅう", "じゅう"],
    "内": ["うち", "ない", "だい"],
    "外": ["そと", "ほか", "げ", "がい"],
    "重": ["おも", "かさ", "え", "じゅう", "ちょう"],
    "長": ["なが", "ちょう", "おさ"],
    "明": ["あ", "あか", "めい", "みょう", "みん"],
    "間": ["あいだ", "ま", "かん", "けん"],
    "物": ["もの", "ぶつ", "もつ"],
    "人": ["ひと", "じん", "にん"],
    "日": ["ひ", "か", "にち", "じつ"],
    "月": ["つき", "がつ", "げつ"],
    "年": ["とし", "ねん"],
    "金": ["かね", "きん", "こん", "かな"],
    "本": ["もと", "ほん"],
    "東": ["ひがし", "とう", "あずま"],
    "西": ["にし", "せい", "さい"],
    "南": ["みなみ", "なん", "な"],
    "北": ["きた", "ほく", "ほっ"],
    "山": ["やま", "さん", "ざん"],
    "川": ["かわ", "せん", "がわ"],
    "田": ["た", "だ", "でん"],
    "林": ["はやし", "りん"],
    "森": ["もり", "しん"],
    "木": ["き", "もく", "ぼく", "こ"],
    "花": ["はな", "か", "け"],
    "草": ["くさ", "そう"],
    "風": ["かぜ", "ふう", "ふ"],
    "雨": ["あめ", "う"],
    "雪": ["ゆき", "せつ"],
    "雲": ["くも", "うん"],
    "空": ["そら", "から", "くう", "あ"],
    "海": ["うみ", "かい"],
    "石": ["いし", "せき", "しゃく", "こく"],
    "土": ["つち", "ど", "と"],
    "火": ["ひ", "か", "ほ"],
    "水": ["みず", "すい"],
    "手": ["て", "しゅ", "た"],
    "足": ["あし", "た", "そく"],
    "目": ["め", "もく", "ぼく"],
    "耳": ["みみ", "じ", "に"],
    "口": ["くち", "こう", "く"],
    "心": ["こころ", "しん", "ごころ"],
    "頭": ["あたま", "とう", "ず", "かしら", "がしら"],
    "声": ["こえ", "せい", "しょう"],
    "音": ["おと", "おん", "いん", "ね"],
    "色": ["いろ", "しょく", "しき"],
    "白": ["しろ", "しら", "はく", "びゃく"],
    "黒": ["くろ", "こく"],
    "赤": ["あか", "せき", "しゃく"],
    "青": ["あお", "せい", "しょう"],
    "入": ["い", "はい", "にゅう", "じゅ"],
    "出": ["で", "だ", "しゅつ", "すい"],
    "立": ["た", "りつ", "りゅう"],
    "見": ["み", "けん"],
    "聞": ["き", "ぶん", "もん"],
    "言": ["い", "こと", "げん", "ごん"],
    "話": ["はな", "はなし", "わ"],
    "読": ["よ", "どく", "とく", "とう"],
    "書": ["か", "しょ"],
    "食": ["た", "く", "しょく", "じき"],
    "飲": ["の", "いん", "おん"],
    "作": ["つく", "さく", "さ"],
    "走": ["はし", "そう"],
    "歩": ["ある", "あゆ", "ほ", "ふ", "ぶ"],
    "動": ["うご", "どう"],
    "止": ["と", "や", "し"],
    "開": ["あ", "ひら", "かい"],
    "閉": ["し", "と", "へい"],
    "持": ["も", "じ"],
    "取": ["と", "しゅ"],
    "置": ["お", "ち"],
    "送": ["おく", "そう"],
    "受": ["う", "じゅ"],
    "切": ["き", "せつ", "きり", "ぎり"],
    "合": ["あ", "ごう", "がっ", "かっ"],
    "会": ["あ", "かい", "え"],
    "集": ["あつ", "しゅう"],
    "始": ["はじ", "し"],
    "終": ["お", "しゅう"],
    "通": ["とお", "かよ", "つう"],
    "道": ["みち", "どう", "とう"],
    "場": ["ば", "じょう"],
    "所": ["ところ", "しょ", "じょ"],
    "家": ["いえ", "や", "か", "け"],
    "室": ["むろ", "しつ"],
    "店": ["みせ", "てん"],
    "屋": ["や", "おく"],
    "国": ["くに", "こく", "ごく"],
    "市": ["いち", "し"],
    "町": ["まち", "ちょう"],
    "村": ["むら", "そん"],
    "地": ["ち", "じ"],
    "方": ["かた", "ほう"],
    "形": ["かたち", "かた", "けい", "ぎょう"],
    "様": ["さま", "よう"],
    "体": ["からだ", "たい", "てい"],
    "力": ["ちから", "りょく", "りき"],
    "気": ["き", "け"],
    "元": ["もと", "げん", "がん"],
    "光": ["ひかり", "こう"],
    "正": ["ただ", "まさ", "せい", "しょう"],
    "当": ["あ", "とう"],
    "理": ["ことわり", "り"],
    "安": ["やす", "あん"],
    "全": ["まった", "ぜん"],
    "新": ["あたら", "あら", "にい", "しん"],
    "古": ["ふる", "こ"],
    "近": ["ちか", "きん", "こん"],
    "遠": ["とお", "えん", "おん"],
    "早": ["はや", "そう", "さっ"],
    "速": ["はや", "そく"],
    "高": ["たか", "こう"],
    "低": ["ひく", "てい"],
    "強": ["つよ", "きょう", "ごう"],
    "弱": ["よわ", "じゃく"],
    "多": ["おお", "た"],
    "少": ["すく", "すこ", "しょう"],
    "良": ["よ", "りょう"],
    "悪": ["わる", "あく", "お"],
    "美": ["うつく", "び", "み"],
    "楽": ["たの", "らく", "がく"],
    "苦": ["くる", "にが", "く"],
    "難": ["むずか", "かた", "なん"],
    "易": ["やさ", "い", "えき"],
    "変": ["か", "へん"],
    "同": ["おな", "どう"],
    "別": ["わか", "べつ"],
    "特": ["とく"],
    "初": ["はじ", "はつ", "うい", "そ", "しょ"],
    "最": ["もっと", "さい"],
    "後": ["あと", "のち", "うし", "ご", "こう"],
    "前": ["まえ", "ぜん", "せん"],
    "次": ["つぎ", "つ", "じ", "し"],
    "回": ["まわ", "かい", "え"],
    "度": ["たび", "ど", "と"],
    "番": ["ばん", "つがい"],
    "号": ["ごう"],
    "点": ["てん", "ぼち"],
    "数": ["かず", "すう", "す", "かぞ"],
    "量": ["りょう", "はか"],
    "部": ["ぶ", "べ"],
    "面": ["おも", "おもて", "つら", "めん"],
    "側": ["かわ", "がわ", "そば", "そく"],
    "主": ["ぬし", "おも", "しゅ", "す"],
    "者": ["もの", "しゃ", "じゃ"],
    "員": ["いん"],
    "具": ["ぐ"],
    "代": ["か", "よ", "しろ", "だい", "たい"],
    "例": ["たと", "れい"],
    "法": ["のり", "ほう", "ほっ", "はっ"],
    "式": ["しき"],
    "定": ["さだ", "てい", "じょう"],
    "決": ["き", "けつ"],
    "発": ["はつ", "ほつ", "た"],
    "表": ["おもて", "あらわ", "ひょう"],
    "現": ["あらわ", "げん"],
    "来": ["く", "き", "こ", "らい"],
    "使": ["つか", "し"],
    "利": ["き", "り"],
    "便": ["たよ", "べん", "びん"],
    "用": ["もち", "よう"],
    "要": ["い", "かなめ", "よう"],
    "必": ["かなら", "ひつ"],
    "可": ["か", "べ"],
    "能": ["のう"],
    "成": ["な", "せい", "じょう"],
    "功": ["こう", "く"],
    "失": ["うしな", "しつ"],
    "得": ["え", "う", "とく"],
    "勝": ["か", "まさ", "しょう"],
    "負": ["ま", "お", "ふ"],
    "戦": ["たたか", "いくさ", "せん"],
    "争": ["あらそ", "そう"],
    "平": ["たい", "ひら", "へい", "びょう"],
    "和": ["やわ", "なご", "わ"],
    "愛": ["あい", "まな", "いと", "お", "め"],
    "好": ["す", "この", "こう"],
    "親": ["おや", "した", "しん"],
    "友": ["とも", "ゆう"],
    "交": ["まじ", "か", "こう"],
    "付": ["つ", "ふ"],
    "関": ["せき", "かん", "かか"],
    "係": ["かか", "けい"],
    "連": ["つ", "つら", "れん"],
    "続": ["つづ", "ぞく", "しょく"],
    "共": ["とも", "きょう"],
    "協": ["きょう"],
    "助": ["たす", "すけ", "じょ"],
    "支": ["ささ", "し"],
    "配": ["くば", "はい"],
    "調": ["しら", "ととの", "ちょう"],
    "査": ["さ"],
    "検": ["けん"],
    "試": ["ため", "こころ", "し"],
    "験": ["けん", "げん"],
    "研": ["と", "けん"],
    "究": ["きわ", "きゅう", "く"],
    "学": ["まな", "がく"],
    "習": ["なら", "しゅう"],
    "教": ["おし", "おそ", "きょう"],
    "育": ["そだ", "はぐく", "いく"],
    "知": ["し", "ち"],
    "識": ["しき", "し"],
    "考": ["かんが", "こう"],
    "思": ["おも", "し"],
    "想": ["おも", "そう"],
    "感": ["かん"],
    "情": ["なさ", "じょう", "せい"],
    "意": ["い"],
    "志": ["こころざ", "し"],
    "望": ["のぞ", "もち", "ぼう", "もう"],
    "願": ["ねが", "がん"],
    "求": ["もと", "きゅう", "ぐ"],
    "待": ["ま", "たい"],
    "期": ["き", "ご"],
    "予": ["よ", "あらかじ"],
    "約": ["やく"],
    "束": ["たば", "つか", "そく"],
    "解": ["と", "ほど", "かい", "げ"],
    "答": ["こた", "とう"],
    "説": ["と", "せつ", "ぜい"],
    "論": ["ろん"],
    "議": ["ぎ"],
    "問": ["と", "もん"],
    "題": ["だい"],
    "質": ["しつ", "しち", "ち", "たち"],
    "文": ["ふみ", "あや", "ぶん", "もん"],
    "章": ["しょう"],
    "記": ["き", "しる"],
    "事": ["こと", "じ", "ず"],
    "件": ["けん"],
    "案": ["あん"],
    "計": ["けい", "はか"],
    "画": ["かく", "が", "えが"],
    "報": ["ほう", "むく"],
    "告": ["つ", "こく"],
    "伝": ["つた", "でん", "てん"],
    "達": ["たち", "たつ", "だち"],
    "届": ["とど"],
    "返": ["かえ", "へん"],
    "答": ["こた", "とう"],
}

# Special compounds with unique readings (not ambiguous, but worth noting)
# These should NOT be removed - they have consistent special readings
SPECIAL_COMPOUNDS = {
    "今日": "きょう",
    "明日": "あした",
    "昨日": "きのう",
    "今朝": "けさ",
    "今年": "ことし",
    "去年": "きょねん",
    "来年": "らいねん",
    "大人": "おとな",
    "子供": "こども",
    "一人": "ひとり",
    "二人": "ふたり",
    "三人": "さんにん",
    "上手": "じょうず",
    "下手": "へた",
    "果物": "くだもの",
    "野菜": "やさい",
    "眼鏡": "めがね",
    "煙草": "たばこ",
    "紅葉": "もみじ",
    "梅雨": "つゆ",
    "時雨": "しぐれ",
    "五月雨": "さみだれ",
    "風邪": "かぜ",
    "心地": "ここち",
    "景色": "けしき",
    "仲間": "なかま",
    "浴衣": "ゆかた",
    "蚊帳": "かや",
    "相撲": "すもう",
    "祝詞": "のりと",
    "雪崩": "なだれ",
}


def contains_kanji(text: str) -> bool:
    """Check if text contains kanji characters."""
    return bool(re.search(r"[\u4e00-\u9fff]", text))


def extract_kanji(text: str) -> List[str]:
    """Extract all kanji characters from text."""
    return re.findall(r"[\u4e00-\u9fff]", text)


def get_ambiguous_kanji_in_word(word: str) -> Set[str]:
    """Get set of ambiguous kanji in a word."""
    kanji_chars = extract_kanji(word)
    return set(k for k in kanji_chars if k in AMBIGUOUS_KANJI)


def is_short_word(word: str) -> bool:
    """Check if word is short (1-2 characters)."""
    return len(word) <= 2


def compute_ambiguity_score(word: str) -> float:
    """
    Compute ambiguity score for a word.

    Higher score = more ambiguous (more likely to confuse the model).
    Score considers:
    - Number of ambiguous kanji
    - Word length (shorter = more ambiguous per character)
    - Total readings possible
    """
    kanji_chars = extract_kanji(word)
    if not kanji_chars:
        return 0.0

    ambiguous_chars = [k for k in kanji_chars if k in AMBIGUOUS_KANJI]
    if not ambiguous_chars:
        return 0.0

    # Base score from number of ambiguous kanji
    base_score = len(ambiguous_chars) / len(word)

    # Multiply by average number of readings
    total_readings = sum(len(AMBIGUOUS_KANJI.get(k, [])) for k in ambiguous_chars)
    avg_readings = total_readings / len(ambiguous_chars) if ambiguous_chars else 0

    # Shorter words are more problematic
    length_penalty = 1.0 / max(len(word), 1)

    return base_score * avg_readings * (1 + length_penalty)


def analyze_dataset(
    input_path: str,
    output_analysis_path: Optional[str] = None,
) -> Dict[str, int]:
    """
    Analyze dataset for ambiguous kanji distribution.

    Returns statistics about ambiguous kanji in the dataset.
    """
    stats = defaultdict(int)
    ambiguous_words = []

    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            grapheme = row["grapheme"]
            stats["total"] += 1

            if not contains_kanji(grapheme):
                stats["no_kanji"] += 1
                continue

            stats["has_kanji"] += 1
            ambiguous = get_ambiguous_kanji_in_word(grapheme)

            if ambiguous:
                stats["has_ambiguous"] += 1
                score = compute_ambiguity_score(grapheme)
                ambiguous_words.append({
                    "word": grapheme,
                    "phones": row["phones"],
                    "ambiguous_kanji": list(ambiguous),
                    "score": score,
                    "is_short": is_short_word(grapheme),
                })

                if is_short_word(grapheme):
                    stats["short_ambiguous"] += 1

    if output_analysis_path:
        # Sort by ambiguity score
        ambiguous_words.sort(key=lambda x: x["score"], reverse=True)
        with open(output_analysis_path, "w", encoding="utf-8") as f:
            f.write("word\tphones\tambiguous_kanji\tscore\tis_short\n")
            for item in ambiguous_words[:1000]:  # Top 1000
                f.write(f"{item['word']}\t{item['phones']}\t{','.join(item['ambiguous_kanji'])}\t{item['score']:.3f}\t{item['is_short']}\n")

    return dict(stats)


def clean_dataset(
    input_path: str,
    output_path: str,
    mode: str = "remove_high_ambiguity",
    threshold: float = 2.0,
    keep_special_compounds: bool = True,
) -> Tuple[int, int]:
    """
    Clean dataset by removing or flagging ambiguous samples.

    Args:
        input_path: Input TSV file path
        output_path: Output TSV file path
        mode: Cleaning mode:
            - "remove_high_ambiguity": Remove samples with high ambiguity score
            - "remove_short_ambiguous": Remove short words with ambiguous kanji
            - "remove_all_ambiguous": Remove all samples with any ambiguous kanji
            - "flag_only": Keep all samples, add ambiguity score column
        threshold: Ambiguity score threshold for removal (for remove_high_ambiguity mode)
        keep_special_compounds: Whether to keep special compounds like 今日, 明日

    Returns:
        Tuple of (total_samples, kept_samples)
    """
    total = 0
    kept = 0

    with open(input_path, "r", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in, delimiter="\t")
        fieldnames = reader.fieldnames or []

        if mode == "flag_only" and "ambiguity_score" not in fieldnames:
            fieldnames = list(fieldnames) + ["ambiguity_score"]

        with open(output_path, "w", encoding="utf-8", newline="") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()

            for row in reader:
                total += 1
                grapheme = row["grapheme"]

                # Check if it's a special compound
                if keep_special_compounds and grapheme in SPECIAL_COMPOUNDS:
                    if mode == "flag_only":
                        row["ambiguity_score"] = "0.0"
                    writer.writerow(row)
                    kept += 1
                    continue

                score = compute_ambiguity_score(grapheme)
                ambiguous = get_ambiguous_kanji_in_word(grapheme)

                should_keep = True

                if mode == "remove_high_ambiguity":
                    should_keep = score < threshold
                elif mode == "remove_short_ambiguous":
                    should_keep = not (is_short_word(grapheme) and ambiguous)
                elif mode == "remove_all_ambiguous":
                    should_keep = not ambiguous
                elif mode == "flag_only":
                    row["ambiguity_score"] = f"{score:.3f}"
                    should_keep = True

                if should_keep:
                    writer.writerow(row)
                    kept += 1

    return total, kept


def main():
    parser = argparse.ArgumentParser(
        description="Clean ambiguous kanji from training data"
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Input TSV file"
    )
    parser.add_argument(
        "--output", "-o", help="Output TSV file (required unless --analyze-only)"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["remove_high_ambiguity", "remove_short_ambiguous",
                 "remove_all_ambiguous", "flag_only"],
        default="remove_short_ambiguous",
        help="Cleaning mode (default: remove_short_ambiguous)"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=2.0,
        help="Ambiguity score threshold (for remove_high_ambiguity mode)"
    )
    parser.add_argument(
        "--analyze-only", "-a", action="store_true",
        help="Only analyze dataset, don't clean"
    )
    parser.add_argument(
        "--analysis-output",
        help="Path to write analysis results"
    )
    parser.add_argument(
        "--no-keep-special", action="store_true",
        help="Don't preserve special compound readings"
    )

    args = parser.parse_args()

    if args.analyze_only:
        stats = analyze_dataset(args.input, args.analysis_output)
        print("Dataset Analysis:")
        print(f"  Total samples: {stats['total']:,}")
        print(f"  Samples with kanji: {stats.get('has_kanji', 0):,}")
        print(f"  Samples with ambiguous kanji: {stats.get('has_ambiguous', 0):,}")
        print(f"  Short words with ambiguous kanji: {stats.get('short_ambiguous', 0):,}")
        if args.analysis_output:
            print(f"  Analysis saved to: {args.analysis_output}")
        return

    if not args.output:
        print("Error: --output is required unless --analyze-only is specified")
        sys.exit(1)

    # Create output directory if needed
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    total, kept = clean_dataset(
        args.input,
        args.output,
        mode=args.mode,
        threshold=args.threshold,
        keep_special_compounds=not args.no_keep_special,
    )

    removed = total - kept
    print(f"Cleaning complete:")
    print(f"  Mode: {args.mode}")
    print(f"  Total samples: {total:,}")
    print(f"  Kept samples: {kept:,}")
    print(f"  Removed samples: {removed:,} ({100*removed/total:.1f}%)")
    print(f"  Output: {args.output}")


if __name__ == "__main__":
    main()
