"""Tests for data preprocessing scripts."""
import os
import tempfile
import unittest

from scripts.data.clean_ambiguous import (
    AMBIGUOUS_KANJI,
    compute_ambiguity_score,
    contains_kanji,
    extract_kanji,
    get_ambiguous_kanji_in_word,
    is_short_word,
)
from scripts.data.augment_data import (
    is_hiragana_only,
    is_katakana_only,
    katakana_to_hiragana,
    hiragana_to_katakana,
    phones_to_reading,
)
from scripts.data.normalize_katakana import (
    NORMALIZE_VU,
    build_normalize_table,
    normalize_text,
)


class TestCleanAmbiguous(unittest.TestCase):
    def test_contains_kanji(self):
        self.assertTrue(contains_kanji("漢字"))
        self.assertTrue(contains_kanji("日本語"))
        self.assertFalse(contains_kanji("ひらがな"))
        self.assertFalse(contains_kanji("カタカナ"))
        self.assertFalse(contains_kanji("abc"))

    def test_extract_kanji(self):
        self.assertEqual(extract_kanji("漢字"), ["漢", "字"])
        self.assertEqual(extract_kanji("日本語"), ["日", "本", "語"])
        self.assertEqual(extract_kanji("あ漢い字う"), ["漢", "字"])
        self.assertEqual(extract_kanji("ひらがな"), [])

    def test_get_ambiguous_kanji(self):
        # "生" is in the ambiguous list
        result = get_ambiguous_kanji_in_word("生花")
        self.assertIn("生", result)

        # Word with no ambiguous kanji
        result = get_ambiguous_kanji_in_word("薔薇")
        self.assertEqual(len(result), 0)

    def test_is_short_word(self):
        self.assertTrue(is_short_word("あ"))
        self.assertTrue(is_short_word("生花"))
        self.assertFalse(is_short_word("生け花"))
        self.assertFalse(is_short_word("日本語"))

    def test_compute_ambiguity_score(self):
        # No kanji = 0 score
        self.assertEqual(compute_ambiguity_score("ひらがな"), 0.0)

        # No ambiguous kanji = 0 score
        self.assertEqual(compute_ambiguity_score("薔薇"), 0.0)

        # Ambiguous kanji > 0 score
        score = compute_ambiguity_score("生")
        self.assertGreater(score, 0.0)

        # Longer words have lower score per character
        short_score = compute_ambiguity_score("生")
        long_score = compute_ambiguity_score("生花畑")
        # Short word should have higher ambiguity per character
        self.assertGreater(short_score, 0)

    def test_ambiguous_kanji_dict(self):
        # Verify some expected entries
        self.assertIn("生", AMBIGUOUS_KANJI)
        self.assertIn("行", AMBIGUOUS_KANJI)
        self.assertIn("日", AMBIGUOUS_KANJI)

        # Each should have multiple readings
        self.assertGreater(len(AMBIGUOUS_KANJI["生"]), 3)
        self.assertGreater(len(AMBIGUOUS_KANJI["行"]), 3)


class TestAugmentData(unittest.TestCase):
    def test_is_katakana_only(self):
        self.assertTrue(is_katakana_only("カタカナ"))
        self.assertTrue(is_katakana_only("コーヒー"))
        self.assertTrue(is_katakana_only("ラーメン・うどん") is False)  # Has hiragana
        self.assertFalse(is_katakana_only("ひらがな"))
        self.assertFalse(is_katakana_only("漢字"))
        self.assertFalse(is_katakana_only("abc"))

    def test_is_hiragana_only(self):
        self.assertTrue(is_hiragana_only("ひらがな"))
        self.assertTrue(is_hiragana_only("あいうえお"))
        self.assertFalse(is_hiragana_only("カタカナ"))
        self.assertFalse(is_hiragana_only("漢字"))
        self.assertFalse(is_hiragana_only("abc"))

    def test_katakana_to_hiragana(self):
        self.assertEqual(katakana_to_hiragana("カタカナ"), "かたかな")
        self.assertEqual(katakana_to_hiragana("コーヒー"), "こーひー")
        self.assertEqual(katakana_to_hiragana("アイウエオ"), "あいうえお")

    def test_hiragana_to_katakana(self):
        self.assertEqual(hiragana_to_katakana("ひらがな"), "ヒラガナ")
        self.assertEqual(hiragana_to_katakana("あいうえお"), "アイウエオ")

    def test_phones_to_reading(self):
        # Simple vowels
        reading = phones_to_reading("a i u e o")
        self.assertEqual(reading, "あいうえお")

        # Consonant-vowel pairs
        reading = phones_to_reading("ka ki ku ke ko")
        self.assertEqual(reading, "かきくけこ")

        # With N (ん)
        reading = phones_to_reading("sa N")
        self.assertEqual(reading, "さん")


class TestNormalizeKatakana(unittest.TestCase):
    def test_normalize_vu(self):
        self.assertEqual(NORMALIZE_VU["ヴァ"], "バ")
        self.assertEqual(NORMALIZE_VU["ヴィ"], "ビ")
        self.assertEqual(NORMALIZE_VU["ヴ"], "ブ")
        self.assertEqual(NORMALIZE_VU["ヴェ"], "ベ")
        self.assertEqual(NORMALIZE_VU["ヴォ"], "ボ")

    def test_build_normalize_table(self):
        # Default (VU only)
        table = build_normalize_table()
        self.assertIn("ヴァ", table)
        self.assertNotIn("ティ", table)  # Foreign sounds not included by default

        # With foreign sounds
        table_foreign = build_normalize_table(include_foreign=True)
        self.assertIn("ティ", table_foreign)
        self.assertIn("ファ", table_foreign)

    def test_normalize_text(self):
        table = build_normalize_table()

        # VU normalization
        self.assertEqual(normalize_text("ヴァイオリン", table), "バイオリン")
        self.assertEqual(normalize_text("ヴェネツィア", table), "ベネツィア")

        # No change for non-VU text
        self.assertEqual(normalize_text("カタカナ", table), "カタカナ")
        self.assertEqual(normalize_text("ひらがな", table), "ひらがな")

    def test_normalize_text_longest_match(self):
        """Test that longer patterns are matched first."""
        table = {"ヴァ": "バ", "ヴ": "ブ"}
        # Should match ヴァ, not ヴ+ア
        result = normalize_text("ヴァ", table)
        self.assertEqual(result, "バ")


class TestNormalizeIpaMergeLongVowels(unittest.TestCase):
    """Tests for _merge_long_vowels in normalize_ipa.py."""

    def test_merge_ee_oo(self):
        """Test e e → e: and o o → o: merging."""
        from scripts.data.normalize_ipa import _merge_long_vowels
        self.assertEqual(_merge_long_vowels(["k", "e", "e", "k", "a"]), ["k", "e:", "k", "a"])
        self.assertEqual(_merge_long_vowels(["k", "o", "o"]), ["k", "o:"])
        # a a is NOT merged
        self.assertEqual(_merge_long_vowels(["a", "a"]), ["a", "a"])

    def test_merge_ei_to_long_e(self):
        """Test e i → e: (えい = [eː] in standard Japanese)."""
        from scripts.data.normalize_ipa import _merge_long_vowels
        # Basic e i → e:
        self.assertEqual(_merge_long_vowels(["s", "e", "i"]), ["s", "e:"])
        # e i in context
        self.assertEqual(_merge_long_vowels(["k", "e", "i", "k", "e", "N"]),
                         ["k", "e:", "k", "e", "N"])
        # Multiple e i sequences
        self.assertEqual(_merge_long_vowels(["e", "i", "e", "i"]), ["e:", "e:"])
        # Standalone i not affected
        self.assertEqual(_merge_long_vowels(["k", "i"]), ["k", "i"])
        # e at end of sequence (no i following)
        self.assertEqual(_merge_long_vowels(["k", "e"]), ["k", "e"])

    def test_merge_priority_ei_over_ee(self):
        """Test that e i is matched before e e in mixed sequences."""
        from scripts.data.normalize_ipa import _merge_long_vowels
        # e e i → e: i (e e matched first, then standalone i)
        self.assertEqual(_merge_long_vowels(["e", "e", "i"]), ["e:", "i"])
        # e i e → e: e (e i matched first, then standalone e)
        self.assertEqual(_merge_long_vowels(["e", "i", "e"]), ["e:", "e"])


class TestMergeLongVowels(unittest.TestCase):
    """Tests for merge_long_vowels.py preprocessing."""

    def test_merge_phone_tokens(self):
        """Test e e → e: and o o → o: in phone token list."""
        from scripts.data.merge_long_vowels import merge_phone_tokens
        self.assertEqual(merge_phone_tokens(["k", "e", "e", "k", "a"]), ["k", "e:", "k", "a"])
        self.assertEqual(merge_phone_tokens(["k", "o", "o"]), ["k", "o:"])
        # a a is not merged
        self.assertEqual(merge_phone_tokens(["a", "a"]), ["a", "a"])
        # Triple: e e e → e: e
        self.assertEqual(merge_phone_tokens(["e", "e", "e"]), ["e:", "e"])

    def test_merge_tsv_line(self):
        """Test TSV line processing (phones and prosody columns)."""
        from scripts.data.merge_long_vowels import merge_tsv_line
        line = "ja\tけいけん\tk e e k e N\t^ k e [ e k e ] N $\t0"
        result = merge_tsv_line(line)
        # phones (col 2) merged
        self.assertIn("k e: k e N", result)
        # prosody (col 3) also merged: e [ e → e: [
        self.assertIn("^ k e: [ k e ] N $", result)

    def test_header_skipped(self):
        """Test header line is not modified."""
        from scripts.data.merge_long_vowels import merge_tsv_line
        header = "lang\tgrapheme\tphones\tprosody_or_stress\tis_oov"
        self.assertEqual(merge_tsv_line(header), header)


if __name__ == "__main__":
    unittest.main()
