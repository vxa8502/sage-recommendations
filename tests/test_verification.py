"""Tests for sage.core.verification — quote, citation, and forbidden phrase checks."""

from sage.core.verification import (
    check_forbidden_phrases,
    extract_citations,
    extract_quotes,
    verify_citation,
    verify_citations,
    verify_explanation,
    verify_quote_in_evidence,
)
from sage.utils import normalize_text


class TestExtractQuotes:
    def test_extracts_double_quotes(self):
        text = 'The reviewer said "great sound quality" and "comfortable fit".'
        quotes = extract_quotes(text)
        assert "great sound quality" in quotes
        assert "comfortable fit" in quotes

    def test_single_quotes_are_not_delimiters(self):
        text = "The reviewer noted 'excellent battery life' in their review."
        assert extract_quotes(text) == []

    def test_apostrophes_do_not_create_quotes(self):
        text = "It's quiet and doesn't drop calls, \"great range\" too."
        assert extract_quotes(text) == ["great range"]

    def test_extracts_curly_quotes(self):
        text = "Reviewers say \u201cbattery lasts all day\u201d."
        assert extract_quotes(text) == ["battery lasts all day"]

    def test_inch_mark_stays_inside_quote(self):
        text = (
            'Reviewers say "great for my 50" tv" [review_1] and '
            '"the 2.4" display is bright" [review_2].'
        )
        assert extract_quotes(text) == [
            'great for my 50" tv',
            'the 2.4" display is bright',
        ]

    def test_quote_ending_in_number_still_closes(self):
        text = 'One calls it "a solid 5" and another "great sound".'
        assert extract_quotes(text) == ["a solid 5", "great sound"]

    def test_quoted_query_is_dropped(self):
        text = 'This may not match your "cordless" query, but "great sound".'
        assert extract_quotes(text, query="earbuds cordless") == ["great sound"]
        assert "cordless" in extract_quotes(text)

    def test_filters_short_quotes(self):
        text = 'Said "ok" and "this is a longer meaningful quote".'
        quotes = extract_quotes(text, min_length=4)
        assert "ok" not in quotes
        assert "this is a longer meaningful quote" in quotes

    def test_deduplicates(self):
        text = '"same quote" appears twice: "same quote".'
        quotes = extract_quotes(text)
        assert quotes.count("same quote") == 1

    def test_no_quotes_returns_empty(self):
        text = "No quotes in this text at all."
        quotes = extract_quotes(text)
        assert quotes == []

    def test_empty_input(self):
        assert extract_quotes("") == []


class TestNormalizeText:
    def test_lowercases(self):
        assert normalize_text("Hello World") == "hello world"

    def test_collapses_whitespace(self):
        assert normalize_text("hello   world") == "hello world"

    def test_strips(self):
        assert normalize_text("  hello  ") == "hello"

    def test_strips_punctuation(self):
        assert normalize_text("excellent!") == "excellent"
        assert normalize_text("Hello, World!") == "hello world"

    def test_strips_apostrophes(self):
        assert normalize_text("don't") == "dont"
        assert normalize_text("it's great") == "its great"


class TestVerifyQuoteInEvidence:
    def test_exact_match(self):
        evidence = ["The sound quality is excellent and the bass is deep."]
        result = verify_quote_in_evidence("sound quality is excellent", evidence)
        assert result.found is True

    def test_no_match(self):
        evidence = ["Battery life is good."]
        result = verify_quote_in_evidence("sound quality is excellent", evidence)
        assert result.found is False

    def test_case_insensitive(self):
        evidence = ["The Sound Quality Is Excellent."]
        result = verify_quote_in_evidence("sound quality is excellent", evidence)
        assert result.found is True

    def test_empty_evidence(self):
        result = verify_quote_in_evidence("any quote", [])
        assert result.found is False

    def test_punctuation_in_quote_matches_without(self):
        evidence = ["The product is excellent"]
        result = verify_quote_in_evidence("excellent!", evidence)
        assert result.found is True

    def test_punctuation_in_evidence_matches_without(self):
        evidence = ["The product is excellent!"]
        result = verify_quote_in_evidence("excellent", evidence)
        assert result.found is True

    def test_apostrophe_mismatch_matches(self):
        evidence = ["I don't recommend this"]
        result = verify_quote_in_evidence("dont recommend", evidence)
        assert result.found is True

    def test_curly_apostrophe_in_evidence_matches(self):
        evidence = ["It\u2019s still just as responsive as before."]
        result = verify_quote_in_evidence("it's still just as responsive", evidence)
        assert result.found is True

    def test_hyphen_matches_space(self):
        evidence = ["A heavy duty TV wall mount."]
        assert verify_quote_in_evidence("heavy-duty tv wall mount", evidence).found

    def test_html_entities_and_tags_ignored(self):
        evidence = ["Overall &#34;not-fracking-up&#34; has improved.<br />Great."]
        assert verify_quote_in_evidence("not-fracking-up", evidence).found
        assert verify_quote_in_evidence("has improved great", evidence).found

    def test_word_boundaries_respected(self):
        evidence = ["The bass is excellently tuned."]
        assert not verify_quote_in_evidence("excellent", evidence).found

    def test_ellipsis_allows_omitted_text(self):
        evidence = ["Great sound, terrible battery, but cheap."]
        assert verify_quote_in_evidence("great sound... but cheap", evidence).found
        assert verify_quote_in_evidence("great sound \u2026 but cheap", evidence).found

    def test_ellipsis_segments_must_be_in_order(self):
        evidence = ["Great sound, terrible battery, but cheap."]
        assert not verify_quote_in_evidence("but cheap... great sound", evidence).found

    def test_bracketed_insertion_allowed(self):
        evidence = ["It will rival my Dell U3011."]
        assert verify_quote_in_evidence("rival[s] my Dell U3011", evidence).found

    def test_omitted_words_without_ellipsis_rejected(self):
        evidence = ["Great sound, terrible battery, but cheap."]
        assert not verify_quote_in_evidence("great sound but cheap", evidence).found

    def test_altered_tail_rejected(self):
        evidence = ["The battery lasts all day and charges fast."]
        quote = "the battery lasts all day and never dies"
        assert not verify_quote_in_evidence(quote, evidence).found

    def test_typo_correction_rejected(self):
        evidence = ["This batttery lasted less than 2 years."]
        quote = "this battery lasted less than 2 years"
        assert not verify_quote_in_evidence(quote, evidence).found

    def test_segments_must_come_from_one_evidence_text(self):
        evidence = ["Great sound overall.", "But cheap plastic."]
        assert not verify_quote_in_evidence("great sound... but cheap", evidence).found


class TestVerifyExplanation:
    def test_all_quotes_found(self):
        explanation = 'Reviewers noted "great sound" and "comfortable fit".'
        evidence = [
            "This has great sound quality.",
            "Very comfortable fit for long sessions.",
        ]
        result = verify_explanation(explanation, evidence)
        assert result.all_verified is True
        assert result.quotes_found == 2
        assert result.quotes_missing == 0

    def test_missing_quotes_detected(self):
        explanation = 'Reviewers said "invented claim not in evidence".'
        evidence = ["Completely different content about batteries."]
        result = verify_explanation(explanation, evidence)
        assert result.all_verified is False
        assert result.quotes_missing == 1

    def test_no_quotes_in_explanation(self):
        explanation = "This product has good reviews overall."
        evidence = ["Some review text."]
        result = verify_explanation(explanation, evidence)
        assert result.all_verified is True
        assert result.quotes_found == 0
        assert result.quotes_missing == 0


class TestCheckForbiddenPhrases:
    def test_clean_explanation(self):
        text = "Based on reviews, the battery lasts about 8 hours."
        result = check_forbidden_phrases(text)
        assert result.has_violations is False
        assert result.violations == []

    def test_detects_forbidden_phrase(self):
        text = "This product is highly recommended for everyone."
        result = check_forbidden_phrases(text)
        assert result.has_violations is True
        assert "highly recommended" in result.violations

    def test_empty_input(self):
        result = check_forbidden_phrases("")
        assert result.has_violations is False


class TestExtractCitations:
    def test_extracts_bracketed_citations(self):
        text = '"good sound" [review_123]'
        citations = extract_citations(text)
        assert len(citations) == 1
        assert citations[0][0] == "review_123"

    def test_no_citations(self):
        text = "No citations here."
        citations = extract_citations(text)
        assert citations == []


class TestVerifyCitation:
    def test_valid_citation(self):
        result = verify_citation(
            citation_id="review_1",
            evidence_ids=["review_1", "review_2"],
            evidence_texts=["Great product.", "Good value."],
        )
        assert result.found is True

    def test_invalid_citation(self):
        result = verify_citation(
            citation_id="review_99",
            evidence_ids=["review_1", "review_2"],
            evidence_texts=["Great product.", "Good value."],
        )
        assert result.found is False

    def test_with_quote_verification(self):
        result = verify_citation(
            citation_id="review_1",
            evidence_ids=["review_1", "review_2"],
            evidence_texts=["Great product with amazing sound.", "Good value."],
            quote_text="amazing sound",
        )
        assert result.found is True


class TestVerifyCitations:
    def test_full_pipeline(self):
        explanation = '"great sound" [review_1] and "good value" [review_2]'
        evidence_ids = ["review_1", "review_2"]
        evidence_texts = [
            "The great sound quality impressed me.",
            "Offers good value for the price.",
        ]
        result = verify_citations(explanation, evidence_ids, evidence_texts)
        assert result.all_valid is True
        assert result.n_valid == 2
        assert result.n_invalid == 0

    def test_no_citations_passes(self):
        explanation = "Simple explanation without citations."
        result = verify_citations(explanation, ["r1"], ["text"])
        assert result.all_valid is True
