"""
Quote and citation verification logic for explanation grounding.

Provides three layers of verification:
1. Quote verification: Checks quoted text exists in evidence
2. Citation verification: Checks citation IDs match provided evidence
3. Forbidden phrase validation: Catches prompt constraint violations

Used to catch hallucinations where LLM fabricates quotes or cites
non-existent review IDs.
"""

import html
import re
import unicodedata
from dataclasses import dataclass

from sage.config import CITATION_PREFIX
from sage.core.models import (
    CitationResult,
    CitationVerificationResult,
    QuoteVerification,
    VerificationResult,
)


# Forbidden phrases that violate prompt constraints.
# These are subjective editorial phrases that cannot be grounded in evidence.
# Despite explicit prompt instructions, LLMs use these ~70% of the time.
FORBIDDEN_PHRASES = [
    "highly recommended",
    "excellent choice",
    "excellent match",
    "great choice",
    "perfect choice",
    "perfect for",
    "well-suited",
    "ideal for",
    "you'll love",
    "you will love",
]


@dataclass
class ForbiddenPhraseResult:
    """Result of forbidden phrase validation."""

    has_violations: bool
    violations: list[str]
    explanation: str

    @property
    def n_violations(self) -> int:
        """Number of forbidden phrases found."""
        return len(self.violations)


def check_forbidden_phrases(explanation: str) -> ForbiddenPhraseResult:
    """
    Check if explanation contains forbidden editorial phrases.

    These phrases represent subjective opinions that cannot be grounded
    in customer review evidence. The LLM prompt explicitly forbids them,
    but compliance is ~30%. This validator catches violations.

    Args:
        explanation: The generated explanation to check.

    Returns:
        ForbiddenPhraseResult with violation details.
    """
    lower = explanation.lower()
    found = [phrase for phrase in FORBIDDEN_PHRASES if phrase in lower]

    return ForbiddenPhraseResult(
        has_violations=bool(found),
        violations=found,
        explanation=explanation,
    )


# A straight double quote right after a digit and before a word is an inch
# mark ("my 50" tv", "the 2.4" display"), not a quote delimiter. Connector
# words are excluded so a quote that ends in a number ("rated 5" and ...)
# still closes.
_INCH_MARK = re.compile(
    r'(?<=\d)"(?=\s*(?!(?:and|or|but|with|while|however|which|that|from|to|in|on|for|as)\b)[a-z])'
)
_INCH_PLACEHOLDER = "\u2033"  # double prime, restored to '"' after extraction

_QUOTE_PATTERNS = (
    re.compile(r'"([^"]+)"'),  # straight double quotes
    re.compile(r"\u201c([^\u201c\u201d]+)\u201d"),  # curly double quotes
)

# Marks inside a quote that stand for omitted or inserted text.
_QUOTE_GAP = re.compile(r"\.\.\.|\u2026|\[[^\]]*\]")

_APOSTROPHES = "'\u2018\u2019\u02bc"
_HTML_TAG = re.compile(r"<[^>]+>")


def _normalize_for_match(text: str) -> str:
    """Normalize text for quote matching.

    Unescapes HTML entities and strips tags, folds Unicode compatibility
    forms, lowercases, deletes apostrophes (so "don't" == "dont"), and turns
    every other punctuation or symbol character into a space (so
    "heavy-duty" == "heavy duty").
    """
    text = _HTML_TAG.sub(" ", html.unescape(text))
    text = unicodedata.normalize("NFKC", text).lower()
    chars = []
    for ch in text:
        if ch in _APOSTROPHES:
            continue
        chars.append(" " if unicodedata.category(ch)[0] in "PS" else ch)
    return " ".join("".join(chars).split())


def extract_quotes(
    text: str, min_length: int = 4, query: str | None = None
) -> list[str]:
    """
    Extract quoted text from an explanation.

    Finds text between straight or curly double quotes. Single quotes are
    not delimiters, since they collide with apostrophes. Inch marks after
    digits are not treated as delimiters. Short quotes, and quotes that
    only repeat the user's query, are dropped.

    Args:
        text: The explanation text to extract quotes from.
        min_length: Minimum quote length to include (default: 4 chars).
        query: The user's query. Quotes that only repeat it (or part of it)
            are not claims about the product and are dropped.

    Returns:
        List of unique quoted strings found in the text.
    """
    protected = _INCH_MARK.sub(_INCH_PLACEHOLDER, text)
    quotes = []
    for pattern in _QUOTE_PATTERNS:
        quotes.extend(pattern.findall(protected))

    quotes = [q.replace(_INCH_PLACEHOLDER, '"').strip() for q in quotes]
    quotes = [q for q in quotes if len(q) >= min_length]

    if query:
        query_norm = f" {_normalize_for_match(query)} "
        quotes = [q for q in quotes if f" {_normalize_for_match(q)} " not in query_norm]

    return list(dict.fromkeys(quotes))  # Preserve order, remove duplicates


def _segments_in_order(segments: list[str], evidence_norm: str) -> bool:
    """True if every segment appears, on word boundaries, in order."""
    padded = f" {evidence_norm} "
    pos = 0
    for segment in segments:
        idx = padded.find(f" {segment} ", pos)
        if idx < 0:
            return False
        pos = idx + len(segment) + 1
    return True


def verify_quote_in_evidence(
    quote: str,
    evidence_texts: list[str],
) -> QuoteVerification:
    """
    Verify a quote exists verbatim in one evidence text.

    Matching ignores case, punctuation, apostrophes and HTML markup, and
    respects word boundaries. A quote may mark omitted text with an
    ellipsis ("..." or "\u2026") or an editorial insertion with brackets
    ("rival[s]"); each remaining segment must then appear in the same
    evidence text, in order. Nothing else is allowed to differ.

    Args:
        quote: The quoted text to verify.
        evidence_texts: List of evidence texts to search.

    Returns:
        QuoteVerification with found status and source.
    """
    segments = [
        seg
        for seg in (_normalize_for_match(part) for part in _QUOTE_GAP.split(quote))
        if seg
    ]
    if not segments:
        return QuoteVerification(quote=quote, found=False)

    for evidence in evidence_texts:
        if _segments_in_order(segments, _normalize_for_match(evidence)):
            return QuoteVerification(quote=quote, found=True, source_text=evidence)

    return QuoteVerification(quote=quote, found=False)


def verify_explanation(
    explanation: str,
    evidence_texts: list[str],
    query: str | None = None,
) -> VerificationResult:
    """
    Verify all quoted claims in an explanation against evidence.

    Extracts quotes from the explanation and checks each one exists
    in the provided evidence.

    Args:
        explanation: The generated explanation to verify.
        evidence_texts: The evidence texts used to generate it.
        query: The user's query, so quotes that only repeat it are skipped.

    Returns:
        VerificationResult with overall status and per-quote details.
    """
    quotes = extract_quotes(explanation, query=query)

    if not quotes:
        # No quotes to verify
        return VerificationResult(
            all_verified=True,
            quotes_found=0,
            quotes_missing=0,
        )

    verified = []
    missing = []

    for quote in quotes:
        result = verify_quote_in_evidence(quote, evidence_texts)
        if result.found:
            verified.append(result)
        else:
            missing.append(quote)

    return VerificationResult(
        all_verified=len(missing) == 0,
        quotes_found=len(verified),
        quotes_missing=len(missing),
        verified_quotes=verified,
        missing_quotes=missing,
    )


# =============================================================================
# Citation ID Verification
# =============================================================================


def extract_citations(text: str) -> list[tuple[str, str | None]]:
    """
    Extract citation IDs and their associated quotes from explanation text.

    Looks for patterns like:
    - "quoted text" [review_123]
    - "quoted text" [review_123, review_456]
    - standalone [review_123]

    Args:
        text: The explanation text to extract citations from.

    Returns:
        List of (citation_id, quote_text) tuples.
        quote_text is None for standalone citations.
    """
    citations = []

    # Pattern for quote followed by citation(s): "quote" [review_123] or [review_123, review_456]
    quote_citation_pattern = r'"([^"]+)"\s*\[([^\]]+)\]'
    citation_id_pattern = rf"{re.escape(CITATION_PREFIX)}\d+"
    for match in re.finditer(quote_citation_pattern, text):
        quote_text = match.group(1)
        citation_block = match.group(2)
        # Split multiple citations like "review_123, review_456"
        for citation_id in re.findall(citation_id_pattern, citation_block):
            citations.append((citation_id, quote_text))

    # Pattern for standalone citations not preceded by a quote
    # Find all citations, then filter out ones already captured with quotes
    all_citation_ids = set(re.findall(citation_id_pattern, text))
    quoted_citation_ids = {c[0] for c in citations}
    standalone_ids = all_citation_ids - quoted_citation_ids

    for citation_id in standalone_ids:
        citations.append((citation_id, None))

    return citations


def verify_citation(
    citation_id: str,
    evidence_ids: list[str],
    evidence_texts: list[str],
    quote_text: str | None = None,
) -> CitationResult:
    """
    Verify a citation ID exists in the provided evidence.

    Optionally verifies that the associated quote text actually comes
    from the cited evidence.

    Args:
        citation_id: The citation ID to verify (e.g., "review_123").
        evidence_ids: List of valid evidence IDs.
        evidence_texts: List of evidence texts (parallel to evidence_ids).
        quote_text: Optional quote text associated with this citation.

    Returns:
        CitationResult with verification status.
    """
    # Collect all chunks belonging to this citation ID (a single review
    # may produce multiple chunks after splitting long reviews).
    matching_indices = [i for i, eid in enumerate(evidence_ids) if eid == citation_id]

    if not matching_indices:
        return CitationResult(
            citation_id=citation_id,
            found=False,
            quote_text=quote_text,
        )

    # If no quote to verify, the ID match is sufficient
    if not quote_text:
        return CitationResult(
            citation_id=citation_id,
            found=True,
            quote_text=quote_text,
            source_text=evidence_texts[matching_indices[0]],
        )

    # Check quote against all chunks for this review ID using shared logic
    matching_texts = [
        evidence_texts[i] for i in matching_indices if i < len(evidence_texts)
    ]
    result = verify_quote_in_evidence(quote_text, matching_texts)

    return CitationResult(
        citation_id=citation_id,
        found=result.found,
        quote_text=quote_text,
        source_text=result.source_text or evidence_texts[matching_indices[0]],
    )


def verify_citations(
    explanation: str,
    evidence_ids: list[str],
    evidence_texts: list[str],
) -> CitationVerificationResult:
    """
    Verify all citations in an explanation against provided evidence.

    Checks that:
    1. Each citation ID exists in the evidence_ids list
    2. Quoted text actually appears in the cited evidence source

    Args:
        explanation: The generated explanation to verify.
        evidence_ids: List of valid evidence IDs used in generation.
        evidence_texts: List of evidence texts (parallel to evidence_ids).

    Returns:
        CitationVerificationResult with overall status and per-citation details.
    """
    citations = extract_citations(explanation)

    if not citations:
        return CitationVerificationResult(
            all_valid=True,
            n_valid=0,
            n_invalid=0,
        )

    valid = []
    invalid = []

    for citation_id, quote_text in citations:
        result = verify_citation(citation_id, evidence_ids, evidence_texts, quote_text)
        if result.found:
            valid.append(result)
        else:
            invalid.append(result)

    return CitationVerificationResult(
        all_valid=len(invalid) == 0,
        n_valid=len(valid),
        n_invalid=len(invalid),
        valid_citations=valid,
        invalid_citations=invalid,
    )
