"""Tests for the filter module."""

from multi_wiki_qa_subset.filter import (
    _build_prompt,
    _parse_verdict,
    _validate_answer_span,
)


def test_build_prompt() -> None:
    """Test that prompt is built correctly from a sample."""
    sample = {
        "context": "Danmark er et land i Nordeuropa.",
        "question": "Hvor ligger Danmark?",
        "answers": {"text": ["Nordeuropa"], "answer_start": [25]},
    }
    prompt = _build_prompt(sample)
    assert "Danmark er et land i Nordeuropa." in prompt
    assert "Hvor ligger Danmark?" in prompt
    assert "Nordeuropa" in prompt


def test_build_prompt_empty_answer() -> None:
    """Test prompt building with empty answer list."""
    sample = {
        "context": "Some context.",
        "question": "A question?",
        "answers": {"text": [], "answer_start": []},
    }
    prompt = _build_prompt(sample)
    assert "A question?" in prompt


def test_parse_verdict_correct_json() -> None:
    """Test parsing a correct JSON verdict response."""
    response = '{"verdict": "correct", "reason": "Svaret er korrekt."}'
    result = _parse_verdict(response)
    assert result["verdict"] == "correct"
    assert result["reason"] == "Svaret er korrekt."


def test_parse_verdict_incorrect_json() -> None:
    """Test parsing an incorrect JSON verdict response."""
    response = '{"verdict": "incorrect", "reason": "Svaret matcher ikke."}'
    result = _parse_verdict(response)
    assert result["verdict"] == "incorrect"


def test_parse_verdict_with_code_block() -> None:
    """Test parsing verdict wrapped in markdown code blocks."""
    response = '```json\n{"verdict": "correct", "reason": "OK"}\n```'
    result = _parse_verdict(response)
    assert result["verdict"] == "correct"


def test_parse_verdict_fallback_correct() -> None:
    """Test fallback keyword detection for 'correct'."""
    response = "The answer is correct based on the context."
    result = _parse_verdict(response)
    assert result["verdict"] == "correct"


def test_parse_verdict_fallback_incorrect() -> None:
    """Test fallback keyword detection for 'incorrect'."""
    response = "The answer is incorrect, the context says otherwise."
    result = _parse_verdict(response)
    assert result["verdict"] == "incorrect"


def test_parse_verdict_unclear() -> None:
    """Test that unparseable responses return 'unclear'."""
    response = "I don't know what to say."
    result = _parse_verdict(response)
    assert result["verdict"] == "unclear"


# --- _validate_answer_span tests ---


def test_validate_span_valid() -> None:
    """Test that a valid span returns None (no error)."""
    sample = {
        "context": "Nørre Aaby tilhører Region Syddanmark.",
        "question": "Hvilken region?",
        "answers": {"text": ["Region Syddanmark"], "answer_start": [20]},
    }
    assert _validate_answer_span(sample) is None


def test_validate_span_mismatch() -> None:
    """Test that a mismatched span returns an incorrect verdict."""
    sample = {
        "context": "Nørre Aaby tilhører Region Syddanmark.",
        "question": "Hvilken region?",
        "answers": {"text": ["Region Syddanmark"], "answer_start": [0]},
    }
    result = _validate_answer_span(sample)
    assert result is not None
    assert result["verdict"] == "incorrect"
    assert "mismatch" in result["reason"]


def test_validate_span_out_of_bounds() -> None:
    """Test that an out-of-bounds answer_start returns incorrect."""
    sample = {
        "context": "Short context.",
        "question": "A question?",
        "answers": {"text": ["Long answer text"], "answer_start": [999]},
    }
    result = _validate_answer_span(sample)
    assert result is not None
    assert result["verdict"] == "incorrect"
    assert "out of bounds" in result["reason"]


def test_validate_span_empty_answers() -> None:
    """Test that empty answers return incorrect."""
    sample = {
        "context": "Some context.",
        "question": "A question?",
        "answers": {"text": [], "answer_start": []},
    }
    result = _validate_answer_span(sample)
    assert result is not None
    assert result["verdict"] == "incorrect"


def test_validate_span_negative_index() -> None:
    """Test that a negative answer_start returns incorrect."""
    sample = {
        "context": "Some context.",
        "question": "A question?",
        "answers": {"text": ["Some"], "answer_start": [-1]},
    }
    result = _validate_answer_span(sample)
    assert result is not None
    assert result["verdict"] == "incorrect"
