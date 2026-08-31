"""Unit tests for sentence splitting (pure logic, no embedding model needed)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.ingestion.chunker import split_sentences


def test_split_sentences_basic():
    text = "This is one sentence. This is another one! And a third?"
    sentences = split_sentences(text)
    assert sentences == [
        "This is one sentence.",
        "This is another one!",
        "And a third?",
    ]


def test_split_sentences_collapses_whitespace():
    text = "Sentence one.\n\n\nSentence   two."
    sentences = split_sentences(text)
    assert sentences == ["Sentence one.", "Sentence two."]


def test_split_sentences_empty_input():
    assert split_sentences("") == []
    assert split_sentences("   ") == []
