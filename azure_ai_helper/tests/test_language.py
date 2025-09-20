from unittest.mock import MagicMock
import pytest

from azure_ai_helper.core import AzureAIError
from azure_ai_helper.language import LanguageService


class DummySentence:
    def __init__(self, text):
        self.text = text


class DummyActionResult:
    kind = "ExtractSummary"

    def __init__(self, sentences, is_error=False, error_message=None):
        self.is_error = is_error
        self.error = MagicMock(message=error_message)
        self.sentences = [DummySentence(t) for t in sentences]


class DummyPage:
    def __iter__(self):
        return iter([DummyActionResult(["Short summary sentence."])])


class DummyPoller:
    def result(self):
        return [DummyPage()]


def test_language_summarize_success(monkeypatch):
    svc = LanguageService(endpoint="https://test", key="abc")

    class DummyClient:
        def begin_analyze_actions(self, documents, actions):
            return DummyPoller()

    svc = LanguageService(endpoint="https://test", key="abc", client=DummyClient())

    out = svc.summarize("This is a long text")
    assert out.startswith("Summary:")


def test_language_sentiment_success(monkeypatch):
    svc = LanguageService(endpoint="https://test", key="abc")

    class DummyConfidence:
        positive = 0.95
        neutral = 0.03
        negative = 0.02

    class DummyDoc:
        sentiment = "positive"
        confidence_scores = DummyConfidence()

    class DummyClient:
        def analyze_sentiment(self, docs):
            return [DummyDoc()]

    svc = LanguageService(endpoint="https://test", key="abc", client=DummyClient())

    out = svc.sentiment("I love this!")
    assert "Positive" in out


def test_language_missing_creds():
    svc = LanguageService(endpoint=None, key=None)
    with pytest.raises(AzureAIError):
        svc.summarize("Text")
