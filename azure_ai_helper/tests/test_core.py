from azure_ai_helper.core import AzureAI, AzureAIError


def test_core_initialization():
    ai = AzureAI(endpoint="https://test", key="abc")
    assert ai.vision is not None
    assert ai.language is not None


def test_speech_placeholder():
    ai = AzureAI(endpoint="https://test", key="abc")
    try:
        _ = ai.speech
        assert False, "Expected AzureAIError for speech placeholder"
    except AzureAIError as e:
        assert "not implemented" in str(e).lower()
