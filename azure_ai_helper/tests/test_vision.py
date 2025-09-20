from pathlib import Path

import pytest

from azure_ai_helper.core import AzureAIError
from azure_ai_helper.vision import VisionService


def test_vision_analyze_file_success(tmp_path: Path):
    img_path = tmp_path / "img.jpg"
    img_path.write_bytes(b"fake-image")

    svc = VisionService(endpoint="https://test", key="abc")

    class DummyResult:
        class Desc:  # nested
            captions = [type("Cap", (), {"text": "a cat on a bed", "confidence": 0.93})()]

        description = Desc()
        tags = [type("Tag", (), {"name": "cat"})(), type("Tag", (), {"name": "indoor"})()]
        categories = [type("Cat", (), {"name": "animal_cat", "score": 0.88})()]

    class DummyClient:
        def analyze_image_in_stream(self, stream, visual_features=None):
            return DummyResult()

    svc = VisionService(endpoint="https://test", key="abc", client=DummyClient())

    out = svc.analyze(str(img_path))
    assert "Image Analysis" in out
    assert "Tags:" in out


def test_vision_missing_file():
    svc = VisionService(endpoint="https://test", key="abc")
    class DummyClient:
        pass
    svc = VisionService(endpoint="https://test", key="abc", client=DummyClient())

    with pytest.raises(AzureAIError):
        svc.analyze("notfound.jpg")
