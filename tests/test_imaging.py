import base64
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hoah_lite import imaging


def response(payload, status=200):
    return SimpleNamespace(ok=status == 200, status_code=status, reason="", json=lambda: payload)


def encoded_image(content, output_format=None):
    return {"data": [{"b64_json": base64.b64encode(content).decode()}], "output_format": output_format}


def test_generation_uses_image_endpoint_and_defaults():
    http = Mock()
    http.post.return_value = response(encoded_image(b"png-result"))

    result = imaging.create_image("  Draw a tree  ", "shared-key", http=http)

    http.post.assert_called_once_with(
        "https://api.openai.com/v1/images/generations",
        headers={"Authorization": "Bearer shared-key"}, timeout=(15, 900),
        json={"model": "gpt-image-2.6-sunburst", "prompt": "Draw a tree", "size": "auto",
              "quality": "auto", "output_format": "png", "background": "auto"},
    )
    assert result == imaging.ImageResult(b"png-result", "png")


def test_generation_uses_selected_model():
    http = Mock()
    http.post.return_value = response(encoded_image(b"png-result"))
    imaging.create_image("Draw a tree", "shared-key", model="gpt-image-2.5-sunburst", http=http)
    assert http.post.call_args.kwargs["json"]["model"] == "gpt-image-2.5-sunburst"


@pytest.mark.parametrize("model", ["gpt-image-2.5-sunburst", "gpt-image-2.6-sunburst"])
def test_edit_uploads_source_and_output_options(tmp_path, model):
    source = tmp_path / "source.JPG"
    source.write_bytes(b"source-image")

    def post(url, *, headers, timeout, data, files):
        assert url == "https://api.openai.com/v1/images/edits"
        assert headers == {"Authorization": "Bearer shared-key"}
        assert data == {"model": model, "prompt": "Crop the image", "size": "1536x864",
                        "quality": "max", "output_format": "webp", "background": "transparent"}
        name, stream, mime_type = files["image[]"]
        assert (name, stream.read(), mime_type) == (source.name, b"source-image", "image/jpeg")
        return response(encoded_image(b"edited", "webp"))

    result = imaging.create_image(
        "Crop the image", "shared-key", model=model, source=source, size="1536 × 864", quality="max",
        output_format="webp", background="transparent", http=SimpleNamespace(post=post),
    )
    assert result == imaging.ImageResult(b"edited", "webp")
    assert source.read_bytes() == b"source-image"


@pytest.mark.parametrize("options", [
    {"model": "unknown"},
    {"size": "0x1024"}, {"size": "1025x1024"}, {"size": "512x512"},
    {"size": "2048x512"}, {"size": "3840x3840"}, {"size": "3856x2048"},
    {"output_format": "jpeg", "background": "transparent"},
])
def test_invalid_options_never_send_a_request(options):
    http = Mock()
    with pytest.raises(imaging.ImageError):
        imaging.create_image("Draw a tree", "shared-key", http=http, **options)
    http.post.assert_not_called()


def test_api_failure_reports_status_and_message():
    http = Mock()
    http.post.return_value = response({"error": {"message": "Model access required"}}, status=403)
    with pytest.raises(imaging.ImageError, match="HTTP 403.*Model access required"):
        imaging.create_image("Draw a tree", "shared-key", http=http)


def test_api_response_without_an_image_is_rejected():
    http = Mock()
    http.post.return_value = response({"data": [{"b64_json": "%%%"}]})
    with pytest.raises(imaging.ImageError):
        imaging.create_image("Draw a tree", "shared-key", http=http)
