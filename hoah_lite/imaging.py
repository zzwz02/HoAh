"""OpenAI Image API client for Sunburst models."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path

import requests

DEFAULT_MODEL = "gpt-image-2.6-sunburst"
MODELS = (DEFAULT_MODEL, "gpt-image-2.5-sunburst")
API_URL = "https://api.openai.com/v1/images"
QUALITIES = ("auto", "low", "medium", "high", "xhigh", "max")
FORMATS = ("png", "jpeg", "webp", "svg", "gif")
BACKGROUNDS = ("auto", "opaque", "transparent")
TRANSPARENT_FORMATS = ("png", "webp")
SOURCE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


class ImageError(Exception):
    pass


@dataclass(frozen=True)
class ImageResult:
    content: bytes
    output_format: str


def normalize_size(size: str) -> str:
    size = size.strip().lower()
    if size == "auto":
        return size
    match = re.fullmatch(r"([0-9]{1,4})\s*[x×]\s*([0-9]{1,4})", size)
    if match is None:
        raise ImageError("尺寸请输入 auto 或宽 × 高，例如 1536x864。")
    width, height = map(int, match.groups())
    if (
        min(width, height) == 0 or max(width, height) > 3840
        or width % 16 or height % 16 or max(width, height) > 3 * min(width, height)
        or not 655_360 <= width * height <= 8_294_400
    ):
        raise ImageError("宽和高须为 16 的倍数，每边最多 3840 像素，宽高比在 1:3 到 3:1 之间，总像素须为 655,360 到 8,294,400。")
    return f"{width}x{height}"


def create_image(
    prompt: str,
    api_key: str,
    *,
    model: str = DEFAULT_MODEL,
    source: Path | None = None,
    size: str = "auto",
    quality: str = "auto",
    output_format: str = "png",
    background: str = "auto",
    http=requests,
) -> ImageResult:
    """Generate an image, or edit the supplied raster image with the same options."""
    prompt = prompt.strip()
    if not 1 <= len(prompt) <= 32_000:
        raise ImageError("提示词长度须为 1 到 32,000 个字符。")
    if model not in MODELS:
        raise ImageError("请选择有效的图片模型。")
    if quality not in QUALITIES or output_format not in FORMATS or background not in BACKGROUNDS:
        raise ImageError("请选择有效的质量、格式和背景选项。")
    if background == "transparent" and output_format not in TRANSPARENT_FORMATS:
        raise ImageError("透明背景请选择 PNG 或 WebP 格式。")
    data = {
        "model": model,
        "prompt": prompt,
        "size": normalize_size(size),
        "quality": quality,
        "output_format": output_format,
        "background": background,
    }
    request_options = {"headers": {"Authorization": f"Bearer {api_key}"}, "timeout": (15, 900)}
    try:
        if source is None:
            response = http.post(f"{API_URL}/generations", json=data, **request_options)
        else:
            mime_type = SOURCE_TYPES.get(source.suffix.lower())
            if mime_type is None:
                raise ImageError("原图须为 PNG、JPEG 或 WebP 文件。")
            with source.open("rb") as image_file:
                response = http.post(
                    f"{API_URL}/edits", data=data,
                    files={"image[]": (source.name, image_file, mime_type)}, **request_options,
                )
    except requests.Timeout as exc:
        raise ImageError("等待 OpenAI 图片接口超时。") from exc
    except requests.RequestException as exc:
        raise ImageError(f"图片请求网络错误：{exc}") from exc
    except OSError as exc:
        raise ImageError(f"无法读取原图：{exc}") from exc

    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not response.ok:
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        raise ImageError(f"OpenAI 图片接口 HTTP {response.status_code}：{message or response.reason}")
    try:
        content = base64.b64decode(payload["data"][0]["b64_json"], validate=True)
        actual_format = payload.get("output_format") or output_format
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ImageError("OpenAI 返回的图片数据无法读取。") from exc
    if not content or actual_format not in FORMATS:
        raise ImageError("OpenAI 返回的图片数据为空或格式不受支持。")
    return ImageResult(content, actual_format)
