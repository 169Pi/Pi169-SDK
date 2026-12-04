import base64
from unittest.mock import MagicMock, patch

import pytest

from pi169 import (
    UnsupportedParamsError,
    build_multimodal_content,
    encode_image,
    extract_video_frames,
)


def test_encode_image_from_local_file(tmp_path):
    img_path = tmp_path / "sample.png"
    raw_bytes = b"\x89PNG\r\n\x1a\nfake_png_bytes"
    img_path.write_bytes(raw_bytes)

    block = encode_image(img_path)
    expected_b64 = base64.b64encode(raw_bytes).decode("utf-8")

    assert block == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{expected_b64}"},
    }


def test_encode_image_from_url_and_data_url():
    http_url = "https://example.com/chart.png"
    assert encode_image(http_url) == {
        "type": "image_url",
        "image_url": {"url": http_url},
    }

    data_url = "data:image/jpeg;base64,/9j/4AAQ"
    assert encode_image(data_url) == {
        "type": "image_url",
        "image_url": {"url": data_url},
    }


def test_encode_image_from_bytes_and_pil_duck_type():
    raw = b"jpeg-bytes"
    block_bytes = encode_image(raw, mime_type="image/jpeg")
    assert block_bytes["image_url"]["url"].startswith("data:image/jpeg;base64,")

    class FakePILImage:
        def save(self, buffer, format="PNG"):
            buffer.write(b"pil-encoded-png")

    block_pil = encode_image(FakePILImage())
    expected_b64 = base64.b64encode(b"pil-encoded-png").decode("utf-8")
    assert block_pil["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"


def test_encode_image_errors():
    with pytest.raises(FileNotFoundError):
        encode_image("non_existent_image.png")

    with pytest.raises(UnsupportedParamsError):
        encode_image(12345)


def test_extract_video_frames_with_mock_cv2(tmp_path):
    video_file = tmp_path / "demo.mp4"
    video_file.write_bytes(b"fake-mp4-header")

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.side_effect = lambda prop: 10.0 if prop == 5 else 20
    mock_cap.read.return_value = (True, "fake_frame_array")

    mock_buf = MagicMock()
    mock_buf.tobytes.return_value = b"fake_jpeg_frame"

    mock_cv2 = MagicMock()
    mock_cv2.CAP_PROP_FPS = 5
    mock_cv2.CAP_PROP_FRAME_COUNT = 7
    mock_cv2.CAP_PROP_POS_FRAMES = 1
    mock_cv2.IMWRITE_JPEG_QUALITY = 1
    mock_cv2.VideoCapture.return_value = mock_cap
    mock_cv2.imencode.return_value = (True, mock_buf)

    with patch.dict("sys.modules", {"cv2": mock_cv2}):
        blocks = extract_video_frames(video_file, max_frames=3, include_timestamps=True)

    assert len(blocks) == 6
    assert blocks[0] == {"type": "text", "text": "[Video Frame at 00:00.00]"}
    assert blocks[1]["type"] == "image_url"
    assert blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert blocks[4] == {"type": "text", "text": "[Video Frame at 00:01.90]"}
    mock_cap.release.assert_called_once()


def test_extract_video_frames_missing_file():
    mock_cv2 = MagicMock()
    with patch.dict("sys.modules", {"cv2": mock_cv2}):
        with pytest.raises(FileNotFoundError):
            extract_video_frames("missing_video.mp4")


def test_build_multimodal_content(tmp_path):
    img_path = tmp_path / "chart.jpg"
    img_path.write_bytes(b"fake-jpg")

    blocks = build_multimodal_content(
        text="Analyze this",
        images=[img_path, "https://example.com/logo.png"],
    )

    assert len(blocks) == 3
    assert blocks[0] == {"type": "text", "text": "Analyze this"}
    assert blocks[1]["type"] == "image_url"
    assert blocks[2] == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/logo.png"},
    }