"""
Multimodal helpers (image encoding and video frame extraction) for Alpie Seed.
"""

import base64
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from pi169.exceptions import UnsupportedParamsError


def encode_image(
    source: Union[str, Path, bytes, Any],
    mime_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convert an image source into an OpenAI/Alpie-compatible image_url content block.

    Args:
        source: Can be:
            - A local file path (`str` or `pathlib.Path`)
            - An HTTP/HTTPS URL or existing `data:image/...` URL (`str`)
            - Raw image `bytes`
            - A `PIL.Image.Image` instance
        mime_type: Optional MIME type override (e.g., "image/png", "image/jpeg").

    Returns:
        Dict[str, Any]: `{"type": "image_url", "image_url": {"url": ...}}`
    """
    if isinstance(source, str):
        if source.startswith(("http://", "https://", "data:")):
            return {
                "type": "image_url",
                "image_url": {"url": source},
            }
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {source}")
        detected_mime, _ = mimetypes.guess_type(str(path))
        resolved_mime = mime_type or detected_mime or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{resolved_mime};base64,{encoded}"},
        }

    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"Image file not found: {source}")
        detected_mime, _ = mimetypes.guess_type(str(source))
        resolved_mime = mime_type or detected_mime or "image/png"
        encoded = base64.b64encode(source.read_bytes()).decode("utf-8")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{resolved_mime};base64,{encoded}"},
        }

    if isinstance(source, bytes):
        resolved_mime = mime_type or "image/png"
        encoded = base64.b64encode(source).decode("utf-8")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{resolved_mime};base64,{encoded}"},
        }

    # Duck-typed support for PIL.Image.Image without requiring Pillow globally
    if hasattr(source, "save") and callable(source.save):
        import io

        buffer = io.BytesIO()
        fmt = "PNG" if (mime_type in (None, "image/png")) else "JPEG"
        resolved_mime = mime_type or "image/png"
        source.save(buffer, format=fmt)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{resolved_mime};base64,{encoded}"},
        }

    raise UnsupportedParamsError(f"Unsupported image source type: {type(source)}")


def _format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS.ms."""
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:05.2f}"


def extract_video_frames(
    video_path: Union[str, Path],
    max_frames: int = 8,
    fps: Optional[float] = None,
    include_timestamps: bool = True,
    jpeg_quality: int = 85,
) -> List[Dict[str, Any]]:
    """
    Sample representative frames from a video file into multimodal content blocks.

    Requires `opencv-python-headless` (`pip install pi169[video]`).

    Args:
        video_path: Path to the local video file (e.g., .mp4, .mov, .avi).
        max_frames: Maximum number of frames to extract (default 8).
        fps: Optional target sampling rate in frames per second. If None,
            frames are sampled evenly across the entire video up to `max_frames`.
        include_timestamps: Whether to insert a text timestamp block before each frame.
        jpeg_quality: JPEG compression quality (1-100) for encoded frames.

    Returns:
        List[Dict[str, Any]]: Content blocks ready for a user message `content` list.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Video frame extraction requires OpenCV. "
            "Install it with: pip install pi169[video] (or pip install opencv-python-headless)"
        ) from exc

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if max_frames <= 0:
        raise UnsupportedParamsError("max_frames must be greater than 0.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            raise ValueError(f"Video appears to have 0 frames: {video_path}")

        if fps is not None and fps > 0:
            step = max(1, int(round(native_fps / fps)))
            indices = list(range(0, total_frames, step))[:max_frames]
        else:
            count = min(max_frames, total_frames)
            if count == 1:
                indices = [0]
            else:
                indices = [
                    int(round(i * (total_frames - 1) / (count - 1)))
                    for i in range(count)
                ]

        content_blocks: List[Dict[str, Any]] = []
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]

        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            success, buffer = cv2.imencode(".jpg", frame, encode_params)
            if not success:
                continue

            if include_timestamps:
                ts = _format_timestamp(frame_idx / native_fps)
                content_blocks.append({"type": "text", "text": f"[Video Frame at {ts}]"})

            b64_frame = base64.b64encode(buffer.tobytes()).decode("utf-8")
            content_blocks.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_frame}"},
                }
            )

        if not content_blocks:
            raise ValueError(f"Failed to decode any frames from video: {video_path}")

        return content_blocks
    finally:
        cap.release()


def build_multimodal_content(
    text: Optional[str] = None,
    images: Optional[Sequence[Union[str, Path, bytes, Any]]] = None,
    video: Optional[Union[str, Path]] = None,
    max_video_frames: int = 8,
    video_fps: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Build a structured multimodal `content` list from text, images, and/or a video.

    Example:
        >>> content = build_multimodal_content(
        ...     text="What happens in this clip and image?",
        ...     images=["diagram.png"],
        ...     video="demo.mp4",
        ... )
        >>> response = client.chat.completions.create(
        ...     model="alpie_seed",
        ...     messages=[{"role": "user", "content": content}],
        ... )
    """
    blocks: List[Dict[str, Any]] = []

    if text:
        blocks.append({"type": "text", "text": text})

    if images:
        for img in images:
            blocks.append(encode_image(img))

    if video is not None:
        blocks.extend(
            extract_video_frames(
                video_path=video,
                max_frames=max_video_frames,
                fps=video_fps,
            )
        )

    return blocks