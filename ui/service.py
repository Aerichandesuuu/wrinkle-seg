"""Upload validation and run isolation; scientific work belongs to the core."""

from __future__ import annotations

import io
import threading
import time
import uuid
import warnings
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from src.config.paths import PROJECT_ROOT, RUNTIME_ROOT
from src.inference.single_image import analyze_single_image


GUI_RUNS = RUNTIME_ROOT / "gui_runs"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
# The pinned parser temporarily patches a global loader; serialize GUI calls
# across Streamlit sessions without retaining models or mutable predictions.
ANALYSIS_LOCK = threading.Lock()


def inspect_upload(data: bytes, input_mode: str = "external") -> tuple[Image.Image, dict]:
    """Decode one JPEG/PNG for preview; inference receives the original bytes."""
    if input_mode not in {"external", "standardized"}:
        raise ValueError("Hãy chọn một loại ảnh đầu vào được hỗ trợ.")
    if not data:
        raise ValueError("Tệp ảnh đang trống. Hãy chọn ảnh JPG hoặc PNG.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Ảnh vượt quá giới hạn 20 MB. Hãy chọn tệp nhỏ hơn.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG"}:
                    raise ValueError("Định dạng ảnh chưa được hỗ trợ. Hãy chọn ảnh JPG hoặc PNG.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Hãy chọn một ảnh tĩnh, không dùng ảnh nhiều khung hình.")
                source.load()
                metadata = {"width": source.width, "height": source.height,
                            "format": source.format, "mode": source.mode}
                if input_mode == "standardized" and (
                    source.mode != "RGB" or source.size != (1024, 1024)
                ):
                    raise ValueError("Ảnh đã chuẩn hóa phải ở dạng RGB, kích thước 1024 × 1024 pixel.")
                preview = source.convert("RGB").copy()
        return preview, metadata
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        raise ValueError("Không đọc được tệp ảnh an toàn. Hãy chọn ảnh JPG hoặc PNG khác.") from error


def analyze_upload(data: bytes, input_mode: str = "external") -> dict[str, Any]:
    """Save bytes in a unique run, then call the canonical core exactly once."""
    _, metadata = inspect_upload(data, input_mode)
    GUI_RUNS.mkdir(parents=True, exist_ok=True)
    run_dir = GUI_RUNS / uuid.uuid4().hex
    run_dir.mkdir(exist_ok=False)
    suffix = ".jpg" if metadata["format"] == "JPEG" else ".png"
    upload_path = run_dir / ("upload" + suffix)
    with upload_path.open("xb") as handle:
        handle.write(data)
    queued_at = time.perf_counter()
    with ANALYSIS_LOCK:
        started = time.perf_counter()
        result = analyze_single_image(
            input_image=upload_path, output_dir=run_dir / "result", input_mode=input_mode
        )
        elapsed = time.perf_counter() - started
    return {"result": result, "analysis_seconds": elapsed,
            "queue_seconds": started - queued_at}


def result_file(result: dict, filename: str) -> Path:
    """Resolve a known output filename inside this GUI's run directory only."""
    directory = (RUNTIME_ROOT / result["artifacts"]["output_directory"]).resolve()
    directory.relative_to(GUI_RUNS.resolve())
    path = (directory / filename).resolve()
    if path.parent != directory:
        raise ValueError("Invalid result artifact path.")
    return path


def friendly_error(error: Exception) -> str:
    """Give safe Vietnamese guidance; caller logs the original exception privately."""
    raw = str(error)
    upload_messages = {
        'Hãy chọn một loại ảnh đầu vào được hỗ trợ.',
        'Tệp ảnh đang trống. Hãy chọn ảnh JPG hoặc PNG.',
        'Ảnh vượt quá giới hạn 20 MB. Hãy chọn tệp nhỏ hơn.',
        'Định dạng ảnh chưa được hỗ trợ. Hãy chọn ảnh JPG hoặc PNG.',
        'Hãy chọn một ảnh tĩnh, không dùng ảnh nhiều khung hình.',
        'Ảnh đã chuẩn hóa phải ở dạng RGB, kích thước 1024 × 1024 pixel.',
        'Không đọc được tệp ảnh an toàn. Hãy chọn ảnh JPG hoặc PNG khác.',
    }
    if raw in upload_messages:
        return raw
    message = raw.lower()
    if any(term in message for term in ("sha256", "checksum", "mismatch", "verification", "tamper", "conflicting parser")):
        return "Tệp mô hình hoặc dữ liệu tham chiếu không khớp bản đã cố định. Phân tích đã dừng; nhờ người cài đặt kiểm tra tệp gốc, không bỏ qua kiểm tra toàn vẹn."
    if "cuda" in message or "out of memory" in message:
        return "Chưa khởi tạo được thiết bị xử lý hoặc bộ nhớ không đủ. Hãy đóng tác vụ GPU khác và thử lại; nhờ người cài đặt kiểm tra cấu hình nếu lỗi tiếp diễn."
    if "segmentation checkpoint" in message or "best_model.pth" in message:
        return "Chưa tìm thấy tệp mô hình cần thiết. Nhờ người cài đặt cung cấp đúng mô hình U-Net đã cố định."
    if "parser" in message or "79999_iter" in message:
        return "Bộ tách vùng khuôn mặt chưa sẵn sàng. Cần đủ mã nguồn đã cố định và tệp mô hình parser riêng; nhờ người cài đặt kiểm tra."
    if "reference" in message or "per_sample_morphometry" in message or "wbal" in message:
        return "Chưa có bảng tham chiếu WBAL hợp lệ. Cần đúng bảng tham chiếu đã cố định; không thể tạo mức tương đối khi thiếu bảng này."
    if "checkpoint" in message or "state_dict" in message:
        return "Không khởi tạo được mô hình từ tệp đã cung cấp. Nhờ người cài đặt kiểm tra đúng tệp và môi trường; không thay mô hình khác để tiếp tục."
    if any(term in message for term in ("support", "roi", "face mask", "empty")):
        return "Chưa xác định được vùng khuôn mặt phù hợp. Hãy thử ảnh rõ, có khuôn mặt chiếm phần lớn khung hình."
    if any(term in message for term in ("image", "jpeg", "png", "decode", "unreadable")):
        return "Chưa đọc được ảnh để phân tích. Hãy thử một ảnh JPG hoặc PNG hợp lệ khác."
    if "python" in message or "config" in message:
        return "Môi trường xử lý hoặc cấu hình cố định chưa sẵn sàng. Nhờ người cài đặt kiểm tra môi trường Python 3.10.20 theo tài liệu."
    return "Phân tích chưa hoàn tất. Hãy kiểm tra ảnh và tài nguyên xử lý, rồi thử lại; nhờ người cài đặt xem nhật ký nếu lỗi tiếp diễn."
