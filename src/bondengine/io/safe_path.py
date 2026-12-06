"""Safe input path validation and file loading (IO-3, section 8.5)."""

from __future__ import annotations

from pathlib import Path

from bondengine.config import ALLOWED_UPLOAD_EXTENSIONS, MAX_BODY_BYTES
from bondengine.errors import BondEngineError, ErrorCode


def validate_input_path(
    raw_path: str | Path,
    base_dir: Path | None = None,
    allowed_extensions: tuple[str, ...] = ALLOWED_UPLOAD_EXTENSIONS,
) -> Path:
    """Validate file path against traversal, disallowed extensions, and size limits."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise BondEngineError(
            code=ErrorCode.PATH_TRAVERSAL,
            field="path",
            message="Null byte in file path is not allowed.",
        )

    candidate = Path(raw_str)
    if base_dir is not None:
        base_resolved = base_dir.resolve()
        resolved = (base_resolved / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise BondEngineError(
                code=ErrorCode.PATH_TRAVERSAL,
                field="path",
                message=f"Path '{raw_str}' escapes allowed directory.",
            ) from exc
    else:
        if ".." in candidate.parts:
            raise BondEngineError(
                code=ErrorCode.PATH_TRAVERSAL,
                field="path",
                message=f"Path traversal segment '..' is not allowed in '{raw_str}'.",
            )
        resolved = candidate.resolve()

    suffix = resolved.suffix.lower()
    if suffix not in allowed_extensions:
        raise BondEngineError(
            code=ErrorCode.INVALID_FILE_TYPE,
            field="path",
            message=f"File extension '{suffix}' is not allowed. Allowed: {', '.join(allowed_extensions)}.",
            details={"extension": suffix, "allowed": list(allowed_extensions)},
        )
    return resolved


def read_safe_utf8_bytes(
    raw_path: str | Path,
    base_dir: Path | None = None,
    max_bytes: int = MAX_BODY_BYTES,
) -> bytes:
    """Read a validated `.json` or `.csv` file with size check and UTF-8 validation."""
    resolved = validate_input_path(raw_path, base_dir=base_dir)
    if not resolved.is_file():
        raise BondEngineError(
            code=ErrorCode.PARSE_ERROR,
            field="path",
            message=f"Input file does not exist: {resolved.name}",
        )
    size = resolved.stat().st_size
    if size > max_bytes:
        raise BondEngineError(
            code=ErrorCode.FILE_TOO_LARGE,
            field="path",
            message=f"File size {size} bytes exceeds maximum {max_bytes} bytes.",
            details={"size_bytes": size, "max_bytes": max_bytes},
        )
    data = resolved.read_bytes()
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BondEngineError(
            code=ErrorCode.PARSE_ERROR,
            field="path",
            message="File must be valid UTF-8.",
        ) from exc
    return data
