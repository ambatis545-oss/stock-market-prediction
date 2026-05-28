"""One-off: convert app/*.py to UTF-8 (fixes Streamlit decode errors)."""

from __future__ import annotations

from pathlib import Path


def decode_best_effort(raw: bytes) -> str:
    # UTF-16 BOM
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")

    # Heuristic for UTF-16LE without BOM (lots of NUL bytes).
    if raw.count(b"\x00") > len(raw) // 4:
        return raw.decode("utf-16le", errors="replace")

    # Prefer UTF-8; fallback to Windows-1252 for random bytes.
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def main() -> None:
    app_dir = Path(__file__).resolve().parent / "app"
    for p in sorted(app_dir.rglob("*.py")):
        raw = p.read_bytes()
        text = decode_best_effort(raw)
        p.write_text(text, encoding="utf-8", newline="\n")
        print("fixed", p)


if __name__ == "__main__":
    main()

