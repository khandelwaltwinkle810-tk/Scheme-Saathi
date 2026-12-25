"""Download the Noto fonts used by the Readiness Pack PDF into assets/fonts/ (standard library only).

python download_fonts.py          # skips files that already exist
python download_fonts.py --force  # re-download everything

Fonts: Noto Sans + Noto Sans Devanagari, SIL Open Font License 1.1 (free to bundle and redistribute).
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
BASE = "https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts"
FILES = {
    "NotoSans-Regular.ttf": f"{BASE}/NotoSans/hinted/ttf/NotoSans-Regular.ttf",
    "NotoSans-Bold.ttf": f"{BASE}/NotoSans/hinted/ttf/NotoSans-Bold.ttf",
    "NotoSansDevanagari-Regular.ttf": f"{BASE}/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Regular.ttf",
    "NotoSansDevanagari-Bold.ttf": f"{BASE}/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Bold.ttf",
    "OFL.txt": "https://raw.githubusercontent.com/notofonts/devanagari/main/OFL.txt",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = parser.parse_args()
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, url in FILES.items():
        target = FONTS_DIR / name
        if target.exists() and target.stat().st_size > 0 and not args.force:
            print(f"ok     {name} (already present)")
            continue
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                data = resp.read()
            if name.endswith(".ttf") and data[:4] not in (b"\x00\x01\x00\x00", b"true", b"OTTO"):
                raise ValueError("response is not a font file")
            target.write_bytes(data)
            print(f"saved  {name} ({len(data):,} bytes)")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAILED {name}: {exc}\n       download manually: {url}", file=sys.stderr)
    print(f"\nFonts folder: {FONTS_DIR}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
