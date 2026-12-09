"""Verify the SHA-256 digests of the files distributed in this study snapshot."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest = ROOT / "SHA256SUMS.txt"
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or modified file: {name}")
        checked += 1
    if not checked:
        raise SystemExit("Empty checksum manifest")
    print(f"Verified {checked} distributed files.")


if __name__ == "__main__":
    main()
