"""Independently verify the original 21 checkpoint files without changing them."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit(archive):
    source = archive / "source_snapshot"
    expected = read(archive / "source_hashes.json")
    result = {}
    for row in read(source / "input_manifest.json"):
        name = row["tag"].replace(" ", "_")
        relative = f"records/{name}/model.pt"
        path = source / relative
        before = path.stat()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        after = path.stat()
        assert (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns), name
        assert sha == expected[relative] == read(archive / "results" / "records" / name / "COMPLETE.json")["checkpoint_sha256"], name
        result[name] = dict(sha256=sha, inode=after.st_ino, size=after.st_size,
                            mtime_ns=after.st_mtime_ns, ctime_ns=after.st_ctime_ns)
    assert len(result) == 21
    return dict(archive=str(archive.resolve()), checkpoints=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    value = audit(args.archive)
    if args.compare:
        assert read(args.compare) == value, "Checkpoint content or modification metadata changed"
    args.out.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Verified all 21 original checkpoints" + ("; before/after identical" if args.compare else ""), flush=True)


if __name__ == "__main__":
    main()
