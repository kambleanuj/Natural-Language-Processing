"""Frozen, dated, hashed data snapshot for evaluation (CLAUDE.md: "never evaluate on live data").

`make`   copies the cleaned corpus (docs + chunk files) into data/snapshots/<name>/processed/,
         makes the copies read-only, and writes manifest.json with SHA-256 hashes of
         - every copied file,
         - the raw stores: append-only JSONL files are recorded as (byte length, hash of exactly
           those bytes), so documents added later do not break verification, but any change to
           the frozen part does,
         - every original file kept by the importers (PDFs etc.),
         - the source lists and cleaning configs, and the source code that produced the data.
         snapshot_id = first 12 hex digits of the manifest's own hash; put it in every result.
`verify` recomputes everything. Data differences are integrity problems; code/config changes
         since the snapshot are only notes (the code keeps evolving; the data must not).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

SNAP_DIR = Path("data/snapshots")
RAW_STORES = ["data/raw/sec/docs.jsonl", "data/raw/inbox/docs.jsonl", "data/raw/news_manual/docs.jsonl",
              "data/raw/inbox/corrections.jsonl"]
RAW_FILE_DIRS = ["data/raw/inbox/files", "data/raw/news_manual/files"]
EXTRA_RAW = ["data/raw/sec/companyfacts_2026-12-10.json"]
CONFIG_GLOBS = ["configs/sources/*.csv", "configs/cleaning/*.csv"]
CODE_GLOBS = ["src/ttwo/**/*.py"]


def sha256_file(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    left = limit
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20 if left is None else min(1 << 20, left))
            if not chunk:
                break
            h.update(chunk)
            if left is not None:
                left -= len(chunk)
                if left <= 0:
                    break
    return h.hexdigest()


def _files(globs: list[str]) -> list[Path]:
    return sorted({p for g in globs for p in Path(".").glob(g) if p.is_file()})


def build_manifest(name: str, processed: Path, snap: Path) -> dict:
    m = {"name": name, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "processed_from": str(processed), "processed": {}, "raw_stores": {}, "raw_files": {},
         "configs": {}, "code": {}}
    for p in sorted((snap / "processed").glob("*")):
        m["processed"][p.name] = sha256_file(p)
    for s in RAW_STORES + EXTRA_RAW:
        p = Path(s)
        if p.exists():
            size = p.stat().st_size
            lines = p.read_bytes().count(b"\n") if p.suffix == ".jsonl" else None
            m["raw_stores"][s] = {"bytes": size, "sha256_prefix": sha256_file(p, size), "lines": lines}
    for d in RAW_FILE_DIRS:
        for p in sorted(Path(d).glob("*")):
            m["raw_files"][str(p)] = sha256_file(p)
    for p in _files(CONFIG_GLOBS):
        m["configs"][str(p)] = sha256_file(p)
    for p in _files(CODE_GLOBS):
        m["code"][str(p)] = sha256_file(p)
    return m


def snapshot_id(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k not in ("created_utc", "snapshot_id")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]


def make(name: str, processed: Path) -> dict:
    snap = SNAP_DIR / name
    if snap.exists():
        raise SystemExit(f"{snap} already exists; snapshots are never overwritten. Pick a new name.")
    (snap / "processed").mkdir(parents=True)
    for p in sorted(processed.glob("*")):
        if p.is_file():
            dst = snap / "processed" / p.name
            shutil.copy2(p, dst)
            dst.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)       # read-only copy
    m = build_manifest(name, processed, snap)
    m["snapshot_id"] = snapshot_id(m)
    (snap / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    (snap / "manifest.json").chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return m


def verify(name: str) -> tuple[list[str], list[str]]:
    snap = SNAP_DIR / name
    m = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
    problems, notes = [], []
    for fn, h in m["processed"].items():
        p = snap / "processed" / fn
        if not p.exists() or sha256_file(p) != h:
            problems.append(f"processed changed: {fn}")
    for s, rec in m["raw_stores"].items():
        p = Path(s)
        if not p.exists() or p.stat().st_size < rec["bytes"] or sha256_file(p, rec["bytes"]) != rec["sha256_prefix"]:
            problems.append(f"raw store changed (frozen part): {s}")
    for s, h in m["raw_files"].items():
        if not Path(s).exists() or sha256_file(Path(s)) != h:
            problems.append(f"raw file changed or missing: {s}")
    for section in ("configs", "code"):
        for s, h in m[section].items():
            if not Path(s).exists() or sha256_file(Path(s)) != h:
                notes.append(f"{section} changed since snapshot: {s}")
    return problems, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Make or verify a frozen data snapshot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("name")
    mk.add_argument("--processed", type=Path, default=Path("data/processed/clean_v2"))
    vf = sub.add_parser("verify")
    vf.add_argument("name")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        m = make(a.name, a.processed)
        print(json.dumps({"snapshot_id": m["snapshot_id"], "processed_files": len(m["processed"]),
                          "raw_stores": {k: v["lines"] for k, v in m["raw_stores"].items()},
                          "raw_files": len(m["raw_files"]), "configs": len(m["configs"]),
                          "code_files": len(m["code"])}, indent=2))
        return 0
    problems, notes = verify(a.name)
    print("data intact" if not problems else "\n".join(problems))
    if notes:
        print(f"note: {len(notes)} code/config file(s) changed since the snapshot (fine for data)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
