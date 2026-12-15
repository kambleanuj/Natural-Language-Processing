"""Offline test for the snapshot: freeze, append (allowed), tamper (detected)."""
import json

from ttwo import snapshot


def test_make_verify_append_and_tamper(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "data/raw/sec/docs.jsonl"
    raw.parent.mkdir(parents=True)
    raw.write_text('{"doc_id": "a"}\n')
    proc = tmp_path / "data/processed/clean_vX"
    proc.mkdir(parents=True)
    (proc / "docs.jsonl").write_text('{"doc_id": "a", "text": "clean"}\n')

    m = snapshot.make("snap_test", proc)
    assert len(m["snapshot_id"]) == 12 and m["raw_stores"]["data/raw/sec/docs.jsonl"]["lines"] == 1
    assert snapshot.verify("snap_test") == ([], [])

    with raw.open("a") as f:                      # appending new documents is fine
        f.write('{"doc_id": "b"}\n')
    assert snapshot.verify("snap_test")[0] == []

    raw.write_text('{"doc_id": "CHANGED"}\n{"doc_id": "b"}\n')   # editing frozen data is not
    assert snapshot.verify("snap_test")[0]

    try:
        snapshot.make("snap_test", proc)
        raise AssertionError("overwrote an existing snapshot")
    except SystemExit:
        pass
