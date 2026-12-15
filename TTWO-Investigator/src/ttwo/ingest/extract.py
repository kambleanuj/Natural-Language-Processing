"""Run entity + relation extraction over a cleaned corpus (incremental, per document).

Writes <dir>/entities.jsonl (one line per document: doc_id + entity list) and
<dir>/relations.jsonl (one line per relation, with doc_id and the evidence sentence).
Documents already present in entities.jsonl are skipped, so new documents are added without
re-processing old ones. Change the gazetteer -> delete both files to re-run everything.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from ttwo.ingest import entities as E
from ttwo.ingest import relations as R


def run(docs_path: Path, out_dir: Path) -> dict:
    ent_path, rel_path = out_dir / "entities.jsonl", out_dir / "relations.jsonl"
    done = set()
    if ent_path.exists():
        done = {json.loads(l)["doc_id"] for l in ent_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    matcher = E.GazetteerMatcher(E.load_gazetteer())
    stats = Counter()
    with ent_path.open("a", encoding="utf-8") as fe, rel_path.open("a", encoding="utf-8") as fr:
        for line in docs_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d["doc_id"] in done:
                stats["docs_skipped"] += 1
                continue
            ents = E.extract_entities(d["text"], matcher)
            fe.write(json.dumps({"doc_id": d["doc_id"], "entities": [e.as_dict() for e in ents]}) + "\n")
            for r in R.extract_relations(d["text"], ents, d["norm"].get("reported_period")):
                r["doc_id"] = d["doc_id"]
                r["evidence"] = d["text"][r["sentence"][0]:r["sentence"][1]]
                fr.write(json.dumps(r, ensure_ascii=False) + "\n")
                stats[r["relation"]] += 1
            stats["docs_added"] += 1
            stats["entities"] += len(ents)
    return dict(stats)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=Path("data/processed/clean_v3"))
    a = ap.parse_args()
    print(json.dumps(run(a.dir / "docs.jsonl", a.dir), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
