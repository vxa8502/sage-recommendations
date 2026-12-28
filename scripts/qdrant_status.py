"""
Check the Qdrant collection and its corpus anchor, or stamp the anchor.

Usage:
    python scripts/qdrant_status.py
    python scripts/qdrant_status.py --stamp-anchor [--force]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from sage.config import DATA_DIR

DEFAULT_ANCHOR = DATA_DIR / "indexed_product_ids.json"


def show_status(anchor: Path) -> None:
    from sage.adapters.vector_store import (
        get_client,
        get_collection_info,
        get_corpus_anchor,
    )
    from sage.services.corpus_alignment import get_corpus_alignment_status

    print(f"qdrant_url_configured: {bool(os.getenv('QDRANT_URL'))}")
    print(
        "llm_credentials_configured: "
        f"{bool(os.getenv('ANTHROPIC_API_KEY') or os.getenv('OPENAI_API_KEY'))}"
    )
    try:
        client = get_client()
        info = get_collection_info(client)
    except Exception as exc:
        raise SystemExit(f"Qdrant not reachable: {exc}") from exc

    for key, value in info.items():
        print(f"{key}: {value}")

    remote_anchor = get_corpus_anchor(client)
    print(f"remote_anchor_present: {remote_anchor is not None}")
    if isinstance(remote_anchor, dict):
        for key in (
            "corpus_fingerprint",
            "chunk_count",
            "collection_points_count",
            "stamped_at",
        ):
            if key in remote_anchor:
                print(f"remote_{key}: {remote_anchor[key]}")

    aligned, details = get_corpus_alignment_status(anchor_path=anchor)
    print(f"corpus_alignment_ready: {aligned}")
    if aligned:
        for key in ("corpus_fingerprint", "chunk_count", "collection_points_count"):
            if key in details:
                print(f"alignment_{key}: {details[key]}")
    elif "error" in details:
        print(f"corpus_alignment_error: {details['error']}")


def stamp_anchor(anchor: Path, force: bool) -> None:
    from sage.services.corpus_alignment import CorpusAlignmentError, stamp_corpus_anchor

    try:
        result = stamp_corpus_anchor(anchor_path=anchor, force=force)
    except CorpusAlignmentError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    for key, value in result.items():
        print(f"{key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--stamp-anchor",
        action="store_true",
        help="Write the local corpus anchor into Qdrant metadata",
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        default=DEFAULT_ANCHOR,
        help="Local corpus anchor JSON (default: data/indexed_product_ids.json)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Stamp even if live points_count differs from the local chunk_count",
    )
    args = parser.parse_args()
    if args.stamp_anchor:
        stamp_anchor(args.anchor, args.force)
    else:
        show_status(args.anchor)


if __name__ == "__main__":
    main()
