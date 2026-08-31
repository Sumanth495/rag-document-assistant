"""CLI: index every supported document in a folder.

Usage:
    python scripts/ingest_docs.py --path ./data/uploads
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from app.ingestion.chunker import SemanticChunker
from app.ingestion.parser import parse_folder
from app.retrieval.bm25_index import BM25Index
from app.retrieval.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="Folder of documents to index")
    args = parser.parse_args()

    folder = Path(args.path)
    if not folder.exists():
        raise SystemExit(f"Folder not found: {folder}")

    print(f"Parsing documents in {folder} ...")
    pages = parse_folder(folder)
    print(f"  {len(pages)} page/section blocks parsed")

    print("Chunking (semantic)...")
    chunker = SemanticChunker()
    chunks = chunker.chunk_pages(pages)
    print(f"  {len(chunks)} chunks created")

    print("Embedding + indexing into vector store...")
    vector_store = VectorStore()
    vector_store.add_chunks(chunks)

    print("Building BM25 sparse index...")
    bm25 = BM25Index()
    bm25.build(chunks)

    print(f"Done. Vector store now has {vector_store.count()} chunks indexed.")


if __name__ == "__main__":
    main()
