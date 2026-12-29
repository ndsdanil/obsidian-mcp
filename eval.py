"""
Evaluation script for the Obsidian Hybrid Graph-RAG retrieval pipeline.
Measures standard Information Retrieval (IR) metrics over the local LanceDB index:
1. Hit Rate@1 (Top-1 Accuracy): Fraction of queries where the expected note is ranked #1.
2. Hit Rate@3 (Recall@3): Fraction of queries where the expected note appears in the top 3 results.
3. MRR (Mean Reciprocal Rank): Average of 1/rank of the first relevant note (1.0 = always #1).
4. Average Latency (ms): End-to-end CPU embedding + LanceDB vector search time per query.

Usage:
    python eval.py --generate-sample   # Creates a starter eval_dataset.json from your indexed notes
    python eval.py                     # Runs evaluation and prints benchmark metrics
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import config
import indexer

DATASET_PATH = config.PROJECT_DIR / "eval_dataset.json"


def generate_sample_dataset() -> None:
    """
    Inspects the existing LanceDB table and generates a starter evaluation dataset
    using actual note titles from your vault so you can easily customize the questions.
    """
    table = indexer.get_db_table()
    if table.count_rows() == 0:
        print("Error: LanceDB index is empty. Run server.py once to index your vault first.")
        return

    df = table.to_pandas()[["note_title", "heading", "text"]].drop_duplicates(subset=["note_title"])
    sample_cases: List[Dict[str, str]] = []

    for _, row in df.head(10).iterrows():
        title = row["note_title"]
        heading = row["heading"]
        sample_cases.append(
            {
                "query": f"Information about {title} and {heading}",
                "expected_note": title,
            }
        )

    DATASET_PATH.write_text(json.dumps(sample_cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Created sample dataset with {len(sample_cases)} cases at: {DATASET_PATH}")
    print("Tip: Edit 'query' fields in eval_dataset.json with realistic natural-language questions!")


def run_evaluation(top_k: int = 3) -> None:
    """
    Runs all test queries from eval_dataset.json against LanceDB and computes
    Hit Rate@1, Hit Rate@K, MRR, and query latency.
    """
    if not DATASET_PATH.exists():
        print(f"Dataset not found at {DATASET_PATH}. Generating a sample dataset first...\n")
        generate_sample_dataset()
        return

    cases: List[Dict[str, str]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if not cases:
        print("eval_dataset.json is empty. Add test cases and re-run.")
        return

    table = indexer.get_db_table()
    if table.count_rows() == 0:
        print("Error: LanceDB index is empty.")
        return

    # Warm up the CPU embedding model so first-query cold start doesn't skew latency metrics
    embedder = indexer.get_embedder()
    _ = embedder.encode("query: warmup", normalize_embeddings=True)

    hits_at_1 = 0
    hits_at_k = 0
    reciprocal_ranks: List[float] = []
    latencies_ms: List[float] = []

    print(f"Running RAG evaluation on {len(cases)} queries (Top-{top_k})...\n")
    print("-" * 75)

    for i, case in enumerate(cases, start=1):
        query = case["query"]
        expected = case["expected_note"].strip().lower()

        start_time = time.perf_counter()
        query_vec = embedder.encode(f"query: {query}", normalize_embeddings=True).tolist()
        # Fetch more chunks so deduplicating by note_title still yields at least top_k unique notes
        results = table.search(query_vec).limit(top_k * 3).to_pandas()
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Deduplicate chunk hits into ordered unique note titles
        ranked_notes: List[str] = []
        for title in results["note_title"].tolist():
            norm_title = title.strip().lower()
            if norm_title not in ranked_notes:
                ranked_notes.append(norm_title)
            if len(ranked_notes) >= top_k:
                break

        # Calculate rank metrics
        rank = None
        if expected in ranked_notes:
            rank = ranked_notes.index(expected) + 1
            hits_at_k += 1
            if rank == 1:
                hits_at_1 += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        status_icon = f"HIT (#{rank})" if rank else "MISS"
        print(f"[{i:02d}] {status_icon:<10} | {elapsed_ms:5.1f} ms | Query: '{query}'")
        if not rank:
            print(f"     Expected: '{case['expected_note']}' | Got: {ranked_notes}")

    total = len(cases)
    hr_1 = (hits_at_1 / total) * 100.0
    hr_k = (hits_at_k / total) * 100.0
    mrr = sum(reciprocal_ranks) / total
    avg_latency = sum(latencies_ms) / total

    print("-" * 75)
    print("\n=== RAG RETRIEVAL BENCHMARK SUMMARY ===")
    print(f"Total Queries   : {total}")
    print(f"Hit Rate@1      : {hr_1:.1f}% ({hits_at_1}/{total})")
    print(f"Hit Rate@{top_k}      : {hr_k:.1f}% ({hits_at_k}/{total})")
    print(f"MRR@{top_k}           : {mrr:.3f}")
    print(f"Avg Latency     : {avg_latency:.1f} ms (CPU embedding + LanceDB search)")
    print("=======================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Obsidian RAG retrieval quality.")
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate a starter eval_dataset.json from indexed Obsidian notes.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Cutoff K for Hit Rate@K and MRR@K (default: 3).",
    )
    args = parser.parse_args()

    if args.generate_sample:
        generate_sample_dataset()
    else:
        run_evaluation(top_k=args.top_k)
