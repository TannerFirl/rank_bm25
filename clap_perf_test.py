#!/usr/bin/env python3
"""
Standalone, deterministic benchmark harness for BM25.get_scores.

Builds a fixed synthetic corpus (seeded RNG, no wall-clock dependence),
builds a BM25Okapi index once (untimed), then times repeated calls to
get_scores() for a fixed set of queries. This isolates exactly the code
path touched by the "precompute per-term postings" optimization
(rank_bm25.py: BM25._initialize / BM25._term_freq_vector / BM25Okapi.get_scores).

Prints exactly one machine-parseable line:
    PERF_TIME_SEC=<float seconds>
"""

import random
import time

from rank_bm25 import BM25Okapi

NUM_DOCS = 20000
DOC_LEN = 80
VOCAB_SIZE = 5000
NUM_QUERIES = 50
QUERY_LEN = 6
QUERY_REPEATS = 20  # repeat the query set this many times to get measurable duration
SEED = 12345


def build_corpus():
    rng = random.Random(SEED)
    vocab = [f"word{i}" for i in range(VOCAB_SIZE)]
    corpus = [
        [rng.choice(vocab) for _ in range(DOC_LEN)]
        for _ in range(NUM_DOCS)
    ]
    return corpus, vocab


def build_queries(vocab):
    rng = random.Random(SEED + 1)
    return [
        [rng.choice(vocab) for _ in range(QUERY_LEN)]
        for _ in range(NUM_QUERIES)
    ]


def main():
    corpus, vocab = build_corpus()
    queries = build_queries(vocab)

    # Index build is untimed setup, not the code path under test's steady-state
    # cost; only get_scores (the documented, primary query API) is timed below.
    bm25 = BM25Okapi(corpus)

    start = time.perf_counter()
    for _ in range(QUERY_REPEATS):
        for q in queries:
            bm25.get_scores(q)
    elapsed = time.perf_counter() - start

    print(f"PERF_TIME_SEC={elapsed}")


if __name__ == "__main__":
    main()
