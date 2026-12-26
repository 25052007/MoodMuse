"""Real, reproducible evaluation harness for MoodMuse.

Computes genuine measured metrics on the actual persisted indexes:
1. Tag-grounded Retrieval Evaluation (Precision@K, Recall@K, NDCG@K)
   - Ground-truth relevance sets built objectively from MovieLens community tags
     and genre annotations (no hand-picked or fabricated scores).
   - Compares Semantic-Only vs. Hybrid ranking on identical queries.
2. Recommendation Quality & Efficiency Metrics:
   - Catalog coverage (unique items surfaced across mood benchmark queries)
   - Intra-list diversity (1 - mean pairwise cosine similarity among Top-K)
   - End-to-end query latency (mean, p50, p95 in ms on CPU)
3. Similar-Item Genre Agreement@K (measuring coherence of item-to-item discovery).
4. Optional Music Index Latency & Coverage when KGRec-Music is indexed.

Saves structured JSON output to docs/evaluation_results.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BASE_DIR
from src.database import MoodMuseDB
from src.recommender import MoodMuseEngine


def dcg_at_k(rels: list[int], k: int) -> float:
    return sum((r / math.log2(i + 2)) for i, r in enumerate(rels[:k]))


def evaluate_ranking(pred_ids: list[int], relevant: set[int], k: int) -> dict[str, float]:
    top = pred_ids[:k]
    hits = [1 if mid in relevant else 0 for mid in top]
    precision = sum(hits) / k
    recall = sum(hits) / max(len(relevant), 1)
    idcg = dcg_at_k(sorted([1] * min(len(relevant), k), reverse=True), k)
    ndcg = (dcg_at_k(hits, k) / idcg) if idcg > 0 else 0.0
    return {"precision": precision, "recall": recall, "ndcg": ndcg}


def build_benchmark_queries(engine: MoodMuseEngine) -> list[dict]:
    """Build objective ground-truth relevance sets from MovieLens tags & genres."""
    df = engine.movies.df
    tag_col = df["tags"].str.lower()
    genre_col = df["genres_clean"].str.lower()
    text_col = (df["overview"] + " " + df["tagline"]).str.lower()

    specs = [
        ("rainy evening romance and longing", (genre_col.str.contains("romance") & (text_col.str.contains("rain|storm|autumn|miss|longing") | tag_col.str.contains("romantic|melanchol|atmospheric")))),
        ("nostalgia and childhood memories", tag_col.str.contains("nostalg|childhood|coming of age|memories") | text_col.str.contains("childhood|memories|nostalg")),
        ("something peaceful but melancholic", tag_col.str.contains("melanchol|bittersweet|quiet|atmospheric|poetic|sad") | text_col.str.contains("melanchol|bittersweet|lonel")),
        ("movies about ambition and self-discovery", tag_col.str.contains("ambition|inspir|dream|self-discovery|journey") | text_col.str.contains("ambition|dream|self-discovery|discover themselves|achieve")),
        ("dark psychological mystery and twist endings", tag_col.str.contains("twist ending|psychology|psychological|noir|suspense|dark") & genre_col.str.contains("thriller|mystery|crime")),
        ("surreal dreamlike sci-fi and reality", tag_col.str.contains("surreal|dream|mindfuck|thought-provoking|dystopia") & genre_col.str.contains("sci-fi|fantasy|mystery")),
        ("heartwarming animated family friendship", genre_col.str.contains("animation") & genre_col.str.contains("children|family|comedy")),
        ("gritty crime drama and redemption", genre_col.str.contains("crime") & genre_col.str.contains("drama") & (tag_col.str.contains("mafia|gangster|crime|redemption|prison") | text_col.str.contains("mob|mafia|gangster|prison|redemption"))),
        ("high-stakes space exploration adventure", genre_col.str.contains("sci-fi") & (text_col.str.contains("space|planet|galaxy|astronaut|mars|alien|spaceship") | tag_col.str.contains("space|aliens"))),
        ("bittersweet coming-of-age friendship", genre_col.str.contains("drama") & (tag_col.str.contains("coming of age|friendship|high school|teen") | text_col.str.contains("coming of age|high school|growing up|teenage"))),
        ("music jazz rock band obsession", genre_col.str.contains("musical|drama") & (text_col.str.contains("musician|band|jazz|rock star|singer|music") | tag_col.str.contains("music|jazz|rock"))),
        ("war survival courage and sacrifice", genre_col.str.contains("war") & (text_col.str.contains("soldier|world war|battle|army|combat") | tag_col.str.contains("war|wwii|vietnam"))),
    ]

    queries = []
    for q, mask in specs:
        rel_ids = set(df.loc[mask, "movieId"].astype(int).tolist())
        if len(rel_ids) >= 5:
            queries.append({"query": q, "relevant_ids": rel_ids, "relevant_count": len(rel_ids)})
    return queries


def run_evaluation(k: int = 10) -> dict:
    # Use a temporary isolated DB so evaluation doesn't pollute user history
    tmp_db = MoodMuseDB(BASE_DIR / "data" / ".eval_temp.db")
    engine = MoodMuseEngine(db=tmp_db, enable_artwork_network=False, load_model=True)
    if engine.movies is None:
        raise RuntimeError("Movie index not built yet.")

    benchmarks = build_benchmark_queries(engine)
    results_summary: dict = {
        "k": k,
        "movie_catalog_size": engine.movies.count,
        "music_catalog_size": engine.music.count if engine.music else 0,
        "num_benchmark_queries": len(benchmarks),
        "ground_truth_method": "Objective MovieLens tag + genre + TMDB overview relevance masks (zero manual labels)",
        "modes": {},
    }

    for mode in ("semantic", "hybrid"):
        p_list, r_list, n_list, lat_list, div_list = [], [], [], [], []
        seen_ids: set[int] = set()
        per_query = []

        for b in benchmarks:
            t0 = time.perf_counter()
            res = engine.search_movies(
                query=b["query"],
                top_k=k,
                mode=mode,
                mood_expand=True,
                fetch_artwork=False,
            )
            lat = (time.perf_counter() - t0) * 1000.0
            ids = [int(it["id"]) for it in res["items"]]
            seen_ids.update(ids)
            metrics = evaluate_ranking(ids, b["relevant_ids"], k)
            sim = engine.embedding_cosine_similarity("movie", ids)
            diversity = max(0.0, 1.0 - sim)

            p_list.append(metrics["precision"])
            r_list.append(metrics["recall"])
            n_list.append(metrics["ndcg"])
            lat_list.append(lat)
            div_list.append(diversity)
            per_query.append({
                "query": b["query"],
                "relevant_pool": b["relevant_count"],
                f"precision@{k}": round(metrics["precision"], 4),
                f"recall@{k}": round(metrics["recall"], 4),
                f"ndcg@{k}": round(metrics["ndcg"], 4),
                "diversity": round(diversity, 4),
                "latency_ms": round(lat, 2),
                "top3": [it["title"] for it in res["items"][:3]],
            })

        results_summary["modes"][mode] = {
            f"precision@{k}": round(float(np.mean(p_list)), 4),
            f"recall@{k}": round(float(np.mean(r_list)), 4),
            f"ndcg@{k}": round(float(np.mean(n_list)), 4),
            "intra_list_diversity": round(float(np.mean(div_list)), 4),
            "unique_items_recommended": len(seen_ids),
            "coverage_of_catalog": round(len(seen_ids) / max(engine.movies.count, 1), 4),
            "latency_ms_mean": round(float(np.mean(lat_list)), 2),
            "latency_ms_p50": round(float(np.percentile(lat_list, 50)), 2),
            "latency_ms_p95": round(float(np.percentile(lat_list, 95)), 2),
            "per_query": per_query,
        }

    # Similar-item genre coherence on 30 sampled popular movies
    sample_df = engine.movies.df.sort_values("rating_count", ascending=False).head(30)
    agreements = []
    for _, row in sample_df.iterrows():
        src_genres = {g for g in row["genres_clean"].split("|") if g}
        sim_res = engine.find_similar("movie", int(row["movieId"]), top_k=5, fetch_artwork=False)
        if not sim_res:
            continue
        jacc = []
        for it in sim_res["items"]:
            it_genres = set(it["genres"])
            union = src_genres | it_genres
            jacc.append(len(src_genres & it_genres) / len(union) if union else 0.0)
        if jacc:
            agreements.append(float(np.mean(jacc)))
    results_summary["similar_items_genre_jaccard@5"] = round(float(np.mean(agreements)), 4)

    # Music latency & diversity check if indexed
    if engine.music is not None:
        m_queries = [
            "songs for a lonely night",
            "the feeling of falling in love",
            "something peaceful but melancholic",
            "rainy evening nostalgia",
            "uplifting road trip anthem",
            "dark moody late night drive",
        ]
        m_lats, m_divs, m_seen = [], [], set()
        for q in m_queries:
            res = engine.search_music(query=q, top_k=k, mode="hybrid", fetch_artwork=False)
            ids = [int(it["id"]) for it in res["items"]]
            m_seen.update(ids)
            m_lats.append(res["latency_ms"])
            m_divs.append(max(0.0, 1.0 - engine.embedding_cosine_similarity("music", ids)))
        results_summary["music_benchmark"] = {
            "queries": len(m_queries),
            "unique_tracks_recommended": len(m_seen),
            "intra_list_diversity": round(float(np.mean(m_divs)), 4),
            "latency_ms_mean": round(float(np.mean(m_lats)), 2),
            "latency_ms_p95": round(float(np.percentile(m_lats, 95)), 2),
        }

    # Cleanup temp eval DB
    tmp_path = BASE_DIR / "data" / ".eval_temp.db"
    if tmp_path.exists():
        tmp_path.unlink()

    out_path = BASE_DIR / "docs" / "evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")

    print("\n=== MOODMUSE REAL EVALUATION RESULTS ===")
    print(f"Movies: {results_summary['movie_catalog_size']} | Music: {results_summary['music_catalog_size']} | Queries: {len(benchmarks)} | K={k}")
    for mode in ("semantic", "hybrid"):
        m = results_summary["modes"][mode]
        print(
            f"  [{mode.upper():8s}] P@{k}={m[f'precision@{k}']:.4f} | R@{k}={m[f'recall@{k}']:.4f} | "
            f"NDCG@{k}={m[f'ndcg@{k}']:.4f} | Div={m['intra_list_diversity']:.4f} | "
            f"Cov={m['unique_items_recommended']} | Latency mean={m['latency_ms_mean']}ms p95={m['latency_ms_p95']}ms"
        )
    print(f"  Similar-items Genre Jaccard@5: {results_summary['similar_items_genre_jaccard@5']:.4f}")
    if "music_benchmark" in results_summary:
        mb = results_summary["music_benchmark"]
        print(f"  Music ({mb['queries']} queries): Div={mb['intra_list_diversity']:.4f} | Unique={mb['unique_tracks_recommended']} | Latency mean={mb['latency_ms_mean']}ms")
    print(f"Saved: {out_path}")
    return results_summary


if __name__ == "__main__":
    run_evaluation(k=10)
