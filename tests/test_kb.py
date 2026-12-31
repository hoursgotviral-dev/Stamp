"""Tests for OpsLedger 10-document policy KB and Hybrid Search (FTS5 BM25 + Dense + RRF)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.kb_index import (
    DEFAULT_KB_DIR,
    KBIndex,
    parse_kb_directory,
    reset_kb_index_cache,
    sanitize_fts5_query,
    search_kb,
)


@pytest.fixture(autouse=True)
def _clean_kb_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure deterministic offline test execution and clean singleton cache."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ABSTENTION_COSINE_THRESHOLD", raising=False)
    reset_kb_index_cache()
    yield
    reset_kb_index_cache()


def test_all_ten_policy_docs_parse_cleanly() -> None:
    """All 10 policy files parse into canonical section chunks with expected metadata."""
    chunks = parse_kb_directory(DEFAULT_KB_DIR)
    doc_ids = {c.doc_id for c in chunks}
    assert doc_ids == {f"POL-{i:02d}" for i in range(1, 11)}

    by_section = {c.section_id: c for c in chunks}
    assert "POL-01 §1.1" in by_section
    assert "POL-01 §2.1" in by_section
    assert "POL-01 §2.2" in by_section
    assert "POL-01 §3.2" in by_section
    assert "POL-02 §3.1" in by_section
    assert "POL-03 §1.1" in by_section
    assert "POL-03 §1.2" in by_section
    assert "POL-04 §1.3" in by_section
    assert "POL-05 §2.1" in by_section
    assert "POL-06 §3.1" in by_section
    assert "POL-07 §1.2" in by_section
    assert "POL-08 §1.1" in by_section
    assert "POL-09 §1.1" in by_section
    assert "POL-09 §2.3" in by_section
    assert "POL-10 §1.1" in by_section
    assert "POL-10 §1.2" in by_section

    pol_01_32 = by_section["POL-01 §3.2"]
    assert pol_01_32.superseded_by == "POL-10 §1.2"
    assert pol_01_32.effective_date == "2026-01-01"
    assert pol_01_32.status == "active"

    pol_10_12 = by_section["POL-10 §1.2"]
    assert pol_10_12.supersedes == "POL-01 §3.2"
    assert pol_10_12.effective_date == "2026-11-15"


def test_fts5_sanitizer_handles_hostile_punctuation_and_operators() -> None:
    """Hostile FTS5 punctuation and reserved operators never raise OperationalError."""
    sanitized = sanitize_fts5_query("ORD-1012 / 15% (NOT) --")
    assert sanitized == '"ORD" OR "1012" OR "15"'

    assert sanitize_fts5_query("AND OR NOT NEAR") == ""
    assert sanitize_fts5_query("--- /// *** ()") == ""
    assert sanitize_fts5_query("") == ""

    res_hostile = search_kb("ORD-1012 / 15% (NOT) --", mode="keyword_only")
    assert len(res_hostile.chunks) > 0

    res_empty = search_kb("AND OR NOT NEAR ---", mode="keyword_only")
    assert res_empty.chunks == []
    assert res_empty.should_abstain is True


def test_bm25_ascending_puts_exact_policy_code_at_rank_one() -> None:
    """ORDER BY bm25(...) ASC ranks exact policy code matches at rank 1."""
    for i in range(1, 11):
        code = f"POL-{i:02d}"
        res = search_kb(code, top_k=5, mode="keyword_only")
        assert len(res.chunks) > 0
        assert res.chunks[0].policy_id == code
        assert res.chunks[0].bm25_rank == 1
        assert res.chunks[0].vector_rank is None
        assert res.chunks[0].rrf_score is None
        # Descending relevance score confirms ascending raw negative bm25() order
        scores = [c.score for c in res.chunks]
        assert scores == sorted(scores, reverse=True)

    for query, expected_section in (
        ("POL-04 §1.3", "POL-04 §1.3"),
        ("POL-06 §3.1", "POL-06 §3.1"),
        ("POL-08 §1.1", "POL-08 §1.1"),
        ("POL-09 §2.3", "POL-09 §2.3"),
        ("POL-01 §2.1 Restocking Fees", "POL-01 §2.1"),
        ("POL-10 §1.2 Electronics", "POL-10 §1.2"),
    ):
        res = search_kb(query, top_k=5, mode="keyword_only")
        assert len(res.chunks) > 0
        assert res.chunks[0].section_id == expected_section


def test_hybrid_holiday_electronics_returns_both_and_auto_expands() -> None:
    """Hybrid search on holiday electronics returns POL-01 §3.2 and auto-expanded POL-10 §1.2."""
    res = search_kb("holiday electronics", top_k=5, mode="hybrid")
    assert res.should_abstain is False
    assert res.embedding_backend == "tfidf_fallback"

    sections = {c.section_id: c for c in res.chunks}
    assert "POL-01 §3.2" in sections
    assert "POL-10 §1.2" in sections

    pol_10 = sections["POL-10 §1.2"]
    assert pol_10.auto_expanded_supersession is True
    assert pol_10.metadata["auto_expanded_supersession"] is True
    assert pol_10.metadata["embedding_backend"] == "tfidf_fallback"
    assert pol_10.rrf_score is not None and pol_10.rrf_score > 0.0
    assert pol_10.vector_score is not None

    # Even with top_k=1 on baseline electronics cutoff, hybrid auto-expands POL-10 §1.2
    # while keyword_only mode does NOT auto-expand.
    hybrid_top1 = search_kb("electronics 14 day return cutoff", top_k=1, mode="hybrid")
    assert hybrid_top1.chunks[0].section_id == "POL-01 §3.2"
    assert any(
        c.section_id == "POL-10 §1.2" and c.auto_expanded_supersession
        for c in hybrid_top1.chunks
    )

    kw_top1 = search_kb("electronics 14 day return cutoff", top_k=1, mode="keyword_only")
    assert len(kw_top1.chunks) == 1
    assert kw_top1.chunks[0].section_id == "POL-01 §3.2"


def test_abstention_on_out_of_domain_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out-of-domain query with 0 BM25 hits and cosine < 0.40 triggers should_abstain=True."""
    res = search_kb("quantum chromodynamics quark confinement", top_k=5, mode="hybrid")
    assert res.should_abstain is True
    assert all(c.bm25_rank is None for c in res.chunks)

    # Confirm ABSTENTION_COSINE_THRESHOLD env var is respected
    monkeypatch.setenv("ABSTENTION_COSINE_THRESHOLD", "0.0")
    res_zero_thresh = search_kb("quantum chromodynamics quark confinement", top_k=5, mode="hybrid")
    assert res_zero_thresh.should_abstain is False


def test_embeddings_cache_sha256_zero_api_calls_on_reload(tmp_path: Path) -> None:
    """Cached embeddings in embeddings_cache.npz avoid re-embedding calls on reload."""
    cache_file = tmp_path / "embeddings_cache.npz"
    calls: list[tuple[int, str]] = []

    def fake_embed(texts: list[str], task_type: str) -> np.ndarray:
        calls.append((len(texts), task_type))
        rng = np.random.default_rng(42)
        # Deterministic per-text embedding
        vecs = []
        for txt in texts:
            seed = int.from_bytes(txt.encode("utf-8")[:4].ljust(4, b"\0"), "little")
            local_rng = np.random.default_rng(seed)
            vecs.append(local_rng.normal(size=16).astype(np.float32))
        del rng
        return np.vstack(vecs)

    idx1 = KBIndex(
        kb_dir=DEFAULT_KB_DIR,
        cache_path=cache_file,
        embedding_model="gemini-embedding-2",
        api_key="fake-test-key",
        embed_texts_fn=fake_embed,
    )
    assert idx1.embedding_backend == "google_genai"
    assert cache_file.exists()
    assert len(calls) == 1
    assert calls[0][1] == "RETRIEVAL_DOCUMENT"
    assert calls[0][0] == len(idx1.chunks)
    norms = np.linalg.norm(idx1._embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    idx1.close()

    # Second load from same cache_file should make 0 RETRIEVAL_DOCUMENT calls
    calls.clear()
    idx2 = KBIndex(
        kb_dir=DEFAULT_KB_DIR,
        cache_path=cache_file,
        embedding_model="gemini-embedding-2",
        api_key="fake-test-key",
        embed_texts_fn=fake_embed,
    )
    assert idx2.embedding_backend == "google_genai"
    assert calls == []
    res = idx2.search("holiday electronics", top_k=3, mode="hybrid")
    assert res.embedding_backend == "google_genai"
    assert len(calls) == 1
    assert calls[0] == (1, "RETRIEVAL_QUERY")
    idx2.close()


def test_genai_embed_wraps_contents_and_recovers_from_collapsed_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gemini-embedding-2 wraps list[str] as Content objects and recovers if a batch collapses."""
    import types as py_types

    from google import genai

    seen_calls: list[list[Any]] = []

    class FakeModels:
        def embed_content(self, model: str, contents: list[Any], config: Any) -> Any:
            del model, config
            seen_calls.append(contents)
            # Simulate a backend that collapses multi-item batch calls into 1 embedding
            if len(contents) > 1:
                fake_emb = py_types.SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])
                return py_types.SimpleNamespace(embeddings=[fake_emb])
            fake_emb = py_types.SimpleNamespace(values=[0.5, 0.5, 0.5, 0.5])
            return py_types.SimpleNamespace(embeddings=[fake_emb])

    class FakeClient:
        def __init__(self, api_key: str) -> None:
            del api_key
            self.models = FakeModels()

    monkeypatch.setattr(genai, "Client", FakeClient)

    cache_file = tmp_path / "genai_fix_cache.npz"
    idx = KBIndex(
        kb_dir=DEFAULT_KB_DIR,
        cache_path=cache_file,
        embedding_model="gemini-embedding-2",
        api_key="fake-test-key",
    )
    try:
        assert idx.embedding_backend == "google_genai"
        assert idx._embeddings.shape[0] == len(idx.chunks)
        # First call was a multi-item batch of Content objects (not bare str)
        assert len(seen_calls[0]) == len(idx.chunks)
        assert not isinstance(seen_calls[0][0], str)
        # Subsequent fallback calls fetched 1 embedding per chunk cleanly
        assert len(seen_calls) == 1 + len(idx.chunks)
    finally:
        idx.close()
