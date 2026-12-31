"""Zero-infrastructure Hybrid Search KB index (SQLite FTS5 BM25 + NumPy Dense + RRF)."""

from __future__ import annotations

import hashlib
import math
import os
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from backend.models import RetrievedChunk, SearchPolicyOutput
from backend.network import enable_ipv4_first

try:
    from google.genai.errors import APIError as _GenAIAPIError
except ImportError:  # pragma: no cover - optional when google-genai absent
    _GenAIAPIError = RuntimeError  # type: ignore[misc, assignment]

_GENAI_FALLBACK_ERRORS = (_GenAIAPIError, ImportError, OSError, RuntimeError, ValueError)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KB_DIR = PROJECT_ROOT / "kb"
DEFAULT_CACHE_PATH = DEFAULT_KB_DIR / "embeddings_cache.npz"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
RRF_K = 60
DEFAULT_ABSTENTION_THRESHOLD = 0.40

FTS5_RESERVED_WORDS = frozenset({"AND", "OR", "NOT", "NEAR"})
SECTION_HEADING_RE = re.compile(
    r"^##\s+(POL-\d+\s+§\d+(?:\.\d+)*)\s+(.+?)\s*$"
)
META_COMMENT_RE = re.compile(r"<!--\s*meta:\s*(.*?)\s*-->", re.DOTALL)
META_KV_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class PolicyChunk:
    """Parsed section-level policy chunk."""

    chunk_id: str
    doc_id: str
    section_id: str
    title: str
    text: str
    effective_date: str
    status: str
    superseded_by: str | None
    supersedes: str | None
    content_hash: str
    end_date: str | None = None
    effective_window: str | None = None


def _parse_frontmatter(raw_text: str) -> tuple[dict[str, str | None], str]:
    """Extract YAML-style frontmatter key/value pairs and remaining markdown body."""
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, raw_text

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, raw_text

    meta: dict[str, str | None] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        key, raw_val = stripped.split(":", 1)
        val = raw_val.strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        if val.lower() in {"null", "none", ""}:
            meta[key.strip()] = None
        else:
            meta[key.strip()] = val

    body = "\n".join(lines[end_idx + 1 :])
    return meta, body


def parse_policy_file(path: Path) -> list[PolicyChunk]:
    """Parse a single policy Markdown document into section-level PolicyChunks."""
    raw_text = path.read_text(encoding="utf-8")
    frontmatter, body = _parse_frontmatter(raw_text)

    doc_id = frontmatter.get("doc_id") or path.stem.split("_", 1)[0]
    effective_date = frontmatter.get("effective_date") or ""
    end_date = frontmatter.get("end_date")
    status = frontmatter.get("status") or "active"
    supersedes = frontmatter.get("supersedes")

    chunks: list[PolicyChunk] = []
    current_section_id: str | None = None
    current_title: str | None = None
    current_lines: list[str] = []

    def _flush_section() -> None:
        if current_section_id is None or current_title is None:
            return
        raw_body = "\n".join(current_lines).strip()
        superseded_by: str | None = None
        effective_window: str | None = None

        for comment_match in META_COMMENT_RE.finditer(raw_body):
            meta_attrs = dict(META_KV_RE.findall(comment_match.group(1)))
            if "superseded_by" in meta_attrs:
                superseded_by = meta_attrs["superseded_by"] or None
            if "effective_window" in meta_attrs:
                effective_window = meta_attrs["effective_window"] or None

        clean_body = META_COMMENT_RE.sub("", raw_body).strip()
        clean_body = re.sub(r"\n{3,}", "\n\n", clean_body)
        full_text = f"{current_section_id} {current_title}\n{clean_body}".strip()
        digest = hashlib.sha256(
            f"{doc_id}|{current_section_id}|{current_title}|{full_text}".encode()
        ).hexdigest()

        chunks.append(
            PolicyChunk(
                chunk_id=current_section_id,
                doc_id=doc_id,
                section_id=current_section_id,
                title=current_title,
                text=full_text,
                effective_date=effective_date,
                status=status,
                superseded_by=superseded_by,
                supersedes=supersedes,
                content_hash=digest,
                end_date=end_date,
                effective_window=effective_window,
            )
        )

    for line in body.splitlines():
        heading_match = SECTION_HEADING_RE.match(line.strip())
        if heading_match:
            _flush_section()
            current_section_id = heading_match.group(1).strip()
            current_title = heading_match.group(2).strip()
            current_lines = []
        elif current_section_id is not None:
            current_lines.append(line)

    _flush_section()
    return chunks


def parse_kb_directory(kb_dir: Path | str = DEFAULT_KB_DIR) -> list[PolicyChunk]:
    """Load and parse all policy Markdown documents in kb_dir."""
    directory = Path(kb_dir)
    chunks: list[PolicyChunk] = []
    for md_path in sorted(directory.glob("POL-*.md")):
        chunks.extend(parse_policy_file(md_path))
    return chunks


def sanitize_fts5_query(query: str) -> str:
    """Sanitize a raw query string into a safe FTS5 OR expression.

    Extracts alphanumeric tokens, strips FTS5 reserved keywords (AND/OR/NOT/NEAR),
    double-quotes each token, and joins with ' OR '. Returns '' if empty.
    """
    tokens = TOKEN_RE.findall(query)
    cleaned = list(
        dict.fromkeys(tok for tok in tokens if tok.upper() not in FTS5_RESERVED_WORDS)
    )
    if not cleaned:
        return ""
    return " OR ".join(f'"{tok}"' for tok in cleaned)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D float32 array."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


def _get_effective_api_key(explicit_api_key: str | None = None) -> str | None:
    """Return a usable Gemini API key or None if missing/placeholder."""
    key = (
        explicit_api_key
        if explicit_api_key is not None
        else os.getenv("GEMINI_API_KEY", "")
    ).strip()
    if not key or key == "your_key_here":
        return None
    return key


def get_abstention_threshold() -> float:
    """Read ABSTENTION_COSINE_THRESHOLD from env or return default 0.40."""
    raw = os.getenv("ABSTENTION_COSINE_THRESHOLD")
    if raw is None or not raw.strip():
        return DEFAULT_ABSTENTION_THRESHOLD
    return float(raw)


class _TfidfEmbedder:
    """Deterministic offline TF-IDF cosine embedder when GEMINI_API_KEY is absent."""

    def __init__(self, texts: list[str]) -> None:
        tokenized_docs = [self._tokenize(t) for t in texts]
        vocab_terms = sorted({tok for doc in tokenized_docs for tok in doc})
        self._vocab: dict[str, int] = {
            term: idx for idx, term in enumerate(vocab_terms)
        }
        n_docs = len(tokenized_docs)
        doc_freq: Counter[str] = Counter()
        for doc in tokenized_docs:
            doc_freq.update(set(doc))

        self._idf = np.zeros(len(self._vocab), dtype=np.float32)
        for term, idx in self._vocab.items():
            df = doc_freq[term]
            self._idf[idx] = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0

        self.matrix = self.embed_documents(texts)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [tok.lower() for tok in TOKEN_RE.findall(text)]

    def _vectorize(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self._vocab), dtype=np.float32)
        counts = Counter(self._tokenize(text))
        for term, tf in counts.items():
            idx = self._vocab.get(term)
            if idx is not None:
                vec[idx] = (1.0 + math.log(tf)) * self._idf[idx]
        return _normalize_rows(vec)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts or not self._vocab:
            return np.zeros((len(texts), max(1, len(self._vocab))), dtype=np.float32)
        rows = [self._vectorize(t) for t in texts]
        return np.vstack(rows).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._vocab:
            return np.zeros(1, dtype=np.float32)
        return self._vectorize(query)


class KBIndex:
    """In-memory SQLite FTS5 + NumPy dense vector Hybrid Search index."""

    def __init__(
        self,
        kb_dir: Path | str = DEFAULT_KB_DIR,
        cache_path: Path | str = DEFAULT_CACHE_PATH,
        embedding_model: str | None = None,
        api_key: str | None = None,
        embed_texts_fn: Callable[[list[str], str], np.ndarray] | None = None,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.cache_path = Path(cache_path)
        self.embedding_model = (
            embedding_model
            or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        )
        self._api_key = _get_effective_api_key(api_key)
        self._embed_texts_fn = embed_texts_fn

        self.chunks: list[PolicyChunk] = parse_kb_directory(self.kb_dir)
        self._chunks_by_id: dict[str, PolicyChunk] = {
            c.chunk_id: c for c in self.chunks
        }

        self._conn = self._build_fts5_index(self.chunks)
        self._fts_lock = threading.RLock()
        self.embedding_backend: str
        self._tfidf: _TfidfEmbedder | None = None
        self._embeddings: np.ndarray
        self._init_embeddings()

    @staticmethod
    def _build_fts5_index(chunks: list[PolicyChunk]) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE VIRTUAL TABLE kb_chunks_fts USING fts5(
                chunk_id UNINDEXED,
                doc_id,
                section_id,
                title,
                text,
                effective_date UNINDEXED,
                status UNINDEXED,
                superseded_by UNINDEXED,
                supersedes UNINDEXED,
                content_hash UNINDEXED,
                tokenize='porter unicode61'
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO kb_chunks_fts (
                chunk_id, doc_id, section_id, title, text,
                effective_date, status, superseded_by, supersedes, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.section_id,
                    c.title,
                    c.text,
                    c.effective_date,
                    c.status,
                    c.superseded_by or "",
                    c.supersedes or "",
                    c.content_hash,
                )
                for c in chunks
            ],
        )
        return conn

    def _init_embeddings(self) -> None:
        if not self.chunks:
            self.embedding_backend = (
                "google_genai"
                if (self._api_key or self._embed_texts_fn is not None)
                else "tfidf_fallback"
            )
            self._embeddings = np.zeros((0, 1), dtype=np.float32)
            return

        if self._api_key is None and self._embed_texts_fn is None:
            self.embedding_backend = "tfidf_fallback"
            self._tfidf = _TfidfEmbedder([c.text for c in self.chunks])
            self._embeddings = self._tfidf.matrix
            return

        self.embedding_backend = "google_genai"
        cached_map = self._load_cached_vectors(
            expected_backend="google_genai",
            expected_model=self.embedding_model,
        )

        missing_chunks = [c for c in self.chunks if c.content_hash not in cached_map]
        if missing_chunks:
            try:
                new_vecs = self._embed_with_genai(
                    [c.text for c in missing_chunks],
                    task_type="RETRIEVAL_DOCUMENT",
                )
            except _GENAI_FALLBACK_ERRORS:
                if self._embed_texts_fn is not None:
                    raise
                self.embedding_backend = "tfidf_fallback"
                self._tfidf = _TfidfEmbedder([c.text for c in self.chunks])
                self._embeddings = self._tfidf.matrix
                return
            new_vecs = _normalize_rows(new_vecs)
            for chunk, vec in zip(missing_chunks, new_vecs, strict=True):
                cached_map[chunk.content_hash] = vec

        ordered_matrix = np.vstack(
            [cached_map[c.content_hash] for c in self.chunks]
        ).astype(np.float32)
        self._embeddings = _normalize_rows(ordered_matrix)

        if missing_chunks or not self.cache_path.exists():
            self._save_cache()

    def _load_cached_vectors(
        self, expected_backend: str, expected_model: str
    ) -> dict[str, np.ndarray]:
        if not self.cache_path.exists():
            return {}
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                backend = str(data["embedding_backend"][0])
                model = str(data["model_name"][0])
                if backend != expected_backend or model != expected_model:
                    return {}
                hashes = data["hashes"]
                embeddings = data["embeddings"].astype(np.float32)
                return {
                    str(h): embeddings[idx] for idx, h in enumerate(hashes)
                }
        except (OSError, KeyError, ValueError, IndexError):
            return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        hashes_arr = np.asarray([c.content_hash for c in self.chunks], dtype=str)
        np.savez(
            self.cache_path,
            hashes=hashes_arr,
            embeddings=self._embeddings.astype(np.float32),
            embedding_backend=np.asarray([self.embedding_backend], dtype=str),
            model_name=np.asarray([self.embedding_model], dtype=str),
        )

    def _embed_with_genai(self, texts: list[str], task_type: str) -> np.ndarray:
        if self._embed_texts_fn is not None:
            return np.asarray(
                self._embed_texts_fn(texts, task_type), dtype=np.float32
            )

        from google import genai
        from google.genai import types

        enable_ipv4_first()
        client = genai.Client(api_key=self._api_key)
        config = types.EmbedContentConfig(task_type=task_type)
        # gemini-embedding-2 collapses bare list[str] into 1 multimodal content item;
        # wrap each text explicitly as its own Content object.
        content_batch = [
            types.Content(parts=[types.Part(text=text)]) for text in texts
        ]
        response = client.models.embed_content(
            model=self.embedding_model,
            contents=content_batch,
            config=config,
        )
        embeddings = list(response.embeddings or [])
        if len(embeddings) != len(texts):
            # Defensive fallback if a provider collapses a multi-item batch request.
            per_item_vectors: list[list[float]] = []
            for content in content_batch:
                single_resp = client.models.embed_content(
                    model=self.embedding_model,
                    contents=[content],
                    config=config,
                )
                single_embs = list(single_resp.embeddings or [])
                if len(single_embs) != 1:
                    raise RuntimeError(
                        f"Expected 1 embedding per text from {self.embedding_model}, "
                        f"got {len(single_embs)}"
                    )
                per_item_vectors.append(single_embs[0].values)
            return np.asarray(per_item_vectors, dtype=np.float32)

        return np.asarray(
            [item.values for item in embeddings], dtype=np.float32
        )

    def _embed_query(self, query: str) -> np.ndarray:
        if self.embedding_backend == "tfidf_fallback":
            assert self._tfidf is not None
            return self._tfidf.embed_query(query)
        try:
            vec = self._embed_with_genai([query], task_type="RETRIEVAL_QUERY")[0]
            return _normalize_rows(vec)
        except _GENAI_FALLBACK_ERRORS:
            if self._embed_texts_fn is not None:
                raise
            self.embedding_backend = "tfidf_fallback"
            self._tfidf = _TfidfEmbedder([c.text for c in self.chunks])
            self._embeddings = self._tfidf.matrix
            return self._tfidf.embed_query(query)

    def _search_bm25(self, query: str) -> list[tuple[str, float]]:
        sanitized = sanitize_fts5_query(query)
        if not sanitized:
            return []
        with self._fts_lock:
            rows = self._conn.execute(
                """
                SELECT chunk_id,
                       bm25(kb_chunks_fts, 0.0, 4.0, 8.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0) AS bm25_score
                FROM kb_chunks_fts
                WHERE kb_chunks_fts MATCH ?
                ORDER BY bm25(kb_chunks_fts, 0.0, 4.0, 8.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0) ASC
                """,
                (sanitized,),
            ).fetchall()
        return [(str(row["chunk_id"]), float(row["bm25_score"])) for row in rows]

    def _build_retrieved_chunk(
        self,
        chunk: PolicyChunk,
        *,
        score: float,
        bm25_rank: int | None,
        vector_rank: int | None,
        vector_score: float | None,
        rrf_score: float | None,
        auto_expanded_supersession: bool = False,
        supersedes_chunk_id: str | None = None,
    ) -> RetrievedChunk:
        metadata: dict[str, Any] = {
            "doc_id": chunk.doc_id,
            "section_id": chunk.section_id,
            "effective_date": chunk.effective_date,
            "status": chunk.status,
            "superseded_by": chunk.superseded_by,
            "supersedes": chunk.supersedes,
            "end_date": chunk.end_date,
            "effective_window": chunk.effective_window,
            "content_hash": chunk.content_hash,
            "embedding_backend": self.embedding_backend,
            "bm25_rank": bm25_rank,
            "vector_rank": vector_rank,
            "vector_score": vector_score,
            "rrf_score": rrf_score,
            "auto_expanded_supersession": auto_expanded_supersession,
        }
        if supersedes_chunk_id is not None:
            metadata["supersedes_chunk_id"] = supersedes_chunk_id

        return RetrievedChunk(
            chunk_id=chunk.chunk_id,
            policy_id=chunk.doc_id,
            section=chunk.section_id,
            title=chunk.title,
            text=chunk.text,
            score=max(0.0, float(score)),
            bm25_rank=bm25_rank,
            vector_rank=vector_rank,
            vector_score=vector_score,
            rrf_score=rrf_score,
            auto_expanded_supersession=auto_expanded_supersession,
            metadata=metadata,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "keyword_only"] = "hybrid",
        abstention_threshold: float | None = None,
    ) -> SearchPolicyOutput:
        """Search KB chunks using keyword_only BM25 or hybrid BM25 + dense RRF."""
        if mode not in ("hybrid", "keyword_only"):
            raise ValueError(f"Unsupported search mode: {mode!r}")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        bm25_hits = self._search_bm25(query)
        bm25_ranks: dict[str, int] = {
            cid: rank for rank, (cid, _) in enumerate(bm25_hits, start=1)
        }
        bm25_raw_scores: dict[str, float] = dict(bm25_hits)

        if mode == "keyword_only":
            selected = [
                self._build_retrieved_chunk(
                    self._chunks_by_id[cid],
                    score=max(0.0, -bm25_raw_scores[cid]),
                    bm25_rank=bm25_ranks[cid],
                    vector_rank=None,
                    vector_score=None,
                    rrf_score=None,
                )
                for cid, _ in bm25_hits[:top_k]
            ]
            return SearchPolicyOutput(
                chunks=selected,
                should_abstain=(len(bm25_hits) == 0),
                mode=mode,
                embedding_backend=self.embedding_backend,
            )

        threshold = (
            abstention_threshold
            if abstention_threshold is not None
            else get_abstention_threshold()
        )

        if self.chunks:
            query_vec = self._embed_query(query)
            cos_scores = (self._embeddings @ query_vec).tolist()
            vector_score_by_id = {
                c.chunk_id: float(cos_scores[idx])
                for idx, c in enumerate(self.chunks)
            }
            max_vector_score = max(vector_score_by_id.values())
        else:
            vector_score_by_id = {}
            max_vector_score = 0.0

        positive_vector_ids = sorted(
            (cid for cid, sc in vector_score_by_id.items() if sc > 0.0),
            key=lambda cid: (-vector_score_by_id[cid], cid),
        )
        vector_ranks: dict[str, int] = {
            cid: rank for rank, cid in enumerate(positive_vector_ids, start=1)
        }

        candidate_ids = set(bm25_ranks) | set(vector_ranks)
        rrf_scores: dict[str, float] = {}
        for cid in candidate_ids:
            b_rank = bm25_ranks.get(cid)
            v_rank = vector_ranks.get(cid)
            rrf_scores[cid] = (
                (1.0 / (RRF_K + b_rank) if b_rank is not None else 0.0)
                + (1.0 / (RRF_K + v_rank) if v_rank is not None else 0.0)
            )

        ranked_ids = sorted(
            candidate_ids,
            key=lambda cid: (
                -rrf_scores[cid],
                -vector_score_by_id.get(cid, 0.0),
                bm25_ranks.get(cid, 10**9),
                cid,
            ),
        )

        top_ids = ranked_ids[:top_k]
        expanded_by_target: dict[str, str] = {}
        ordered_ids = list(top_ids)

        for cid in top_ids:
            target_id = self._chunks_by_id[cid].superseded_by
            if target_id and target_id in self._chunks_by_id:
                expanded_by_target.setdefault(target_id, cid)
                if target_id not in ordered_ids:
                    ordered_ids.append(target_id)

        result_chunks = [
            self._build_retrieved_chunk(
                self._chunks_by_id[cid],
                score=rrf_scores.get(cid, 0.0),
                bm25_rank=bm25_ranks.get(cid),
                vector_rank=vector_ranks.get(cid),
                vector_score=vector_score_by_id.get(cid),
                rrf_score=rrf_scores.get(cid, 0.0),
                auto_expanded_supersession=(cid in expanded_by_target),
                supersedes_chunk_id=expanded_by_target.get(cid),
            )
            for cid in ordered_ids
        ]

        should_abstain = (len(bm25_hits) == 0) and (max_vector_score < threshold)
        return SearchPolicyOutput(
            chunks=result_chunks,
            should_abstain=should_abstain,
            mode=mode,
            embedding_backend=self.embedding_backend,
        )

    def close(self) -> None:
        """Close the in-memory SQLite connection."""
        self._conn.close()


_INDEX_CACHE: dict[tuple[str, str, str, bool], KBIndex] = {}


def reset_kb_index_cache() -> None:
    """Close and clear cached KBIndex instances (useful in tests)."""
    for idx in _INDEX_CACHE.values():
        idx.close()
    _INDEX_CACHE.clear()


def get_kb_index(
    kb_dir: Path | str = DEFAULT_KB_DIR,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    embedding_model: str | None = None,
    api_key: str | None = None,
) -> KBIndex:
    """Return a cached KBIndex keyed by paths, model, and API key availability."""
    resolved_kb = str(Path(kb_dir).resolve())
    resolved_cache = str(Path(cache_path).resolve())
    model = embedding_model or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    has_key = _get_effective_api_key(api_key) is not None
    key = (resolved_kb, resolved_cache, model, has_key)
    if key not in _INDEX_CACHE:
        _INDEX_CACHE[key] = KBIndex(
            kb_dir=kb_dir,
            cache_path=cache_path,
            embedding_model=model,
            api_key=api_key,
        )
    return _INDEX_CACHE[key]


def search_kb(
    query: str,
    top_k: int = 5,
    mode: Literal["hybrid", "keyword_only"] = "hybrid",
    *,
    kb_dir: Path | str = DEFAULT_KB_DIR,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    abstention_threshold: float | None = None,
) -> SearchPolicyOutput:
    """Search OpsLedger policies via hybrid RRF or keyword-only BM25."""
    index = get_kb_index(kb_dir=kb_dir, cache_path=cache_path)
    return index.search(
        query=query,
        top_k=top_k,
        mode=mode,
        abstention_threshold=abstention_threshold,
    )
