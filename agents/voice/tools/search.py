"""
Marqo client implementation for vector search.
The Marqo Python client is synchronous; we run it in asyncio.to_thread() to avoid
blocking the event loop when serving many concurrent requests.
"""
import asyncio
import os
import re
from typing import Any, Dict, List, Literal, Optional

import marqo
from pydantic import BaseModel, Field
from pydantic_ai import ModelRetry, RunContext

from agents.crop_protection import mentions_banned_pesticide
from agents.deps import FarmerContext
from agents.tools.telemetry import reason, report_tool
from agents.voice.tools.terms import normalize_text_with_glossary
from app.observability import start_observation
from helpers.utils import get_logger

logger = get_logger(__name__)
_index_capabilities_cache: Dict[str, Dict[str, Any]] = {}
_TOKEN_RE = re.compile(r"[\w\-]+", re.UNICODE)
_GUJARATI_CHAR_RE = re.compile(r"[\u0A80-\u0AFF]")
_REFUSAL_OR_META_PATTERNS = [
    "i can only answer",
    "your query appears to be",
    "would you like to ask about",
    "not within the agricultural scope",
    "out of scope",
    "not related to",
    "i cannot help",
    "i'm unable to",
    "as an ai",
    "search results for",
    "based on the provided documents",
]
_WRONG_INTENT_HINTS = [
    "hf receipts",
    "tracking numbers",
    "track number",
]
# "desi cow" is a breed, so "desi" only counts next to a remedy word.
_HOME_REMEDY_RE = re.compile(
    r"\b(?:home|homemade|household|traditional|herbal|desi|gharelu)\s+(?:remed|treatment|medicine|cure)",
    re.IGNORECASE,
)


def _expand_home_remedy_query(query: str) -> str:
    """Home-remedy wording also searches "ethnoveterinary", the term the glossary pins ઘરેલુ ઉપચાર to."""
    if "ethnoveterinary" in query.lower() or not _HOME_REMEDY_RE.search(query):
        return query
    return f"{query} ethnoveterinary"


def _validate_search_query(query: str) -> str:
    normalized = re.sub(r"\s+", " ", (query or "").strip())

    if not normalized:
        logger.warning("Search query validation failed: empty query")
        raise ModelRetry("INVALID_QUERY: EMPTY_QUERY. Provide a focused agricultural search query.")

    lowered = normalized.lower()
    if any(p in lowered for p in _REFUSAL_OR_META_PATTERNS):
        logger.warning("Search query validation failed: refusal/meta leakage query_chars=%s", len(normalized or ""))
        raise ModelRetry(
            "INVALID_QUERY: REFUSAL_TEXT_LEAK. "
            "Provide only concise domain keywords, never policy/refusal/meta text."
        )

    if any(p in lowered for p in _WRONG_INTENT_HINTS):
        logger.warning("Search query validation failed: known wrong-intent leakage query_chars=%s", len(normalized or ""))
        raise ModelRetry(
            "INVALID_QUERY: OFF_TOPIC_QUERY. "
            "Regenerate query aligned to user intent and agricultural topic."
        )

    token_count = len(_TOKEN_RE.findall(lowered))
    if token_count > 20:
        logger.warning("Search query validation failed: too long token_count=%s", token_count)
        raise ModelRetry(
            "INVALID_QUERY: QUERY_TOO_LONG. "
            "Use 2-12 concise keywords capturing entity/problem/task."
        )

    sentence_markers = ("?", ".", "!", " because ", " please ", " should ", " would ")
    if token_count >= 12 and any(marker in lowered for marker in sentence_markers):
        logger.warning("Search query validation failed: narrative query_chars=%s", len(normalized or ""))
        raise ModelRetry(
            "INVALID_QUERY: NARRATIVE_QUERY. "
            "Use compact keyword query, not a sentence or explanation."
        )

    logger.info("Search query validation passed: query_chars=%s", len(normalized or ""))
    return normalized


def _marqo_search_sync(endpoint_url: str, index_name: str, search_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    client = marqo.Client(url=endpoint_url)
    result = client.index(index_name).search(**search_params)
    return result.get("hits", [])


def _get_index_capabilities_sync(endpoint_url: str, index_name: str) -> Dict[str, Any]:
    cache_key = f"{endpoint_url}::{index_name}"
    cached = _index_capabilities_cache.get(cache_key)
    if cached is not None:
        return cached

    client = marqo.Client(url=endpoint_url)
    try:
        index_info = client.get_index(index_name)
        tensor_fields = set(index_info.get("tensorFields", []) if isinstance(index_info, dict) else [])
        all_fields = index_info.get("allFields", []) if isinstance(index_info, dict) else []
        field_names = {f.get("name") for f in all_fields if isinstance(f, dict) and f.get("name")}
        capabilities = {
            "exists": True,
            "tensor_fields": sorted(tensor_fields),
            "has_text_tensor": "text" in tensor_fields,
            "has_text_for_embedding_tensor": "text_for_embedding" in tensor_fields,
            "has_is_reference_filter": "is_reference" in field_names,
            "field_names": sorted(field_names),
        }
    except Exception as e:
        capabilities = {
            "exists": False,
            "error": str(e),
            "tensor_fields": [],
            "has_text_tensor": False,
            "has_text_for_embedding_tensor": False,
            "has_is_reference_filter": False,
            "field_names": [],
        }

    _index_capabilities_cache[cache_key] = capabilities
    return capabilities


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def _prepare_query_for_e5(query: str) -> str:
    cleaned = query.strip()
    if cleaned.lower().startswith("query:"):
        return cleaned
    return f"query: {cleaned}"


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid int for %s=%r; using default=%s", name, raw, default)
        return default


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid float for %s=%r; using default=%s", name, raw, default)
        return default


def _resolve_final_top_k(requested_top_k: int) -> int:
    default_final = max(1, _parse_int_env("MARQO_DEFAULT_FINAL_CHUNKS", 12))
    env_cap = max(1, _parse_int_env("MARQO_MAX_FINAL_CHUNKS", 20))
    hard_cap = min(env_cap, 20)

    try:
        requested = int(requested_top_k)
    except (TypeError, ValueError):
        requested = default_final

    if requested <= 0:
        requested = default_final

    return max(1, min(requested, hard_cap))


def _expand_query_by_profile(query: str, profile: str) -> str:
    profile_norm = (profile or "gu-v1").strip().lower()
    cleaned = re.sub(r"\s+", " ", query.strip())
    if profile_norm in {"off", "none", "disabled"}:
        return cleaned

    if profile_norm == "gu-v1":
        if _GUJARATI_CHAR_RE.search(cleaned):
            return cleaned
        return cleaned

    logger.warning("Unknown MARQO_QUERY_EXPANSION_PROFILE=%s; using raw normalized query", profile)
    return cleaned


def _doc_key(hit: Dict[str, Any]) -> str:
    return (
        str(hit.get("doc_id") or "").strip()
        or str(hit.get("filename") or "").strip()
        or str(hit.get("name_en") or "").strip()
        or str(hit.get("name") or "").strip()
        or str(hit.get("_id") or "").strip()
    )


def _apply_doc_diversity(hits: List[Dict[str, Any]], top_k: int, max_per_doc: int) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []
    per_doc_counts: Dict[str, int] = {}

    for hit in hits:
        key = _doc_key(hit)
        count = per_doc_counts.get(key, 0)
        if count >= max_per_doc:
            continue
        per_doc_counts[key] = count + 1
        selected.append(hit)
        if len(selected) >= top_k:
            break

    if len(selected) < top_k:
        for hit in hits:
            if hit in selected:
                continue
            selected.append(hit)
            if len(selected) >= top_k:
                break
    return selected


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _tokenize(value: str) -> List[str]:
    return _TOKEN_RE.findall(_normalize_text(value))


def _token_overlap_score(query: str, text: str) -> float:
    q_tokens = set(_tokenize(query))
    t_tokens = set(_tokenize(text))
    if not q_tokens or not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def _metadata_blob(hit: Dict[str, Any]) -> str:
    return " ".join(
        str(hit.get(k) or "")
        for k in (
            "name",
            "name_en",
            "name_gu",
            "filename",
            "title_en",
            "title_gu",
            "category_tags",
            "description",
            "doc_short_description",
            "doc_llm_description",
        )
    )


def _rerank_hits(query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not hits:
        return hits

    raw_scores = [float(h.get("_score", h.get("score", 0.0)) or 0.0) for h in hits]
    min_score = min(raw_scores)
    max_score = max(raw_scores)
    denom = (max_score - min_score) if max_score > min_score else 1.0

    rescored: List[Dict[str, Any]] = []
    for hit, raw in zip(hits, raw_scores):
        semantic = (raw - min_score) / denom
        text = str(hit.get("text") or "")
        metadata_text = _metadata_blob(hit)
        lexical_text = _token_overlap_score(query, text)
        lexical_meta = _token_overlap_score(query, metadata_text)
        lexical = max(lexical_text, lexical_meta)

        metadata_boost = 0.08 * lexical_meta
        reference_penalty = -0.12 if bool(hit.get("is_reference", False)) else 0.0
        rerank_score = (0.62 * semantic) + (0.30 * lexical) + metadata_boost + reference_penalty

        enriched = dict(hit)
        enriched["_rerank_score"] = rerank_score
        rescored.append(enriched)

    rescored.sort(key=lambda x: float(x.get("_rerank_score", 0.0)), reverse=True)
    return rescored


DocumentType = Literal['video', 'document']


class SearchHit(BaseModel):
    name: str = ""
    text: str = ""
    doc_id: str = ""
    type: str = "document"
    source: str = ""
    score: float = Field(default=0.0)
    id: str = Field(default="")

    class Config:
        extra = "ignore"
        populate_by_name = True

    @property
    def processed_text(self) -> str:
        cleaned = re.sub(r'\n{2,}', '\n\n', self.text)
        cleaned = re.sub(r'\t+', '\t', cleaned)
        cleaned = normalize_text_with_glossary(cleaned)
        return cleaned

    def __str__(self) -> str:
        return f"**{self.name}**\n```\n{self.processed_text}\n```\n"


async def search_documents(
    ctx: RunContext[FarmerContext],
    query: str,
    top_k: int = 12,
) -> str:
    """
    Semantic retrieval over veterinary/agri documents.

    Args:
        ctx: Tool context
        query: English keyword query for retrieval (required). Keep compact and intent-aligned.
        top_k: Requested number of final results (contract-clamped, default: 12)
    """
    try:
        del ctx
        query = _expand_home_remedy_query(_validate_search_query(query))
        backend = os.getenv("VET_SEARCH_BACKEND", "marqo").strip().lower()
        if backend == "beckn":
            # The provider owns backend selection, ranking and chunk diversity.
            # Opt in per deployment so existing Marqo deployments retain their route.
            from agents.tools.beckn.network import network_search_documents

            return await network_search_documents(query, _resolve_final_top_k(top_k))
        if backend != "marqo":
            raise ValueError(f"Unsupported VET_SEARCH_BACKEND: {backend}")
        endpoint_url = os.getenv('MARQO_ENDPOINT_URL')
        if not endpoint_url:
            raise ValueError("Marqo endpoint URL is required")
        index_name = os.getenv('MARQO_INDEX_NAME', 'amul-veterinary-index')
        if not index_name:
            raise ValueError("Marqo index name is required")

        capabilities = await asyncio.to_thread(_get_index_capabilities_sync, endpoint_url, index_name)
        if capabilities.get("exists"):
            logger.info(
                "Index capabilities: tensor_fields=%s, text_tensor=%s, text_for_embedding_tensor=%s, has_is_reference=%s",
                capabilities.get("tensor_fields", []),
                capabilities.get("has_text_tensor"),
                capabilities.get("has_text_for_embedding_tensor"),
                capabilities.get("has_is_reference_filter"),
            )
        else:
            logger.warning("Could not inspect index '%s': %s", index_name, capabilities.get("error"))

        logger.info("Searching index '%s'; query_chars=%s", index_name, len(query or ""))

        use_e5_query_prefix = _env_bool("MARQO_USE_E5_QUERY_PREFIX", True)
        exclude_reference_chunks = _env_bool("MARQO_EXCLUDE_REFERENCE", True)
        query_expansion_profile = os.getenv("MARQO_QUERY_EXPANSION_PROFILE", "gu-v1")
        final_top_k = _resolve_final_top_k(top_k)
        max_per_doc = int(os.getenv("MARQO_MAX_CHUNKS_PER_DOC", "2"))
        candidate_multiplier = int(os.getenv("MARQO_CANDIDATE_MULTIPLIER", "10"))
        candidate_cap = int(os.getenv("MARQO_CANDIDATE_CAP", "120"))
        hybrid_alpha = _parse_float_env("MARQO_HYBRID_ALPHA", 0.6)
        hybrid_rrfk = _parse_int_env("MARQO_HYBRID_RRFK", 60)
        search_limit = min(
            max(final_top_k * max(candidate_multiplier, 1), final_top_k),
            max(candidate_cap, final_top_k),
        )
        expanded_query = _expand_query_by_profile(query, query_expansion_profile)
        effective_query = _prepare_query_for_e5(expanded_query) if use_e5_query_prefix else expanded_query

        search_mode = (os.getenv("MARQO_SEARCH_MODE", "hybrid") or "hybrid").strip().lower()
        search_params: Dict[str, Any] = {
            "q": effective_query,
            "limit": search_limit,
        }
        if search_mode == "hybrid":
            search_params["search_method"] = "hybrid"
            search_params["hybrid_parameters"] = {
                "retrievalMethod": "disjunction",
                "rankingMethod": "rrf",
                "alpha": hybrid_alpha,
                "rrfK": hybrid_rrfk,
            }
        elif search_mode == "tensor":
            search_params["search_method"] = "tensor"
        elif search_mode == "lexical":
            search_params["search_method"] = "lexical"
        else:
            raise ValueError(f"Unsupported MARQO_SEARCH_MODE={search_mode}")

        if exclude_reference_chunks and capabilities.get("has_is_reference_filter", False):
            search_params["filter_string"] = "is_reference:false"

        with start_observation(
            "marqo_search",
            input={"query": query, "search_params": search_params},
            metadata={
                "endpoint_url": endpoint_url,
                "index_name": index_name,
                "search_mode": search_mode,
                "query_expansion_profile": query_expansion_profile,
                "tool": "search_documents",
            },
        ) as observation:
            try:
                results = await asyncio.to_thread(_marqo_search_sync, endpoint_url, index_name, search_params)
            except Exception as e:
                if search_mode == "hybrid":
                    logger.warning("Hybrid search failed, retrying with tensor search; query_chars=%s", len(query or ""))
                    fallback_params = {
                        "q": effective_query,
                        "limit": search_limit,
                        "search_method": "tensor",
                    }
                    if exclude_reference_chunks and capabilities.get("has_is_reference_filter", False):
                        fallback_params["filter_string"] = "is_reference:false"
                    if observation is not None:
                        observation.update(
                            metadata={
                                "endpoint_url": endpoint_url,
                                "index_name": index_name,
                                "search_mode": search_mode,
                                "fallback_mode": "tensor",
                                "initial_error": str(e),
                                "tool": "search_documents",
                            }
                        )
                    results = await asyncio.to_thread(_marqo_search_sync, endpoint_url, index_name, fallback_params)
                else:
                    if observation is not None:
                        observation.update(
                            output={"error": str(e)},
                            metadata={
                                "endpoint_url": endpoint_url,
                                "index_name": index_name,
                                "search_mode": search_mode,
                                "tool": "search_documents",
                            },
                        )
                    raise

            if observation is not None:
                observation.update(
                    output={"hit_count": len(results)},
                    metadata={
                        "endpoint_url": endpoint_url,
                        "index_name": index_name,
                        "search_mode": search_mode,
                        "query_expansion_profile": query_expansion_profile,
                        "tool": "search_documents",
                    },
                )

        # Drop the whole passage, including any accompanying dose, before
        # selecting the final hits so safe lower-ranked results can fill the slot.
        results = [
            hit
            for hit in results
            if not any(
                mentions_banned_pesticide(str(hit.get(key) or ""))
                for key in ("text", "name", "name_en", "name_gu", "filename")
            )
        ]
        rerank_mode = (os.getenv("MARQO_RERANK_MODE", "bm25lite") or "bm25lite").strip().lower()
        if rerank_mode not in {"off", "none", "disabled"}:
            results = _rerank_hits(query, results)
        results = _apply_doc_diversity(results, top_k=final_top_k, max_per_doc=max_per_doc)

        logger.info(
            "Search completed: query_chars=%s expanded_query_chars=%s mode=%s top_k=%s hits=%s profile=%s",
            len(query or ""),
            len(expanded_query or ""),
            search_mode,
            final_top_k,
            len(results),
            query_expansion_profile,
        )

        if len(results) == 0:
            report_tool("no_result", "no documents returned")
            return f"No results found for `{query}`"

        search_hits = []
        for hit in results:
            processed_hit = {
                "name": hit.get("name") or hit.get("name_en") or hit.get("name_gu") or hit.get("filename", ""),
                "text": hit.get("text", ""),
                "doc_id": hit.get("doc_id", hit.get("_id", "")),
                "type": hit.get("type", "document"),
                "source": hit.get("source", ""),
                "score": hit.get("_rerank_score", hit.get("_score", hit.get("score", 0.0))),
                "id": hit.get("_id", hit.get("id", "")),
            }
            search_hits.append(SearchHit(**processed_hit))

        document_string = '\n\n----\n\n'.join([str(document) for document in search_hits])
        return "> Search Results for `" + query + "`\n\n" + document_string
    except Exception as e:
        logger.error("Error searching documents: %s; query_chars=%s", e, len(query or ""))
        if not isinstance(e, ModelRetry):
            report_tool("unavailable", f"document search: {reason(e)}")
        raise ModelRetry("Error searching documents, please try again")
