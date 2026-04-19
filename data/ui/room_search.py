"""
Room Search — 2-Phase Progressive Intersection Pipeline

Phase 1 (PREPARE): Batch all I/O once per request
Phase 2 (RESOLVE): Pure math per variant, zero I/O
"""
import json
import hashlib
import pickle
import logging
import sqlite3
import numpy as np
import torch
import open_clip
from pathlib import Path
from dataclasses import dataclass, field
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent
DB_DIR = DATA_DIR / "db"
DB_PATH = DB_DIR / "furniture.db"
QDRANT_STORAGE = DB_DIR / "qdrant_storage"

TEXT_COLLECTION = "tag_embeddings"
IMAGE_COLLECTION = "model_images"


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — Tune these parameters to control search behavior
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SearchConfig:
    """All tunable parameters in one place."""

    # ── Progressive Intersection ──────────────────────────────────────────
    # N: stop intersecting when result count drops to ≤ N.
    #    Return the previous iteration's result (which had > N).
    #    If the very first intersection ≤ N, return it immediately.
    intersection_threshold_n: int = 10

    # ── Tag Matching ──────────────────────────────────────────────────────
    # How many canonical tags to retrieve per raw tag from Qdrant
    tag_match_top_k: int = 3

    # Minimum similarity score to accept a canonical tag match (0.0–1.0)
    tag_match_min_score: float = 0.5

    # ── Image Search ──────────────────────────────────────────────────────
    # How many models to retrieve from CLIP image search
    image_search_top_k: int = 20

    # Minimum CLIP similarity score to include an image result
    # CLIP text-image cosine similarities are typically 0.15–0.35
    image_search_min_score: float = 0.15

    # ── Final Output ──────────────────────────────────────────────────────
    # Maximum number of models to return per variant after re-ranking
    max_results_per_variant: int = 15

    # ── Type Matching ─────────────────────────────────────────────────────
    # How many canonical tags to check when matching type to Object Type facet
    type_match_top_k: int = 5

    # ── Redis (optional) ──────────────────────────────────────────────────
    redis_enabled: bool = False
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_ttl_type: int = 3600       # 1 hour  — type → model_ids
    redis_ttl_tag_vec: int = 86400   # 24 hours — tag embedding vector
    redis_ttl_tag_models: int = 3600 # 1 hour  — tag → model_ids
    redis_ttl_img_vec: int = 86400   # 24 hours — CLIP vector


# Default config instance — import and modify this to tune behavior
CONFIG = SearchConfig()

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# REDIS HELPERS (optional, graceful fallback to no-cache)
# ══════════════════════════════════════════════════════════════════════════════

def _get_redis(cfg: SearchConfig):
    """Get a Redis connection, or None if disabled/unavailable."""
    if not cfg.redis_enabled:
        return None
    try:
        import redis
        r = redis.Redis(host=cfg.redis_host, port=cfg.redis_port, db=cfg.redis_db)
        r.ping()
        return r
    except Exception as e:
        log.warning(f"Redis unavailable, running without cache: {e}")
        return None


def _redis_get(r, key: str):
    """Get a pickled value from Redis, or None."""
    if r is None:
        return None
    try:
        data = r.get(key)
        if data is not None:
            return pickle.loads(data)
    except Exception:
        pass
    return None


def _redis_set(r, key: str, value, ttl: int):
    """Store a pickled value in Redis with TTL."""
    if r is None:
        return
    try:
        r.setex(key, ttl, pickle.dumps(value))
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# REQUEST CONTEXT — holds all cached data for one request
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class RequestContext:
    """All pre-computed data for Phase 2 (zero I/O)."""

    # type_name → set of model_ids
    type_cache: dict[str, set[int]] = field(default_factory=dict)

    # (raw_tag_name, raw_tag_desc) → set of model_ids
    tag_cache: dict[tuple[str, str], set[int]] = field(default_factory=dict)

    # (raw_tag_name, raw_tag_desc) → list of matched canonical tag info
    tag_matches: dict[tuple[str, str], list[dict]] = field(default_factory=dict)

    # model_id → CLIP vector (numpy array)
    clip_vectors: dict[int, np.ndarray] = field(default_factory=dict)

    # description text → CLIP vector (for re-ranking)
    desc_vectors: dict[str, np.ndarray] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def validate_room_input(json_str: str) -> dict:
    """Parse and validate room search JSON input."""
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}")

    if "items" not in data or not isinstance(data["items"], list):
        raise ValueError("Missing 'items' array")

    for i, item in enumerate(data["items"]):
        if "type" not in item:
            raise ValueError(f"items[{i}]: missing 'type'")
        if "variants" not in item or not isinstance(item["variants"], list):
            raise ValueError(f"items[{i}]: missing 'variants' array")

        for j, variant in enumerate(item["variants"]):
            if "description" not in variant:
                raise ValueError(f"items[{i}].variants[{j}]: missing 'description'")
            if "tags" not in variant or not isinstance(variant["tags"], list):
                raise ValueError(f"items[{i}].variants[{j}]: missing 'tags' array")

            for k, tag in enumerate(variant["tags"]):
                if not isinstance(tag, dict) or "name" not in tag or "description" not in tag:
                    raise ValueError(
                        f"items[{i}].variants[{j}].tags[{k}]: "
                        "must be {{\"name\": \"...\", \"description\": \"...\"}}"
                    )

            variant.setdefault("quantity", 1)

    return data


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1: PREPARE — batch all I/O
# ══════════════════════════════════════════════════════════════════════════════

def _get_db():
    return sqlite3.connect(str(DB_PATH))


def _get_qdrant():
    return QdrantClient(path=str(QDRANT_STORAGE))


def _batch_type_filter(unique_types: set[str], conn: sqlite3.Connection,
                       client: QdrantClient, text_model: SentenceTransformer,
                       cfg: SearchConfig, redis_conn=None) -> dict[str, set[int]]:
    """Step 1: For each type, find models tagged with matching Object Type."""
    cache = {}

    for type_name in unique_types:
        # Check Redis first
        rkey = f"type:{type_name}"
        cached = _redis_get(redis_conn, rkey)
        if cached is not None:
            cache[type_name] = cached
            continue

        # Embed the type name and search tag_embeddings for Object Type facet
        query_text = f"query: {type_name}"
        vector = text_model.encode(query_text, normalize_embeddings=True).tolist()

        results = client.query_points(
            collection_name=TEXT_COLLECTION,
            query=vector,
            limit=cfg.type_match_top_k,
            query_filter=Filter(
                must=[FieldCondition(key="facet", match=MatchValue(value="object_type"))]
            ),
        ).points

        if not results:
            cache[type_name] = set()
            _redis_set(redis_conn, rkey, set(), cfg.redis_ttl_type)
            continue

        # Get model_ids for matched tag_ids
        tag_ids = [r.payload["tag_id"] for r in results if r.score >= cfg.tag_match_min_score]
        if not tag_ids:
            tag_ids = [results[0].payload["tag_id"]]  # fallback to best match

        placeholders = ",".join("?" * len(tag_ids))
        rows = conn.execute(
            f"SELECT DISTINCT model_id FROM model_tags WHERE tag_id IN ({placeholders})",
            tag_ids,
        ).fetchall()

        model_ids = {r[0] for r in rows}
        cache[type_name] = model_ids
        _redis_set(redis_conn, rkey, model_ids, cfg.redis_ttl_type)

    return cache


def _batch_tag_match(unique_tags: set[tuple[str, str]], client: QdrantClient,
                     text_model: SentenceTransformer, conn: sqlite3.Connection,
                     cfg: SearchConfig, redis_conn=None) -> tuple[dict, dict]:
    """Step 2: Map raw tags -> canonical tags -> model_ids via embedding similarity."""
    tag_cache = {}       # (name, desc) -> set of model_ids
    tag_matches = {}     # (name, desc) -> list of canonical tag info

    if not unique_tags:
        return tag_cache, tag_matches

    # Check Redis for cached results first
    tags_to_embed = []
    for name, desc in unique_tags:
        rkey = f"rawtag:{name}:{hashlib.md5(desc.encode()).hexdigest()[:8]}"
        cached = _redis_get(redis_conn, rkey)
        if cached is not None:
            tag_cache[(name, desc)] = cached["model_ids"]
            tag_matches[(name, desc)] = cached["matches"]
        else:
            tags_to_embed.append((name, desc))

    if not tags_to_embed:
        return tag_cache, tag_matches

    # Batch embed only uncached raw tags
    texts = [f"query: {name}: {desc}" for name, desc in tags_to_embed]
    vectors = text_model.encode(texts, normalize_embeddings=True)

    for i, (name, desc) in enumerate(tags_to_embed):
        vec = vectors[i].tolist()

        results = client.query_points(
            collection_name=TEXT_COLLECTION,
            query=vec,
            limit=cfg.tag_match_top_k,
        ).points

        # Filter by minimum score
        matched = [
            {
                "tag_id": r.payload["tag_id"],
                "tag_name": r.payload["tag_name"],
                "facet": r.payload["facet_display"],
                "score": r.score,
            }
            for r in results
            if r.score >= cfg.tag_match_min_score
        ]

        tag_matches[(name, desc)] = matched

        # Get model_ids from matched canonical tag_ids
        if matched:
            tag_ids = [m["tag_id"] for m in matched]
            placeholders = ",".join("?" * len(tag_ids))
            rows = conn.execute(
                f"SELECT DISTINCT model_id FROM model_tags WHERE tag_id IN ({placeholders})",
                tag_ids,
            ).fetchall()
            model_ids = {r[0] for r in rows}
            tag_cache[(name, desc)] = model_ids
        else:
            model_ids = set()
            tag_cache[(name, desc)] = model_ids

        # Cache in Redis
        rkey = f"rawtag:{name}:{hashlib.md5(desc.encode()).hexdigest()[:8]}"
        _redis_set(redis_conn, rkey, {"model_ids": model_ids, "matches": matched},
                   cfg.redis_ttl_tag_models)

    return tag_cache, tag_matches


def _prefetch_clip_vectors(candidate_ids: set[int],
                           client: QdrantClient) -> dict[int, np.ndarray]:
    """Step ③: Fetch CLIP vectors for all candidate models."""
    clip_cache = {}
    if not candidate_ids:
        return clip_cache

    # Scroll through model_images collection
    offset = None
    while True:
        results, offset = client.scroll(
            collection_name=IMAGE_COLLECTION,
            limit=100,
            offset=offset,
            with_vectors=True,
            with_payload=True,
        )
        for point in results:
            mid = point.payload.get("model_id")
            if mid in candidate_ids:
                clip_cache[mid] = np.array(point.vector, dtype=np.float32)
        if offset is None:
            break

    return clip_cache


def _embed_descriptions(unique_descs: set[str], clip_model, preprocess,
                        device) -> dict[str, np.ndarray]:
    """Embed variant descriptions with CLIP for re-ranking."""
    desc_cache = {}
    tokenizer = open_clip.get_tokenizer("ViT-H-14")

    for desc in unique_descs:
        tokens = tokenizer([desc]).to(device)
        with torch.no_grad():
            features = clip_model.encode_text(tokens)
            features /= features.norm(dim=-1, keepdim=True)
            desc_cache[desc] = features[0].cpu().numpy()

    return desc_cache


def prepare(data: dict, text_model: SentenceTransformer,
            clip_model, preprocess, device,
            cfg: SearchConfig = CONFIG) -> RequestContext:
    """Phase 1: Batch all I/O, populate RequestContext."""
    ctx = RequestContext()
    conn = _get_db()
    client = _get_qdrant()
    redis_conn = _get_redis(cfg)

    # -- Extract unique types, tags, and descriptions
    unique_types: set[str] = set()
    unique_tags: set[tuple[str, str]] = set()
    unique_descs: set[str] = set()

    for item in data["items"]:
        unique_types.add(item["type"].lower().strip())
        for variant in item["variants"]:
            unique_descs.add(variant["description"])
            for tag in variant["tags"]:
                unique_tags.add((
                    tag["name"].lower().strip(),
                    tag["description"].strip(),
                ))

    # -- Step 1: Batch SQL type filter (with Redis cache)
    ctx.type_cache = _batch_type_filter(
        unique_types, conn, client, text_model, cfg, redis_conn
    )

    # -- Step 2: Batch raw tag -> canonical tag matching (with Redis cache)
    ctx.tag_cache, ctx.tag_matches = _batch_tag_match(
        unique_tags, client, text_model, conn, cfg, redis_conn
    )

    # ── Collect all candidate model_ids for CLIP pre-fetch ────────────
    all_candidates = set()
    for models in ctx.type_cache.values():
        all_candidates |= models
    for models in ctx.tag_cache.values():
        all_candidates |= models

    # ── Step ③: Pre-fetch CLIP vectors ────────────────────────────────
    ctx.clip_vectors = _prefetch_clip_vectors(all_candidates, client)

    # ── Embed variant descriptions for re-ranking ─────────────────────
    ctx.desc_vectors = _embed_descriptions(unique_descs, clip_model, preprocess, device)

    client.close()
    conn.close()
    return ctx


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2: RESOLVE — pure math, zero I/O
# ══════════════════════════════════════════════════════════════════════════════

def progressive_intersect(type_models: set[int],
                          tag_sets: list[set[int]],
                          n: int) -> set[int]:
    """
    Merge tag sets progressively until count ≤ N.
    Returns the previous iteration's result (which had > N).
    If the very first intersection ≤ N, return it immediately.
    If no tags, return type_models.
    """
    if not tag_sets:
        return type_models

    # First intersection: tags[0] ∩ type_models
    current = tag_sets[0] & type_models
    if len(current) <= n:
        return current  # already ≤ N on first merge

    prev = current
    for i in range(1, len(tag_sets)):
        candidate = current & tag_sets[i]
        if len(candidate) <= n:
            return prev  # return previous iteration (> N)
        prev = candidate
        current = candidate

    return current  # all intersections still > N, return tightest result


def _image_search_filtered(ctx: RequestContext, description: str,
                           type_models: set[int],
                           cfg: SearchConfig) -> list[int]:
    """Find models by CLIP similarity, filtered to same type."""
    desc_vec = ctx.desc_vectors.get(description)
    if desc_vec is None:
        return []

    scored = []
    for mid, clip_vec in ctx.clip_vectors.items():
        if mid not in type_models:
            continue
        score = float(np.dot(desc_vec, clip_vec))
        if score >= cfg.image_search_min_score:
            scored.append((mid, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [mid for mid, _ in scored[:cfg.image_search_top_k]]


def _rerank_by_cosine(model_ids: list[int], description: str,
                      ctx: RequestContext,
                      cfg: SearchConfig) -> list[dict]:
    """Re-rank models by cosine similarity between CLIP vectors and description."""
    desc_vec = ctx.desc_vectors.get(description)
    if desc_vec is None:
        return [{"model_id": mid, "score": 0.0} for mid in model_ids]

    scored = []
    for mid in model_ids:
        clip_vec = ctx.clip_vectors.get(mid)
        if clip_vec is not None:
            score = float(np.dot(desc_vec, clip_vec))
        else:
            score = 0.0
        scored.append({"model_id": mid, "score": score})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:cfg.max_results_per_variant]


def resolve_variant(ctx: RequestContext, type_name: str,
                    tags: list[dict], description: str,
                    cfg: SearchConfig = CONFIG) -> dict:
    """Phase 2: Resolve one variant — pure math, zero I/O."""
    type_key = type_name.lower().strip()
    type_models = ctx.type_cache.get(type_key, set())

    # Build tag model sets
    tag_sets = []
    matched_tags_info = []
    for tag in tags:
        key = (tag["name"].lower().strip(), tag["description"].strip())
        models = ctx.tag_cache.get(key, set())
        if models:
            tag_sets.append(models)
        matches = ctx.tag_matches.get(key, [])
        matched_tags_info.extend(matches)

    # Progressive intersection
    tag_result = progressive_intersect(type_models, tag_sets, cfg.intersection_threshold_n)

    # Image search (type-filtered)
    image_result = _image_search_filtered(ctx, description, type_models, cfg)

    # Merge: tag_results ∪ image_results
    merged = list(tag_result | set(image_result))

    # Re-rank by cosine similarity
    ranked = _rerank_by_cosine(merged, description, ctx, cfg)

    return {
        "matched_tags": matched_tags_info,
        "models": ranked,
        "tag_result_count": len(tag_result),
        "image_result_count": len(image_result),
        "merged_count": len(merged),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def search_room(json_str: str, text_model: SentenceTransformer,
                clip_model, preprocess, device,
                cfg: SearchConfig = CONFIG) -> dict:
    """
    Full room search: validate → Phase 1 → Phase 2 → enrich with metadata.

    Returns structured JSON:
    {
      "room_description": "...",
      "results": [
        {
          "type": "table",
          "description": "...",
          "quantity": 1,
          "tags_input": ["oak", "modern"],
          "matched_tags": [...],
          "stats": {"tag_results": 10, "image_results": 10, "merged": 15},
          "models": [
            {
              "model_id": 242,
              "name": "Modern Oak Table",
              "thumbnail_path": "thumbnails/abc123.jpg",
              "viewer_url": "https://...",
              "score": 0.289,
              "tags": {"material": ["wood"], "style": ["modern"]}
            }, ...
          ]
        }, ...
      ]
    }
    """
    data = validate_room_input(json_str)

    # Phase 1: PREPARE
    ctx = prepare(data, text_model, clip_model, preprocess, device, cfg)

    # Phase 2: RESOLVE each variant
    raw_results = []
    all_model_ids = set()

    for item in data["items"]:
        type_name = item["type"]
        for variant in item["variants"]:
            result = resolve_variant(
                ctx, type_name, variant["tags"], variant["description"], cfg
            )
            raw_results.append({
                "type": type_name,
                "description": variant["description"],
                "quantity": variant.get("quantity", 1),
                "tags_input": [t["name"] for t in variant["tags"]],
                "result": result,
            })
            for m in result["models"]:
                all_model_ids.add(m["model_id"])

    # ── Enrich: fetch model metadata from SQLite ──────────────────────
    conn = _get_db()

    model_meta = {}
    if all_model_ids:
        placeholders = ",".join("?" * len(all_model_ids))
        id_list = list(all_model_ids)

        rows = conn.execute(
            f"""SELECT id, uid, name, thumbnail_path, viewer_url
                FROM models WHERE id IN ({placeholders})""",
            id_list,
        ).fetchall()

        for row in rows:
            mid, uid, name, thumb, viewer = row
            # Fetch tags for this model
            tag_rows = conn.execute("""
                SELECT t.name, f.display_name
                FROM model_tags mt
                JOIN tags t ON mt.tag_id = t.id
                JOIN facets f ON t.facet_id = f.id
                WHERE mt.model_id = ?
            """, (mid,)).fetchall()

            tags_by_facet = {}
            for t_name, f_name in tag_rows:
                tags_by_facet.setdefault(f_name, []).append(t_name)

            model_meta[mid] = {
                "model_id": mid,
                "uid": uid,
                "name": name,
                "thumbnail_path": thumb,
                "viewer_url": viewer,
                "tags": tags_by_facet,
            }

    conn.close()

    # ── Build final structured output ─────────────────────────────────
    results = []
    for raw in raw_results:
        r = raw["result"]
        enriched_models = []
        for m in r["models"]:
            meta = model_meta.get(m["model_id"], {})
            enriched_models.append({
                **meta,
                "score": round(m["score"], 4),
            })

        results.append({
            "type": raw["type"],
            "description": raw["description"],
            "quantity": raw["quantity"],
            "tags_input": raw["tags_input"],
            "matched_tags": r["matched_tags"],
            "stats": {
                "tag_results": r["tag_result_count"],
                "image_results": r["image_result_count"],
                "merged": r["merged_count"],
            },
            "models": enriched_models,
        })

    return {
        "room_description": data.get("room_description", ""),
        "results": results,
    }

