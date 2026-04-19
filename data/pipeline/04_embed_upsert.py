"""
Step 05: Embed tag descriptions + model thumbnails → Qdrant.

Two collections:
  - tag_embeddings:  text vectors of tag.description (e5-large 1024d), metadata: tag_id
  - model_images:    image vectors of thumbnails (CLIP ViT-H 1024d), metadata: model_id

Data source: SQLite furniture.db (primary storage).
"""
import os
import hashlib
import sqlite3
import torch
import open_clip
from PIL import Image
from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

DATA_DIR = Path(__file__).resolve().parent.parent
DB_DIR = DATA_DIR / "db"
DB_PATH = DB_DIR / "furniture.db"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
QDRANT_STORAGE = DB_DIR / "qdrant_storage"

VECTOR_SIZE_TEXT = 1024   # multilingual-e5-large
VECTOR_SIZE_IMAGE = 1024  # CLIP ViT-H-14

TEXT_COLLECTION = "tag_embeddings"
IMAGE_COLLECTION = "model_images"


def uid_to_int(uid_str: str) -> int:
    return int(hashlib.md5(uid_str.encode()).hexdigest()[:15], 16)


def ensure_collections(client: QdrantClient):
    """Create collections if they don't exist."""
    existing = {c.name for c in client.get_collections().collections}

    if TEXT_COLLECTION not in existing:
        client.create_collection(
            collection_name=TEXT_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE_TEXT, distance=Distance.COSINE),
        )
        print(f"  Created collection: {TEXT_COLLECTION}")

    if IMAGE_COLLECTION not in existing:
        client.create_collection(
            collection_name=IMAGE_COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE_IMAGE, distance=Distance.COSINE),
        )
        print(f"  Created collection: {IMAGE_COLLECTION}")


def get_existing_point_ids(client: QdrantClient, collection: str) -> set[int]:
    existing = set()
    try:
        offset = None
        while True:
            results, offset = client.scroll(
                collection_name=collection, limit=100, offset=offset,
                with_payload=False, with_vectors=False
            )
            for r in results:
                existing.add(r.id)
            if offset is None:
                break
    except Exception:
        pass
    return existing


def embed_tags(conn: sqlite3.Connection, client: QdrantClient, text_model: SentenceTransformer):
    """Embed tag descriptions and upsert to tag_embeddings collection."""
    print("\n[Tags] Embedding tag descriptions...")

    # Get all tags with facet info
    rows = conn.execute("""
        SELECT t.id, t.name, t.description, f.name as facet_name, f.display_name
        FROM tags t
        JOIN facets f ON t.facet_id = f.id
        ORDER BY t.id
    """).fetchall()

    if not rows:
        print("  No tags to embed")
        return

    # Get existing point IDs to skip
    existing_ids = get_existing_point_ids(client, TEXT_COLLECTION)

    # Filter to new tags only
    new_tags = [r for r in rows if r[0] not in existing_ids]
    if not new_tags:
        print(f"  All {len(rows)} tags already embedded, skipping")
        return

    print(f"  {len(new_tags)} new tags to embed (skipping {len(existing_ids)} existing)")

    # Build texts: "facet_display: name — description"
    texts = [
        f"query: {r[4]}: {r[1]} — {r[2]}"
        for r in new_tags
    ]

    # Embed batch
    vectors = text_model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    # Build points
    points = []
    for i, r in enumerate(new_tags):
        # Get all raw_tag aliases for this tag
        aliases = conn.execute(
            "SELECT raw_tag FROM raw_tag_mappings WHERE tag_id = ?", (r[0],)
        ).fetchall()
        alias_list = [a[0] for a in aliases]

        points.append(PointStruct(
            id=r[0],  # Use tag_id as point ID
            vector=vectors[i].tolist(),
            payload={
                "tag_id": r[0],
                "tag_name": r[1],
                "tag_description": r[2],
                "facet": r[3],
                "facet_display": r[4],
                "aliases": alias_list,
            }
        ))

    # Upsert in batches of 64
    for j in range(0, len(points), 64):
        batch = points[j:j+64]
        client.upsert(collection_name=TEXT_COLLECTION, points=batch)

    print(f"  Done: {len(points)} tag vectors upserted")


def embed_models(conn: sqlite3.Connection, client: QdrantClient,
                 clip_model, preprocess, tokenizer, device):
    """Embed model thumbnails and upsert to model_images collection."""
    print("\n[Models] Embedding model thumbnails...")

    rows = conn.execute("""
        SELECT id, uid, name, thumbnail_path
        FROM models
        ORDER BY id
    """).fetchall()

    if not rows:
        print("  No models to embed")
        return

    existing_ids = get_existing_point_ids(client, IMAGE_COLLECTION)
    new_models = [r for r in rows if uid_to_int(r[1]) not in existing_ids]

    if not new_models:
        print(f"  All {len(rows)} models already embedded, skipping")
        return

    print(f"  {len(new_models)} new models to embed (skipping {len(existing_ids)} existing)")

    points = []
    skipped = 0

    for r in new_models:
        model_id, uid, name, thumb_path = r
        thumb_full = DATA_DIR / thumb_path if thumb_path else None

        if not thumb_full or not thumb_full.exists():
            skipped += 1
            continue

        try:
            img = Image.open(thumb_full).convert("RGB")
            img_input = preprocess(img).unsqueeze(0).to(device)

            with torch.no_grad():
                features = clip_model.encode_image(img_input)
                features /= features.norm(dim=-1, keepdim=True)
                vec = features[0].cpu().numpy().tolist()

            # Get tags for this model
            tag_rows = conn.execute("""
                SELECT t.name, f.name as facet_name
                FROM model_tags mt
                JOIN tags t ON mt.tag_id = t.id
                JOIN facets f ON t.facet_id = f.id
                WHERE mt.model_id = ?
            """, (model_id,)).fetchall()

            tags_by_facet = {}
            for t_name, f_name in tag_rows:
                tags_by_facet.setdefault(f_name, []).append(t_name)

            points.append(PointStruct(
                id=uid_to_int(uid),
                vector=vec,
                payload={
                    "model_id": model_id,
                    "model_uid": uid,
                    "model_name": name,
                    "thumbnail_path": thumb_path,
                    "tags": tags_by_facet,
                }
            ))
        except Exception as e:
            print(f"    Warning: Failed to embed {name}: {e}")
            skipped += 1

    # Upsert in batches
    for j in range(0, len(points), 64):
        batch = points[j:j+64]
        client.upsert(collection_name=IMAGE_COLLECTION, points=batch)

    print(f"  Done: {len(points)} model image vectors upserted, {skipped} skipped")


def main():
    print("[05_embed] Starting embedding pipeline...")
    print(f"  DB: {DB_PATH}")
    print(f"  Qdrant: {QDRANT_STORAGE}")

    conn = sqlite3.connect(str(DB_PATH))
    client = QdrantClient(path=str(QDRANT_STORAGE))
    ensure_collections(client)

    # Load text model
    print("\n  Loading e5-large text model...")
    text_model = SentenceTransformer("intfloat/multilingual-e5-large")

    # Embed tags
    embed_tags(conn, client, text_model)

    # Free text model memory
    del text_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Load CLIP model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Loading CLIP model (device: {device})...")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained="laion2b_s32b_b79k"
    )
    clip_model = clip_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-H-14")

    # Embed models
    embed_models(conn, client, clip_model, preprocess, tokenizer, device)

    # Stats
    tag_count = client.get_collection(TEXT_COLLECTION).points_count
    model_count = client.get_collection(IMAGE_COLLECTION).points_count
    print(f"\n[05_embed] Done:")
    print(f"  tag_embeddings:  {tag_count} points")
    print(f"  model_images:    {model_count} points")

    client.close()
    conn.close()


if __name__ == "__main__":
    main()
