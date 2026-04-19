"""
Furniture Search App — Streamlit

Text search:  query → embed → find matching tags → show tags + related model images
Image search: upload → embed → find similar model images → show results
"""
import sqlite3
import hashlib
import streamlit as st
import torch
import open_clip
from PIL import Image
from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http.models import models as qmodels

DATA_DIR = Path(__file__).resolve().parent.parent
DB_DIR = DATA_DIR / "db"
DB_PATH = DB_DIR / "furniture.db"
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
QDRANT_STORAGE = DB_DIR / "qdrant_storage"

TEXT_COLLECTION = "tag_embeddings"
IMAGE_COLLECTION = "model_images"


@st.cache_resource
def load_text_model():
    return SentenceTransformer("intfloat/multilingual-e5-large")


@st.cache_resource
def load_clip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained="laion2b_s32b_b79k"
    )
    model = model.to(device).eval()
    return model, preprocess, device


def get_qdrant():
    return QdrantClient(path=str(QDRANT_STORAGE))


def get_db():
    return sqlite3.connect(str(DB_PATH))


def search_tags(query: str, top_k: int = 10) -> list[dict]:
    """Search tag descriptions by text query."""
    model = load_text_model()
    client = get_qdrant()

    vector = model.encode(f"query: {query}", normalize_embeddings=True).tolist()

    results = client.query_points(
        collection_name=TEXT_COLLECTION,
        query=vector,
        limit=top_k,
    ).points

    client.close()

    return [
        {
            "tag_id": r.payload["tag_id"],
            "tag_name": r.payload["tag_name"],
            "tag_description": r.payload["tag_description"],
            "facet": r.payload["facet"],
            "facet_display": r.payload["facet_display"],
            "aliases": r.payload.get("aliases", []),
            "score": r.score,
        }
        for r in results
    ]


def search_images(image: Image.Image, top_k: int = 10) -> list[dict]:
    """Search model images by uploaded image."""
    clip_model, preprocess, device = load_clip_model()
    client = get_qdrant()

    img = image.convert("RGB")
    img_input = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = clip_model.encode_image(img_input)
        features /= features.norm(dim=-1, keepdim=True)
        vector = features[0].cpu().numpy().tolist()

    results = client.query_points(
        collection_name=IMAGE_COLLECTION,
        query=vector,
        limit=top_k,
    ).points

    client.close()

    return [
        {
            "model_id": r.payload["model_id"],
            "model_uid": r.payload["model_uid"],
            "model_name": r.payload["model_name"],
            "thumbnail_path": r.payload.get("thumbnail_path", ""),
            "tags": r.payload.get("tags", {}),
            "score": r.score,
        }
        for r in results
    ]


def get_models_by_tag_ids(tag_ids: list[int], limit: int = 20) -> list[dict]:
    """Get models that have any of the given tag_ids."""
    conn = get_db()
    placeholders = ",".join("?" * len(tag_ids))

    rows = conn.execute(f"""
        SELECT DISTINCT m.id, m.uid, m.name, m.thumbnail_path, m.viewer_url,
               COUNT(mt.tag_id) as match_count
        FROM models m
        JOIN model_tags mt ON m.id = mt.model_id
        WHERE mt.tag_id IN ({placeholders})
        GROUP BY m.id
        ORDER BY match_count DESC
        LIMIT ?
    """, tag_ids + [limit]).fetchall()

    conn.close()
    return [
        {
            "model_id": r[0], "uid": r[1], "name": r[2],
            "thumbnail_path": r[3], "viewer_url": r[4],
            "match_count": r[5],
        }
        for r in rows
    ]


# ——— Streamlit UI ———
st.set_page_config(page_title=" Furniture Search", layout="wide")
st.title("🪑 Furniture Search")

tab_text, tab_image, tab_room = st.tabs(
    ["🔍 Text Search", "🖼️ Image Search", "🏠 Room Search"]
)

# ——— Text Search Tab ———
with tab_text:
    query = st.text_input(
        "Search for furniture...",
        placeholder="oak table, scandinavian chair, modern lamp...",
    )

    if query:
        with st.spinner("Searching..."):
            tag_results = search_tags(query, top_k=10)

        if tag_results:
            # ——— Related Tags ———
            st.subheader(" Related Tags")

            for tag in tag_results:
                score_pct = f"{tag['score']:.0%}"
                with st.expander(
                    f"**{tag['tag_name']}** [{tag['facet_display']}] — {score_pct}",
                    expanded=tag["score"] > 0.75,
                ):
                    st.write(f" {tag['tag_description']}")
                    if tag["aliases"]:
                        st.caption(f"Aliases: {', '.join(tag['aliases'])}")

            # ——— Related Models (images) ———
            top_tag_ids = [t["tag_id"] for t in tag_results if t["score"] > 0.5]
            if top_tag_ids:
                st.subheader(" Related Models")
                models = get_models_by_tag_ids(top_tag_ids, limit=20)

                if models:
                    cols = st.columns(4)
                    for i, m in enumerate(models):
                        with cols[i % 4]:
                            thumb = (
                                DATA_DIR / m["thumbnail_path"]
                                if m["thumbnail_path"]
                                else None
                            )
                            if thumb and thumb.exists():
                                st.image(str(thumb), use_container_width=True)
                            st.caption(
                                f"**{m['name']}**\n\n"
                                f"🏷️ {m['match_count']} tags match"
                            )
                            if m.get("viewer_url"):
                                st.markdown(f"[🔗 View 3D]({m['viewer_url']})")
                else:
                    st.info("No models found with these tags.")
        else:
            st.warning("No matching tags found.")

# ——— Image Search Tab ———
with tab_image:
    uploaded = st.file_uploader(
        "Upload furniture image", type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded image", width=300)

        with st.spinner("Searching for similar images..."):
            results = search_images(img, top_k=12)

        if results:
            st.subheader("🖼️ Similar Models")
            cols = st.columns(4)
            for i, r in enumerate(results):
                with cols[i % 4]:
                    thumb = (
                        DATA_DIR / r["thumbnail_path"] if r["thumbnail_path"] else None
                    )
                    if thumb and thumb.exists():
                        st.image(str(thumb), use_container_width=True)

                    st.caption(f"**{r['model_name']}**\n\nScore: {r['score']:.2f}")

                    # Show tags grouped by facet
                    if r.get("tags"):
                        tag_parts = []
                        for facet, tag_list in r["tags"].items():
                            if tag_list:
                                tag_parts.append(", ".join(tag_list))
                        if tag_parts:
                            st.caption(f"🏷️ {' · '.join(tag_parts)}")
        else:
            st.warning("No similar models found.")

# ——— Room Search Tab ———
with tab_room:
    import json as _json
    from room_search import SearchConfig, search_room, validate_room_input

    EXAMPLE_JSON = '''{
  "room_description": "A cozy Scandinavian living room",
  "items": [
    {
      "type": "table",
      "variants": [
        {
          "description": "A large oak dining table with clean lines",
          "tags": [
            { "name": "oak", "description": "Made from solid oak wood" },
            { "name": "scandinavian", "description": "Nordic minimalist design style" }
          ],
          "quantity": 1
        }
      ]
    },
    {
      "type": "chair",
      "variants": [
        {
          "description": "A vintage leather armchair in dark brown",
          "tags": [
            { "name": "vintage", "description": "Retro style from past decades" },
            { "name": "leather", "description": "Genuine or faux leather material" }
          ],
          "quantity": 2
        }
      ]
    }
  ]
}'''

    st.markdown("### ⚙️ Configuration")
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        cfg_n = st.number_input(
            "N (intersection threshold)",
            min_value=1, max_value=100, value=10,
            help="Stop intersecting when result count drops to ≤ N",
        )
    with col_cfg2:
        cfg_img_k = st.number_input(
            "Image search top-K",
            min_value=1, max_value=50, value=20,
            help="How many models to retrieve from CLIP image search",
        )
    with col_cfg3:
        cfg_max_results = st.number_input(
            "Max results per variant",
            min_value=1, max_value=50, value=15,
            help="Maximum models returned per variant after re-ranking",
        )

    st.markdown("### 📝 Room Layout JSON")
    json_input = st.text_area(
        "Paste your room JSON here",
        value=EXAMPLE_JSON,
        height=350,
    )

    if st.button("🔍 Search Room", type="primary", use_container_width=True):
        # Validate first
        try:
            validate_room_input(json_input)
        except ValueError as e:
            st.error(f"❌ {e}")
            st.stop()

        # Build config from UI controls
        cfg = SearchConfig(
            intersection_threshold_n=cfg_n,
            image_search_top_k=cfg_img_k,
            max_results_per_variant=cfg_max_results,
        )

        with st.spinner("🔄 Preparing & searching (Phase 1 + Phase 2)..."):
            text_mdl = load_text_model()
            clip_mdl, clip_pre, clip_dev = load_clip_model()

            output = search_room(
                json_input, text_mdl, clip_mdl, clip_pre, clip_dev, cfg
            )

        if output.get("room_description"):
            st.info(f"🏠 {output['room_description']}")

        # ——— Display Results Per Variant ———
        for idx, res in enumerate(output["results"]):
            type_label = res["type"].title()
            qty = res.get("quantity", 1)
            header = f"**{type_label}** × {qty}" if qty > 1 else f"**{type_label}**"

            with st.expander(
                f"📦 {header} — {res['description'][:80]}",
                expanded=True,
            ):
                # Stats row
                stats = res.get("stats", {})
                c1, c2, c3 = st.columns(3)
                c1.metric("Tag results", stats.get("tag_results", 0))
                c2.metric("Image results", stats.get("image_results", 0))
                c3.metric("Merged", stats.get("merged", 0))

                # Matched canonical tags
                if res.get("matched_tags"):
                    tag_strs = []
                    seen = set()
                    for t in res["matched_tags"]:
                        key = t["tag_name"]
                        if key not in seen:
                            seen.add(key)
                            tag_strs.append(
                                f"`{t['tag_name']}` ({t['facet']}, {t['score']:.0%})"
                            )
                    st.markdown("**Matched Tags:** " + " · ".join(tag_strs))

                # ——— Model Thumbnail Grid ———
                models_data = res.get("models", [])
                if models_data:
                    cols = st.columns(4)
                    for i, m in enumerate(models_data):
                        with cols[i % 4]:
                            thumb_path = m.get("thumbnail_path")
                            if thumb_path:
                                thumb_file = DATA_DIR / thumb_path
                                if thumb_file.exists():
                                    st.image(str(thumb_file), use_container_width=True)

                            model_name = m.get("name", f"Model #{m.get('model_id', '?')}")
                            score = m.get("score", 0)
                            st.caption(
                                f"**{model_name}**\n\n"
                                f"Score: {score:.4f}"
                            )

                            # Show tags grouped by facet
                            model_tags = m.get("tags", {})
                            if model_tags:
                                parts = []
                                for facet, tlist in model_tags.items():
                                    if tlist:
                                        parts.append(", ".join(tlist[:3]))
                                if parts:
                                    st.caption(f"🏷️ {' · '.join(parts[:4])}")

                            viewer = m.get("viewer_url")
                            if viewer:
                                st.markdown(f"[🔗 View 3D]({viewer})")
                else:
                    st.warning("No matching models found for this variant.")

        # ——— Raw JSON Output (collapsible) ———
        with st.expander("📋 Raw JSON Output", expanded=False):
            st.json(output)

