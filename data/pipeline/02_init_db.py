"""
Step 02: Initialize SQLite database.

Creates the furniture.db schema, seeds 9 facets,
and imports models from sketchfab_collection.json.
"""
import json
import sqlite3
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent
DB_DIR = DATA_DIR / "db"
DB_PATH = DB_DIR / "furniture.db"
COLLECTION_FILE = DB_DIR / "sketchfab_collection.json"

FACETS = [
    ("object_type", "Object Type",
     "The functional classification of the furniture: table, chair, cabinet, bed, lamp, shelf, sofa, mirror, etc."),
    ("material", "Material",
     "The primary physical matter the item is made of: wood, metal, glass, fabric, leather, plastic, stone, bamboo, rattan, ceramic, etc."),
    ("color", "Color",
     "The dominant color or color scheme: white, black, brown, red, blue, yellow, gray, beige, pink, etc."),
    ("style", "Style",
     "The design style or artistic movement: Scandinavian, industrial, minimalist, baroque, art-deco, rustic, bohemian, etc."),
    ("era", "Era",
     "The historical period or design trend over time: mid-century, modern, contemporary, Victorian, antique, retro, etc."),
    ("origin", "Origin",
     "The geographical or cultural origin of the design: Japanese, Chinese, Nordic, Italian, French, Korean, etc."),
    ("room", "Room",
     "The intended room or space for the item: living room, bedroom, kitchen, bathroom, outdoor, office, etc."),
    ("brand", "Brand",
     "The manufacturer or designer brand: IKEA, Vitra, Herman Miller, Muji, etc."),
    ("attribute", "Attribute",
     "Key characteristics, properties, or features: comfortable, luxurious, compact, foldable, handmade, vintage, etc."),
]


def create_schema(conn: sqlite3.Connection):
    """Create all tables with proper constraints."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS facets (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            description TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tags (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            facet_id    INTEGER NOT NULL REFERENCES facets(id),
            name        TEXT NOT NULL,
            description TEXT NOT NULL,
            UNIQUE(facet_id, name)
        );

        CREATE TABLE IF NOT EXISTS categories (
            id   INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL
        );

        CREATE TABLE IF NOT EXISTS models (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            uid             TEXT UNIQUE NOT NULL,
            name            TEXT NOT NULL,
            description     TEXT,
            viewer_url      TEXT,
            thumbnail_path  TEXT
        );

        CREATE TABLE IF NOT EXISTS model_tags (
            model_id INTEGER NOT NULL REFERENCES models(id),
            tag_id   INTEGER NOT NULL REFERENCES tags(id),
            PRIMARY KEY (model_id, tag_id)
        );

        CREATE TABLE IF NOT EXISTS model_categories (
            model_id    INTEGER NOT NULL REFERENCES models(id),
            category_id INTEGER NOT NULL REFERENCES categories(id),
            PRIMARY KEY (model_id, category_id)
        );

        CREATE TABLE IF NOT EXISTS model_raw_tags (
            model_id INTEGER NOT NULL REFERENCES models(id),
            raw_tag  TEXT NOT NULL,
            PRIMARY KEY (model_id, raw_tag)
        );

        CREATE TABLE IF NOT EXISTS raw_tag_mappings (
            id      INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_tag TEXT UNIQUE NOT NULL,
            tag_id  INTEGER NOT NULL REFERENCES tags(id)
        );
    """)
    conn.execute("PRAGMA foreign_keys = ON")


def seed_facets(conn: sqlite3.Connection):
    """Insert predefined facets if not already present."""
    existing = {row[0] for row in conn.execute("SELECT name FROM facets").fetchall()}
    new_facets = [(n, d, desc) for n, d, desc in FACETS if n not in existing]
    if new_facets:
        conn.executemany(
            "INSERT INTO facets (name, display_name, description) VALUES (?, ?, ?)",
            new_facets,
        )
        print(f"  Seeded {len(new_facets)} facets")
    else:
        print(f"  Facets already seeded ({len(existing)} exist)")


def import_models(conn: sqlite3.Connection) -> int:
    """Import models from sketchfab_collection.json. Returns count of new models."""
    if not COLLECTION_FILE.exists():
        print("  WARNING: sketchfab_collection.json not found, skipping model import")
        return 0

    with open(COLLECTION_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    models = data.get("models", [])
    existing_uids = {
        row[0] for row in conn.execute("SELECT uid FROM models").fetchall()
    }

    new_count = 0
    for item in models:
        # Extract UID from thumbnail_local_path or _uid field
        uid = item.get("_uid", "")
        if not uid:
            thumb_path = item.get("thumbnail_local_path", "")
            if thumb_path:
                uid = Path(thumb_path).stem
        if not uid or uid in existing_uids:
            continue

        # Insert model
        cursor = conn.execute(
            """INSERT INTO models (uid, name, description, viewer_url, thumbnail_path)
               VALUES (?, ?, ?, ?, ?)""",
            (
                uid,
                item.get("name", ""),
                item.get("description", ""),
                item.get("viewer_url", ""),
                item.get("thumbnail_local_path", ""),
            ),
        )
        model_id = cursor.lastrowid

        # Insert raw tags
        tags_raw = item.get("tags", [])
        for t in tags_raw:
            tag_name = t["name"] if isinstance(t, dict) else str(t)
            tag_lower = tag_name.lower().strip()
            if tag_lower:
                try:
                    conn.execute(
                        "INSERT OR IGNORE INTO model_raw_tags (model_id, raw_tag) VALUES (?, ?)",
                        (model_id, tag_lower),
                    )
                except Exception:
                    pass

        # Insert categories
        cats_raw = item.get("categories", [])
        for c in cats_raw:
            cat_name = c["name"] if isinstance(c, dict) else str(c)
            if cat_name:
                conn.execute(
                    "INSERT OR IGNORE INTO categories (name) VALUES (?)", (cat_name,)
                )
                cat_id = conn.execute(
                    "SELECT id FROM categories WHERE name = ?", (cat_name,)
                ).fetchone()[0]
                conn.execute(
                    "INSERT OR IGNORE INTO model_categories (model_id, category_id) VALUES (?, ?)",
                    (model_id, cat_id),
                )

        existing_uids.add(uid)
        new_count += 1

    return new_count


def main() -> int:
    """Initialize DB, seed facets, import models. Returns count of new models."""
    print("[02_init_db] Initializing database...")
    DB_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DB_PATH))
    try:
        create_schema(conn)
        seed_facets(conn)
        new_count = import_models(conn)
        conn.commit()

        # Print stats
        total_models = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
        total_raw_tags = conn.execute(
            "SELECT COUNT(DISTINCT raw_tag) FROM model_raw_tags"
        ).fetchone()[0]
        total_cats = conn.execute("SELECT COUNT(*) FROM categories").fetchone()[0]

        print(f"[02_init_db] Done:")
        print(f"  Models: {total_models} (new: {new_count})")
        print(f"  Unique raw tags: {total_raw_tags}")
        print(f"  Categories: {total_cats}")
        print(f"  Facets: {len(FACETS)}")

        return new_count
    finally:
        conn.close()


if __name__ == "__main__":
    main()
