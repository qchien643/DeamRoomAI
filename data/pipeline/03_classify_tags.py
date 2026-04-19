"""
Step 03: Classify raw tags into faceted taxonomy.

For each unmapped raw_tag:
  1. LLM determines which facet it belongs to
  2. LLM writes a canonical name + description (blind — no existing tags shown)
  3. Get existing tag NAMES in that facet
  4. LLM decides: synonym of existing tag → map, or new concept → create

Results saved to SQLite: tags, raw_tag_mappings, model_tags.
"""
import os
import json
import time
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent.parent / ".env")

DATA_DIR = Path(__file__).resolve().parent.parent
DB_DIR = DATA_DIR / "db"
DB_PATH = DB_DIR / "furniture.db"

BATCH_SIZE = 20  # raw tags per LLM call

llm_client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)
LLM_MODEL = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")


def get_facets(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT id, name, display_name, description FROM facets").fetchall()
    return [{"id": r[0], "name": r[1], "display_name": r[2], "description": r[3]} for r in rows]


def get_unmapped_raw_tags(conn: sqlite3.Connection) -> list[str]:
    """Get all unique raw_tags that don't have a mapping yet."""
    rows = conn.execute("""
        SELECT DISTINCT mrt.raw_tag
        FROM model_raw_tags mrt
        WHERE mrt.raw_tag NOT IN (SELECT raw_tag FROM raw_tag_mappings)
        ORDER BY mrt.raw_tag
    """).fetchall()
    return [r[0] for r in rows]


def get_existing_tags_in_facet(conn: sqlite3.Connection, facet_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM tags WHERE facet_id = ? ORDER BY name", (facet_id,)
    ).fetchall()
    return [r[0] for r in rows]


def get_facet_id_by_name(conn: sqlite3.Connection, facet_name: str) -> int | None:
    row = conn.execute("SELECT id FROM facets WHERE name = ?", (facet_name,)).fetchone()
    return row[0] if row else None


def llm_call(system_prompt: str, user_prompt: str) -> str:
    resp = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def classify_facets_batch(raw_tags: list[str], facets: list[dict]) -> dict:
    """Step ①: LLM determines which facet each raw_tag belongs to. Returns {raw_tag: facet_name}."""
    facets_desc = "\n".join(
        f"- {f['name']} ({f['display_name']}): {f['description']}"
        for f in facets
    )
    system = f"""You are a furniture taxonomy expert. Given a list of tags from 3D furniture models,
classify each tag into exactly one of these facets:

{facets_desc}
- discard: Tags that are technical (3D software, file formats), meaningless numbers, usernames, or completely unrelated to furniture.

Respond in JSON format: {{"results": [{{"tag": "...", "facet": "..."}}]}}
Only use facet names from the list above, or "discard"."""

    user = f"Classify these tags:\n{json.dumps(raw_tags)}"
    result_text = llm_call(system, user)

    # Parse JSON from response
    try:
        # Handle markdown code blocks
        if "```" in result_text:
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
        data = json.loads(result_text)
        return {item["tag"]: item["facet"] for item in data.get("results", [])}
    except (json.JSONDecodeError, KeyError):
        print(f"    Warning: Failed to parse LLM response for facet classification")
        return {}


def generate_canonical_blind(raw_tags_with_facets: list[dict]) -> list[dict]:
    """Step ②: LLM writes canonical name + description for each tag WITHOUT seeing existing tags."""
    system = """You are a furniture taxonomy expert. For each tag, write:
- A clean canonical name (lowercase, concise English)
- A brief description in English explaining what this tag means in the context of furniture/interior design (1-2 sentences)

IMPORTANT: Generate descriptions independently. Do not reference any other tags.

Respond in JSON: {"results": [{"raw_tag": "...", "facet": "...", "canonical_name": "...", "description": "..."}]}"""

    tags_list = [{"raw_tag": t["raw_tag"], "facet": t["facet"]} for t in raw_tags_with_facets]
    user = f"Generate canonical names and descriptions:\n{json.dumps(tags_list, ensure_ascii=False)}"
    result_text = llm_call(system, user)

    try:
        if "```" in result_text:
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
        data = json.loads(result_text)
        return data.get("results", [])
    except (json.JSONDecodeError, KeyError):
        print(f"    Warning: Failed to parse LLM response for canonical generation")
        return []


def check_synonyms_batch(candidates: list[dict], conn: sqlite3.Connection, facets: list[dict]) -> list[dict]:
    """Step ③+④: For each candidate, get existing tag names in its facet, then LLM decides synonym or new."""
    # Group by facet for efficiency
    facet_map = {f["name"]: f["id"] for f in facets}

    # Build context: for each candidate, add existing tag names in same facet
    for c in candidates:
        facet_id = facet_map.get(c["facet"])
        if facet_id:
            existing = get_existing_tags_in_facet(conn, facet_id)
            c["existing_tags"] = existing
        else:
            c["existing_tags"] = []

    # Only ask LLM about candidates that have existing tags to compare against
    needs_check = [c for c in candidates if c["existing_tags"]]
    no_check = [c for c in candidates if not c["existing_tags"]]

    # Mark no_check as all new (no existing tags in their facet)
    for c in no_check:
        c["decision"] = "new"
        c["match_tag"] = None

    if needs_check:
        system = """You are a furniture taxonomy expert. For each new tag, compare it against existing tags in the SAME facet.

RULES for deciding "synonym":
- ONLY if they mean the EXACT SAME concept (e.g., "wooden" = "wood", "couch" = "sofa")
- Do NOT merge specific subtypes into general types (e.g., "oak" ≠ "wood", "navy" ≠ "blue")
- Do NOT merge related but distinct concepts (e.g., "table" ≠ "desk", "art_deco" ≠ "vintage")

Respond in JSON: {"results": [{"raw_tag": "...", "decision": "synonym"|"new", "match_tag": "existing_tag_name_or_null"}]}"""

        items = [
            {
                "raw_tag": c["raw_tag"],
                "canonical_name": c["canonical_name"],
                "description": c["description"],
                "existing_tags_in_facet": c["existing_tags"],
            }
            for c in needs_check
        ]
        user = f"Check synonyms:\n{json.dumps(items, ensure_ascii=False)}"
        result_text = llm_call(system, user)

        try:
            if "```" in result_text:
                result_text = result_text.split("```")[1]
                if result_text.startswith("json"):
                    result_text = result_text[4:]
            data = json.loads(result_text)
            decisions = {d["raw_tag"]: d for d in data.get("results", [])}

            for c in needs_check:
                dec = decisions.get(c["raw_tag"], {})
                c["decision"] = dec.get("decision", "new")
                c["match_tag"] = dec.get("match_tag")
        except (json.JSONDecodeError, KeyError):
            print(f"    Warning: Failed to parse synonym check, treating all as new")
            for c in needs_check:
                c["decision"] = "new"
                c["match_tag"] = None

    return candidates


def save_results(conn: sqlite3.Connection, candidates: list[dict], facets: list[dict]):
    """Save classification results to SQLite."""
    facet_map = {f["name"]: f["id"] for f in facets}
    new_tags = 0
    mapped_tags = 0

    for c in candidates:
        facet_id = facet_map.get(c["facet"])
        if not facet_id:
            continue

        if c["decision"] == "synonym" and c.get("match_tag"):
            # Map to existing tag
            row = conn.execute(
                "SELECT id FROM tags WHERE facet_id = ? AND name = ?",
                (facet_id, c["match_tag"]),
            ).fetchone()
            if row:
                tag_id = row[0]
                conn.execute(
                    "INSERT OR IGNORE INTO raw_tag_mappings (raw_tag, tag_id) VALUES (?, ?)",
                    (c["raw_tag"], tag_id),
                )
                mapped_tags += 1
                continue

        # Create new tag
        try:
            cursor = conn.execute(
                "INSERT INTO tags (facet_id, name, description) VALUES (?, ?, ?)",
                (facet_id, c["canonical_name"], c["description"]),
            )
            tag_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            # Tag name already exists in this facet
            row = conn.execute(
                "SELECT id FROM tags WHERE facet_id = ? AND name = ?",
                (facet_id, c["canonical_name"]),
            ).fetchone()
            tag_id = row[0] if row else None
            if not tag_id:
                continue

        conn.execute(
            "INSERT OR IGNORE INTO raw_tag_mappings (raw_tag, tag_id) VALUES (?, ?)",
            (c["raw_tag"], tag_id),
        )
        new_tags += 1

    # Rebuild model_tags from raw_tag_mappings
    conn.execute("DELETE FROM model_tags")
    conn.execute("""
        INSERT OR IGNORE INTO model_tags (model_id, tag_id)
        SELECT mrt.model_id, rtm.tag_id
        FROM model_raw_tags mrt
        JOIN raw_tag_mappings rtm ON mrt.raw_tag = rtm.raw_tag
    """)

    conn.commit()
    return new_tags, mapped_tags


def main():
    print("[03_classify] Starting tag classification...")
    conn = sqlite3.connect(str(DB_PATH))

    try:
        facets = get_facets(conn)
        unmapped = get_unmapped_raw_tags(conn)

        if not unmapped:
            print("  No unmapped raw tags. Nothing to do.")
            return

        print(f"  {len(unmapped)} unmapped raw tags to classify")

        total_new = 0
        total_mapped = 0
        total_discarded = 0
        total_batches = (len(unmapped) + BATCH_SIZE - 1) // BATCH_SIZE

        for batch_num, i in enumerate(range(0, len(unmapped), BATCH_SIZE), 1):
            batch = unmapped[i:i + BATCH_SIZE]
            print(f"\n  Batch {batch_num}/{total_batches} ({len(batch)} tags)...")

            # Step ①: Classify facets
            print(f"    ① Classifying facets...", end=" ")
            facet_results = classify_facets_batch(batch, facets)
            discarded = [t for t in batch if facet_results.get(t) == "discard"]
            valid = [
                {"raw_tag": t, "facet": facet_results[t]}
                for t in batch
                if t in facet_results and facet_results[t] != "discard"
            ]
            total_discarded += len(discarded)
            print(f"{len(valid)} valid, {len(discarded)} discarded")

            if not valid:
                # Save discarded as mapped to a special "discard" entry to avoid re-processing
                for t in discarded:
                    conn.execute(
                        "INSERT OR IGNORE INTO raw_tag_mappings (raw_tag, tag_id) VALUES (?, ?)",
                        (t, -1),
                    )
                conn.commit()
                continue

            # Step ②: Generate canonical names (blind)
            print(f"    ② Generating canonical names (blind)...", end=" ")
            canonical_results = generate_canonical_blind(valid)
            print(f"OK ({len(canonical_results)} results)")

            if not canonical_results:
                continue

            # Step ③+④: Check synonyms
            print(f"    ③④ Checking synonyms...", end=" ")
            final_results = check_synonyms_batch(canonical_results, conn, facets)
            new_count = sum(1 for r in final_results if r.get("decision") == "new")
            syn_count = sum(1 for r in final_results if r.get("decision") == "synonym")
            print(f"{new_count} new, {syn_count} synonyms")

            # Save
            n, m = save_results(conn, final_results, facets)
            total_new += n
            total_mapped += m

            # Save discarded
            for t in discarded:
                conn.execute(
                    "INSERT OR IGNORE INTO raw_tag_mappings (raw_tag, tag_id) VALUES (?, ?)",
                    (t, -1),
                )
            conn.commit()

            time.sleep(1)  # Rate limit

        # Final stats
        total_tags = conn.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
        total_mappings = conn.execute(
            "SELECT COUNT(*) FROM raw_tag_mappings WHERE tag_id > 0"
        ).fetchone()[0]
        total_model_tags = conn.execute("SELECT COUNT(*) FROM model_tags").fetchone()[0]

        print(f"\n[03_classify] Done:")
        print(f"  New canonical tags created: {total_new}")
        print(f"  Mapped to existing tags:    {total_mapped}")
        print(f"  Discarded (not furniture):   {total_discarded}")
        print(f"  Total canonical tags in DB:  {total_tags}")
        print(f"  Total raw→canonical maps:    {total_mappings}")
        print(f"  Total model↔tag links:       {total_model_tags}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
