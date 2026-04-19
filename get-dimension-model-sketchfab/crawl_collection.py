"""
Cào toàn bộ models từ Sketchfab collection 'Furniture' (alexwerndesign)
URL: https://skfb.ly/oEJoI → collection UID: af21af0547c442729486f2a20257d8ee

Lưu vào e:\code\project\AIdesignRoom\data:
- thumbnails/{uid}.jpg
- models/{uid}/scene.gltf + scene.bin
- db/sketchfab.json (danh sách models đã chắt lọc)
"""
import requests
import json
import os
import io
import zipfile
import shutil
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table
from rich import box

load_dotenv(Path(__file__).parent / ".env")

DATA_DIR = Path(r"e:\code\project\AIdesignRoom\data")
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
MODELS_DIR = DATA_DIR / "models"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
DB_DIR = DATA_DIR / "db"

COLLECTION_UID = "af21af0547c442729486f2a20257d8ee"
GEOMETRY_EXTENSIONS = {".gltf", ".glb", ".bin"}

console = Console()


def setup_dirs():
    for d in [THUMBNAILS_DIR, MODELS_DIR, EMBEDDINGS_DIR, DB_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def get_headers():
    api_key = os.getenv("SKETCHFAB_API_KEY")
    return {"Authorization": f"Token {api_key}"}


def pick_thumbnail(thumbnails_data):
    images = thumbnails_data.get("images", [])
    if not images:
        return None
    sorted_imgs = sorted(images, key=lambda x: x.get("width", 0), reverse=True)
    chosen = sorted_imgs[1] if len(sorted_imgs) >= 2 else sorted_imgs[0]
    return {
        "url": chosen.get("url", ""),
        "width": chosen.get("width", 0),
        "height": chosen.get("height", 0),
    }


def fetch_collection_info(headers):
    resp = requests.get(
        f"https://api.sketchfab.com/v3/collections/{COLLECTION_UID}",
        headers=headers, timeout=30
    )
    resp.raise_for_status()
    return resp.json()


def fetch_all_collection_models(headers):
    """Lấy tất cả models từ collection (có pagination)."""
    all_models = []
    url = f"https://api.sketchfab.com/v3/collections/{COLLECTION_UID}/models"
    params = {"count": 24}

    while url:
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        results = data.get("results", [])
        all_models.extend(results)

        url = data.get("next")
        params = {}  # next URL already has params
        if url:
            time.sleep(0.5)  # Rate limiting

    return all_models


def filter_model(raw):
    """Chắt lọc chỉ giữ dữ liệu cốt lõi."""
    thumb_info = pick_thumbnail(raw.get("thumbnails", {}))
    uid = raw.get("uid", "")

    return {
        "name": raw.get("name", ""),
        "description": raw.get("description", ""),
        "tags": [t["name"] for t in raw.get("tags", []) if isinstance(t, dict)],
        "categories": [c["name"] for c in raw.get("categories", []) if isinstance(c, dict)],
        "thumbnail": thumb_info,
        "viewer_url": raw.get("viewerUrl", ""),
        "thumbnail_local_path": None,
        "gltf_local_path": None,
        "_uid": uid,  # internal use only, not saved to final JSON
    }


def download_thumbnail(model, uid):
    thumb = model.get("thumbnail")
    if not thumb or not thumb.get("url"):
        return None
    local_path = THUMBNAILS_DIR / f"{uid}.jpg"
    if local_path.exists():
        return str(local_path)
    try:
        resp = requests.get(thumb["url"], timeout=30)
        resp.raise_for_status()
        local_path.write_bytes(resp.content)
        return str(local_path)
    except Exception as e:
        console.print(f"  [yellow]⚠ Thumbnail lỗi: {e}[/]")
        return None


def download_gltf(uid, headers):
    model_dir = MODELS_DIR / uid
    if model_dir.exists() and any(model_dir.iterdir()):
        return str(model_dir)

    try:
        resp = requests.get(
            f"https://api.sketchfab.com/v3/models/{uid}/download",
            headers=headers, timeout=30
        )
        if resp.status_code == 403:
            return None
        resp.raise_for_status()

        gltf_data = resp.json().get("gltf", {})
        download_url = gltf_data.get("url", "")
        if not download_url:
            return None

        zip_resp = requests.get(download_url, stream=True, timeout=180)
        zip_resp.raise_for_status()

        # Read into memory
        chunks = []
        for chunk in zip_resp.iter_content(chunk_size=65536):
            chunks.append(chunk)
        zip_bytes = b"".join(chunks)

        # Extract geometry only
        model_dir.mkdir(exist_ok=True)
        extracted = []
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                ext = Path(info.filename).suffix.lower()
                if ext in GEOMETRY_EXTENSIONS:
                    filename = Path(info.filename).name
                    target = model_dir / filename
                    with zf.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted.append(str(target))

        if extracted:
            return str(model_dir)
        else:
            # Cleanup empty dir
            shutil.rmtree(model_dir, ignore_errors=True)
            return None

    except Exception as e:
        console.print(f"  [yellow]⚠ glTF lỗi: {e}[/]")
        return None


def main():
    setup_dirs()
    headers = get_headers()

    # === Collection info ===
    console.print("\n[bold cyan]📦 Đang lấy thông tin collection...[/]")
    col_info = fetch_collection_info(headers)
    col_name = col_info.get("name", "Unknown")
    model_count = col_info.get("modelCount", 0)
    console.print(f"   Collection: [bold]{col_name}[/]")
    console.print(f"   Số models: [bold green]{model_count}[/]")

    # === Fetch all models ===
    console.print("\n[bold cyan]🔍 Đang lấy danh sách models...[/]")
    raw_models = fetch_all_collection_models(headers)
    console.print(f"   Đã lấy: [bold]{len(raw_models)}[/] models")

    # === Process each model ===
    all_filtered = []
    success = 0
    skipped = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Đang xử lý models...", total=len(raw_models))

        for raw in raw_models:
            uid = raw.get("uid", "")
            name = raw.get("name", "?")
            progress.update(task, description=f"[bold blue]{name[:40]}...")

            # Filter
            model = filter_model(raw)

            # Download thumbnail
            thumb_path = download_thumbnail(model, uid)
            model["thumbnail_local_path"] = thumb_path

            # Download glTF
            gltf_path = download_gltf(uid, headers)
            model["gltf_local_path"] = gltf_path

            if gltf_path is None:
                skipped += 1
            else:
                success += 1

            # Remove internal uid
            del model["_uid"]
            all_filtered.append(model)

            progress.update(task, advance=1)
            time.sleep(0.3)  # Rate limiting

    # === Save to DB ===
    db_path = DB_DIR / "sketchfab_collection.json"
    with open(db_path, "w", encoding="utf-8") as f:
        json.dump({
            "collection_name": col_name,
            "collection_url": f"https://sketchfab.com/alexwerndesign/collections/furniture-{COLLECTION_UID}",
            "total_models": len(all_filtered),
            "scraped_at": datetime.now().isoformat(),
            "models": all_filtered,
        }, f, indent=2, ensure_ascii=False)

    # === Summary ===
    console.print(f"\n[bold green]✅ Hoàn tất![/]")
    console.print(f"   Thành công: {success}/{len(raw_models)} models")
    console.print(f"   Bỏ qua (không download được): {skipped}")
    console.print(f"   Database: {db_path}")

    # Stats table
    table = Table(title="Thống Kê", box=box.ROUNDED, border_style="cyan")
    table.add_column("Thư mục", style="bold")
    table.add_column("Số files", justify="right", style="green")

    thumb_count = len(list(THUMBNAILS_DIR.glob("*.jpg")))
    model_count = len(list(MODELS_DIR.iterdir()))

    table.add_row("thumbnails/", str(thumb_count))
    table.add_row("models/", str(model_count))
    table.add_row("db/collection JSON", "1")
    console.print(table)


if __name__ == "__main__":
    main()
