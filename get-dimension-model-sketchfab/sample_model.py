"""
Lấy MỘT mô hình mẫu từ Sketchfab — dữ liệu cốt lõi cho embedding.
Lưu thumbnail + glTF vào e:\code\project\AIdesignRoom\data
"""
import requests
import json
import os
import io
import zipfile
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

DATA_DIR = Path(r"e:\code\project\AIdesignRoom\data")
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
MODELS_DIR = DATA_DIR / "models"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
DB_DIR = DATA_DIR / "db"

GEOMETRY_EXTENSIONS = {".gltf", ".glb", ".bin"}


def setup_dirs():
    """Tạo cấu trúc thư mục lưu trữ."""
    for d in [THUMBNAILS_DIR, MODELS_DIR, EMBEDDINGS_DIR, DB_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Data directory: {DATA_DIR}")
    print(f"     ├── thumbnails/   (ảnh thumbnail)")
    print(f"     ├── models/       (glTF/GLB geometry)")
    print(f"     ├── embeddings/   (CLIP vectors)")
    print(f"     └── db/           (SQLite database)")


def pick_thumbnail(thumbnails_data: dict) -> dict | None:
    """Chọn thumbnail to thứ nhì, fallback lớn nhất."""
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


def fetch_and_filter_model(uid: str, headers: dict) -> dict:
    """Lấy dữ liệu model từ API và chắt lọc chỉ phần cốt lõi."""
    resp = requests.get(
        f"https://api.sketchfab.com/v3/models/{uid}",
        headers=headers, timeout=30
    )
    resp.raise_for_status()
    raw = resp.json()

    thumb_info = pick_thumbnail(raw.get("thumbnails", {}))

    # === CHỈ GIỮ THÔNG TIN CỐT LÕI ===
    return {
        "name": raw.get("name", ""),
        "description": raw.get("description", ""),
        "tags": [t["name"] for t in raw.get("tags", []) if isinstance(t, dict)],
        "categories": [c["name"] for c in raw.get("categories", []) if isinstance(c, dict)],
        "thumbnail": thumb_info,
        "viewer_url": raw.get("viewerUrl", ""),
    }


def download_thumbnail(model_data: dict, uid: str) -> str | None:
    """Tải thumbnail về data/thumbnails/{uid}.jpg"""
    thumb = model_data.get("thumbnail")
    if not thumb or not thumb.get("url"):
        return None
    local_path = THUMBNAILS_DIR / f"{uid}.jpg"
    resp = requests.get(thumb["url"], timeout=30)
    resp.raise_for_status()
    local_path.write_bytes(resp.content)
    return str(local_path)


def download_gltf(uid: str, headers: dict) -> str | None:
    """Tải glTF geometry về data/models/{uid}/"""
    # Lấy download URL
    resp = requests.get(
        f"https://api.sketchfab.com/v3/models/{uid}/download",
        headers=headers, timeout=30
    )
    if resp.status_code == 403:
        print(f"     [SKIP] Model không cho phép download")
        return None
    resp.raise_for_status()

    gltf_data = resp.json().get("gltf", {})
    download_url = gltf_data.get("url", "")
    if not download_url:
        return None

    # Download zip
    print(f"     Đang tải glTF...")
    zip_resp = requests.get(download_url, timeout=120)
    zip_resp.raise_for_status()

    # Extract chỉ geometry files vào data/models/{uid}/
    model_dir = MODELS_DIR / uid
    model_dir.mkdir(exist_ok=True)

    extracted = []
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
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
    return None


def main():
    setup_dirs()
    print()

    api_key = os.getenv("SKETCHFAB_API_KEY")
    headers = {"Authorization": f"Token {api_key}"}

    # === Search 1 model ===
    print("[1/4] Tìm kiếm model 'bedroom bed'...")
    search_resp = requests.get(
        "https://api.sketchfab.com/v3/search",
        params={"type": "models", "q": "bedroom bed", "downloadable": "true", "count": 1},
        headers=headers, timeout=30,
    )
    search_resp.raise_for_status()
    results = search_resp.json().get("results", [])
    if not results:
        print("Không tìm thấy!")
        return

    uid = results[0]["uid"]
    print(f"     => {results[0].get('name', '?')} (uid: {uid})")

    # === Fetch & filter ===
    print("\n[2/4] Chắt lọc dữ liệu...")
    model_data = fetch_and_filter_model(uid, headers)

    # === Download thumbnail ===
    print("\n[3/4] Tải thumbnail...")
    thumb_path = download_thumbnail(model_data, uid)
    model_data["thumbnail_local_path"] = thumb_path
    print(f"     => {thumb_path}")

    # === Download glTF ===
    print("\n[4/4] Tải glTF geometry...")
    gltf_path = download_gltf(uid, headers)
    model_data["gltf_local_path"] = gltf_path
    print(f"     => {gltf_path}")

    # === Save sample JSON ===
    sample_path = DATA_DIR / "sample_model.json"
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump(model_data, f, indent=2, ensure_ascii=False)

    # === Display ===
    print("\n" + "=" * 60)
    print("  MẪU DỮ LIỆU CỐT LÕI")
    print("=" * 60)
    print(json.dumps(model_data, indent=2, ensure_ascii=False))

    # === Show dir structure ===
    print("\n--- Cấu trúc data/ ---")
    print(f"{DATA_DIR}/")
    print(f"├── thumbnails/")
    for f_item in THUMBNAILS_DIR.iterdir():
        print(f"│   └── {f_item.name}")
    print(f"├── models/")
    for d_item in MODELS_DIR.iterdir():
        if d_item.is_dir():
            print(f"│   └── {d_item.name}/")
            for ff in d_item.iterdir():
                print(f"│       └── {ff.name} ({ff.stat().st_size:,} bytes)")
    print(f"├── embeddings/      (CLIP vectors)")
    print(f"├── db/              (SQLite)")
    print(f"└── sample_model.json")


if __name__ == "__main__":
    main()
