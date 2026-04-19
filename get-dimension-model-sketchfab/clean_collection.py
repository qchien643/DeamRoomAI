import json
import os
import shutil
from pathlib import Path

DATA_DIR = Path(r"e:\code\project\AIdesignRoom\data")
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
MODELS_DIR = DATA_DIR / "models"
DB_FILE = DATA_DIR / "db" / "sketchfab_collection.json"

def main():
    if not DB_FILE.exists():
        print(f"Không tìm thấy file db: {DB_FILE}")
        return

    # 1. Đọc database hiện tại
    with open(DB_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    models = data.get("models", [])
    valid_models = []
    
    deleted_thumbnails = 0
    missing_gltf_records = 0
    
    print(f"Tổng số models ban đầu: {len(models)}")
    
    for m in models:
        # Trong data có trường gltf_local_path (có thể là null)
        # hoặc chúng ta có thể kiểm tra trực tiếp trong thư mục models/
        # do thumbnail_local_path trỏ tới file thumbnail 
        
        # Mở rộng logic: kiểm tra model thư mục có tồn tại không
        thumb_path = m.get("thumbnail_local_path")
        uid = Path(thumb_path).stem if thumb_path else None
        
        # Check nếu thư mục model tương ứng chứa các file .glb, .gltf, .bin
        model_dir = MODELS_DIR / uid if uid else None
        
        has_gltf = False
        if model_dir and model_dir.exists() and model_dir.is_dir():
            has_gltf = any(f.suffix.lower() in {".gltf", ".glb", ".bin"} for f in model_dir.iterdir())
        
        if has_gltf:
            # Model hop le
            valid_models.append(m)
        else:
            # Xoa thumbnail
            missing_gltf_records += 1
            if thumb_path and Path(thumb_path).exists():
                try:
                    Path(thumb_path).unlink()
                    deleted_thumbnails += 1
                except Exception as e:
                    print(f"Lỗi khi xoá thumbnail {thumb_path}: {e}")
            
            if model_dir and model_dir.exists():
                try:
                    shutil.rmtree(model_dir)
                except:
                    pass

    # 2. Xóa thumbnail dư thừa không có trong models (vd: model lỗi và json ko có)
    valid_uids = {Path(m.get("thumbnail_local_path", "")).stem for m in valid_models}
    for thumb in THUMBNAILS_DIR.glob("*.jpg"):
        if thumb.stem not in valid_uids and thumb.stem != "71073b5766534ce5b3fcff66e6c010f5": # giu sample
            try:
                thumb.unlink()
                deleted_thumbnails += 1
            except:
                pass
                
    # 3. List rác models thư mục
    for d in MODELS_DIR.iterdir():
        if d.is_dir() and d.name not in valid_uids and d.name != "71073b5766534ce5b3fcff66e6c010f5": # giu sample
            try:
                shutil.rmtree(d)
            except:
                pass
                
    # Lưu lại DB
    data["models"] = valid_models
    data["total_models"] = len(valid_models)
    data["note"] = "Removed models without glTF due to download limit / restrictions"
    
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        
    print(f"\nThống kê sau dọn dẹp:")
    print(f"✅ Models hơp lệ có glTF: {len(valid_models)}")
    print(f"🗑️ Models ko có glTF đã xóa: {missing_gltf_records}")
    print(f"🗑️ Thumbnails đã bị xóa: {deleted_thumbnails}")
    print(f"📁 Thư mục thumbnails còn lại: {len(list(THUMBNAILS_DIR.glob('*.jpg')))}")
    print(f"📁 Thư mục models còn lại: {len(list(MODELS_DIR.iterdir()))}")
    
if __name__ == "__main__":
    main()
