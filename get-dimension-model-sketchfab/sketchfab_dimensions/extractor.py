"""Download & extract geometry files — bỏ qua textures để tiết kiệm bandwidth."""

import os
import io
import zipfile
import tempfile
import shutil
import requests
from pathlib import Path
from typing import Optional

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, DownloadColumn


# Extensions chỉ chứa geometry — bỏ qua textures
GEOMETRY_EXTENSIONS = {".gltf", ".glb", ".bin"}
TEXTURE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".ktx2", ".ktx", ".webp", ".bmp", ".tga"}


class GeometryExtractor:
    """Download model từ Sketchfab và chỉ extract geometry files."""

    def __init__(self, temp_base: Optional[str] = None):
        self.temp_base = temp_base

    def download_and_extract(self, download_url: str, uid: str, console=None) -> Path:
        """Download zip và extract chỉ geometry files.
        
        Args:
            download_url: URL download từ Sketchfab Download API
            uid: Model UID (dùng làm tên folder)
            console: Rich console để hiển thị progress
            
        Returns:
            Path tới thư mục chứa geometry files đã extract.
        """
        # Tạo temp dir
        temp_dir = Path(tempfile.mkdtemp(prefix=f"skfb_{uid}_", dir=self.temp_base))

        try:
            # Download zip vào memory
            zip_data = self._download_zip(download_url, console)

            # Extract chỉ geometry files
            extracted_files = self._extract_geometry_only(zip_data, temp_dir)

            if not extracted_files:
                raise ExtractionError(
                    "Không tìm thấy file geometry (.gltf/.glb/.bin) trong archive. "
                    "Model có thể dùng format không được hỗ trợ."
                )

            return temp_dir

        except Exception:
            # Cleanup nếu lỗi
            self.cleanup(temp_dir)
            raise

    def _download_zip(self, url: str, console=None) -> bytes:
        """Download zip file với progress bar."""
        resp = requests.get(url, stream=True, timeout=120)
        resp.raise_for_status()

        total_size = int(resp.headers.get("content-length", 0))
        chunks = []

        if console and total_size > 0:
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Đang tải geometry..."),
                BarColumn(),
                DownloadColumn(),
                console=console,
            ) as progress:
                task = progress.add_task("download", total=total_size)
                for chunk in resp.iter_content(chunk_size=8192):
                    chunks.append(chunk)
                    progress.update(task, advance=len(chunk))
        else:
            for chunk in resp.iter_content(chunk_size=8192):
                chunks.append(chunk)

        return b"".join(chunks)

    def _extract_geometry_only(self, zip_data: bytes, dest: Path) -> list:
        """Extract chỉ geometry files từ zip, bỏ qua textures.
        
        Returns:
            List các file đã extract.
        """
        extracted = []

        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue

                ext = Path(info.filename).suffix.lower()

                # Chỉ extract geometry files
                if ext in GEOMETRY_EXTENSIONS:
                    # Flatten path — bỏ subfolder
                    filename = Path(info.filename).name
                    target = dest / filename

                    with zf.open(info) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                    extracted.append(target)

        return extracted

    @staticmethod
    def cleanup(temp_dir: Path):
        """Xóa temp directory."""
        if temp_dir and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    @staticmethod
    def get_archive_stats(zip_data: bytes) -> dict:
        """Phân tích nội dung archive — tính tỷ lệ geometry vs textures."""
        geometry_size = 0
        texture_size = 0
        other_size = 0

        with zipfile.ZipFile(io.BytesIO(zip_data)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                ext = Path(info.filename).suffix.lower()
                if ext in GEOMETRY_EXTENSIONS:
                    geometry_size += info.file_size
                elif ext in TEXTURE_EXTENSIONS:
                    texture_size += info.file_size
                else:
                    other_size += info.file_size

        total = geometry_size + texture_size + other_size
        return {
            "geometry_size": geometry_size,
            "texture_size": texture_size,
            "other_size": other_size,
            "total_size": total,
            "geometry_pct": (geometry_size / total * 100) if total > 0 else 0,
        }


class ExtractionError(Exception):
    """Lỗi trong quá trình extract geometry."""
    pass
