"""Sketchfab API client — Lấy thông tin model và link download."""

import requests
from typing import Optional


BASE_URL = "https://api.sketchfab.com/v3"


class SketchfabAPI:
    """Client để tương tác với Sketchfab Data API v3."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Token {api_key}",
        })

    def get_model_info(self, uid: str) -> dict:
        """Lấy metadata model (tên, author, license, etc.)."""
        url = f"{BASE_URL}/models/{uid}"
        resp = self.session.get(url, timeout=30)

        if resp.status_code == 404:
            raise ModelNotFoundError(f"Model '{uid}' không tồn tại trên Sketchfab.")
        if resp.status_code == 401:
            raise AuthenticationError("API key không hợp lệ. Kiểm tra lại SKETCHFAB_API_KEY.")
        resp.raise_for_status()

        data = resp.json()
        return {
            "uid": data.get("uid"),
            "name": data.get("name", "Không xác định"),
            "author": data.get("user", {}).get("displayName", "Không xác định"),
            "vertex_count": data.get("vertexCount", 0),
            "face_count": data.get("faceCount", 0),
            "is_downloadable": data.get("isDownloadable", False),
            "license": data.get("license", {}).get("label", "N/A") if data.get("license") else "N/A",
            "viewer_url": data.get("viewerUrl", ""),
        }

    def get_download_url(self, uid: str) -> str:
        """Lấy link download glTF từ Download API.
        
        Returns:
            URL để download file glTF (zip).
            
        Raises:
            DownloadNotAllowedError: Nếu model không cho phép download.
        """
        url = f"{BASE_URL}/models/{uid}/download"
        resp = self.session.get(url, timeout=30)

        if resp.status_code == 404:
            raise ModelNotFoundError(f"Model '{uid}' không tồn tại.")
        if resp.status_code == 401:
            raise AuthenticationError("API key không hợp lệ.")
        if resp.status_code == 403:
            raise DownloadNotAllowedError(
                f"Model '{uid}' không cho phép download. "
                "Chỉ model có license cho phép download mới lấy được kích thước."
            )
        resp.raise_for_status()

        data = resp.json()
        # Ưu tiên glTF, fallback sang các format khác
        gltf_data = data.get("gltf", {})
        if not gltf_data:
            raise DownloadNotAllowedError("Không có file glTF để download.")

        return gltf_data.get("url", "")

    def search_models(self, query: str, count: int = 10) -> list:
        """Tìm kiếm model trên Sketchfab."""
        url = f"{BASE_URL}/search"
        params = {
            "type": "models",
            "q": query,
            "downloadable": "true",
            "count": count,
        }
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()

        data = resp.json()
        results = []
        for item in data.get("results", []):
            results.append({
                "uid": item.get("uid"),
                "name": item.get("name"),
                "author": item.get("user", {}).get("displayName", ""),
                "vertex_count": item.get("vertexCount", 0),
                "viewer_url": item.get("viewerUrl", ""),
            })
        return results


# ─── Custom Exceptions ──────────────────────────────────────────────

class SketchfabError(Exception):
    """Base exception cho lỗi Sketchfab."""
    pass

class ModelNotFoundError(SketchfabError):
    """Model không tồn tại."""
    pass

class AuthenticationError(SketchfabError):
    """API key không hợp lệ."""
    pass

class DownloadNotAllowedError(SketchfabError):
    """Model không cho phép download."""
    pass
