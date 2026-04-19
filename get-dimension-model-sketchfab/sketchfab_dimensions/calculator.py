"""Bounding box calculator — Dùng trimesh để tính kích thước model 3D."""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh


def calculate_dimensions(geometry_path: Path) -> dict:
    """Load geometry từ file và tính Axis-Aligned Bounding Box.
    
    Args:
        geometry_path: Path tới thư mục chứa geometry files (.gltf/.glb/.bin)
        
    Returns:
        Dict chứa thông tin kích thước:
        - width (X), height (Y), depth (Z)
        - diagonal: đường chéo bounding box
        - bounds_min, bounds_max: tọa độ min/max
        - center: tâm bounding box
        - volume: thể tích bounding box
        - vertex_count, face_count: số vertices/faces
    """
    # Tìm file geometry chính
    main_file = _find_main_geometry_file(geometry_path)
    if not main_file:
        raise DimensionError("Không tìm thấy file geometry hợp lệ (.glb/.gltf).")

    try:
        scene_or_mesh = trimesh.load(
            str(main_file),
            force=None,  # Để trimesh tự quyết định Scene hay Mesh
        )
    except Exception as e:
        raise DimensionError(f"Không thể load geometry: {e}")

    # Xử lý Scene (chứa nhiều mesh) hoặc single Mesh
    if isinstance(scene_or_mesh, trimesh.Scene):
        mesh = _combine_scene_meshes(scene_or_mesh)
    elif isinstance(scene_or_mesh, trimesh.Trimesh):
        mesh = scene_or_mesh
    else:
        raise DimensionError(
            f"Trimesh trả về type không hỗ trợ: {type(scene_or_mesh).__name__}"
        )

    if mesh is None or len(mesh.vertices) == 0:
        raise DimensionError("Model không có geometry (0 vertices).")

    # Tính AABB
    bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    bounds_min = bounds[0]
    bounds_max = bounds[1]
    dimensions = bounds_max - bounds_min

    width = float(dimensions[0])
    height = float(dimensions[1])
    depth = float(dimensions[2])
    diagonal = float(math.sqrt(width**2 + height**2 + depth**2))

    center = mesh.centroid
    volume = float(width * height * depth)

    return {
        "width": width,
        "height": height,
        "depth": depth,
        "diagonal": diagonal,
        "bounds_min": [float(v) for v in bounds_min],
        "bounds_max": [float(v) for v in bounds_max],
        "center": [float(v) for v in center],
        "volume": volume,
        "vertex_count": len(mesh.vertices),
        "face_count": len(mesh.faces) if hasattr(mesh, "faces") else 0,
    }


def _find_main_geometry_file(geometry_path: Path) -> Optional[Path]:
    """Tìm file geometry chính — ưu tiên .glb > .gltf."""
    # Ưu tiên .glb (binary, self-contained)
    glb_files = list(geometry_path.glob("*.glb"))
    if glb_files:
        return glb_files[0]

    # Fallback sang .gltf
    gltf_files = list(geometry_path.glob("*.gltf"))
    if gltf_files:
        return gltf_files[0]

    return None


def _combine_scene_meshes(scene: trimesh.Scene) -> Optional[trimesh.Trimesh]:
    """Gộp tất cả geometry trong Scene thành một Trimesh duy nhất."""
    meshes = []
    
    for name, geom in scene.geometry.items():
        if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
            # Áp dụng transform của node trong scene graph
            try:
                transform = scene.graph.get(name)[0] if name in scene.graph else None
                if transform is not None:
                    geom = geom.apply_transform(transform)
            except Exception:
                pass  # Bỏ qua nếu không lấy được transform
            meshes.append(geom)

    if not meshes:
        return None

    if len(meshes) == 1:
        return meshes[0]

    return trimesh.util.concatenate(meshes)


class DimensionError(Exception):
    """Lỗi khi tính kích thước model."""
    pass
