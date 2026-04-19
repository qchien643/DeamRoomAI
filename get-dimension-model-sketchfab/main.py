"""
╔══════════════════════════════════════════════════════════════╗
║   Sketchfab Model Dimension Tool                            ║
║   Lấy kích thước mô hình 3D từ Sketchfab                   ║
║   mà không cần tải toàn bộ model (chỉ tải geometry)        ║
╚══════════════════════════════════════════════════════════════╝

Usage:
    python main.py <URL_hoặc_UID>
    python main.py <URL_1> <URL_2> ...
    python main.py --search "car model"

Examples:
    python main.py https://sketchfab.com/3d-models/robot-abc123def456
    python main.py abc123def456789
    python main.py --search "chair" --count 5
"""

import os
import re
import sys
import argparse
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from sketchfab_dimensions.api import (
    SketchfabAPI,
    SketchfabError,
    ModelNotFoundError,
    AuthenticationError,
    DownloadNotAllowedError,
)
from sketchfab_dimensions.extractor import GeometryExtractor, ExtractionError
from sketchfab_dimensions.calculator import calculate_dimensions, DimensionError


# Load .env
load_dotenv(Path(__file__).parent / ".env")

console = Console()


# ─── Utility ─────────────────────────────────────────────────────

def extract_uid_from_url(url_or_uid: str) -> str:
    """Trích xuất Model UID từ URL Sketchfab hoặc trả về UID trực tiếp."""
    # Pattern: https://sketchfab.com/3d-models/model-name-<uid>
    match = re.search(r"([a-f0-9]{32})$", url_or_uid.strip().rstrip("/"))
    if match:
        return match.group(1)

    # Pattern: URL có dạng khác
    match = re.search(r"models/([a-f0-9]{32})", url_or_uid)
    if match:
        return match.group(1)

    # Có thể là UID trực tiếp
    clean = url_or_uid.strip()
    if re.match(r"^[a-f0-9]{32}$", clean):
        return clean

    raise ValueError(
        f"Không thể trích xuất UID từ: '{url_or_uid}'\n"
        "Vui lòng nhập URL Sketchfab hoặc UID 32 ký tự."
    )


def format_size(size_bytes: int) -> str:
    """Format bytes thành KB/MB."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def format_number(num: float, decimals: int = 4) -> str:
    """Format số với precision phù hợp."""
    if abs(num) >= 100:
        return f"{num:.2f}"
    elif abs(num) >= 1:
        return f"{num:.{decimals}f}"
    else:
        return f"{num:.6f}"


# ─── Core Logic ──────────────────────────────────────────────────

def get_model_dimensions(api: SketchfabAPI, uid: str) -> dict:
    """Pipeline chính: API → Download → Extract → Calculate.
    
    Returns:
        Dict với info model và dimensions.
    """
    # 1. Lấy model info
    console.print(f"\n[bold cyan]📦 Đang lấy thông tin model...[/]")
    model_info = api.get_model_info(uid)

    console.print(f"   Model: [bold]{model_info['name']}[/]")
    console.print(f"   Author: {model_info['author']}")
    console.print(f"   Vertices: {model_info['vertex_count']:,}  |  Faces: {model_info['face_count']:,}")

    if not model_info["is_downloadable"]:
        raise DownloadNotAllowedError(
            f"Model '{model_info['name']}' không cho phép download.\n"
            "Tool cần quyền download để lấy geometry và tính kích thước."
        )

    # 2. Lấy download URL
    console.print(f"[bold cyan]🔗 Đang lấy link download...[/]")
    download_url = api.get_download_url(uid)

    # 3. Download & extract geometry only
    console.print(f"[bold cyan]⬇️  Đang tải geometry (bỏ qua textures)...[/]")
    extractor = GeometryExtractor()
    geometry_path = extractor.download_and_extract(download_url, uid, console)

    try:
        # 4. Tính dimensions
        console.print(f"[bold cyan]📐 Đang tính kích thước...[/]")
        dims = calculate_dimensions(geometry_path)
        dims["model_info"] = model_info
        return dims
    finally:
        # Cleanup temp files
        extractor.cleanup(geometry_path)


def display_dimensions(dims: dict):
    """Hiển thị kích thước model bằng Rich table."""
    model = dims.get("model_info", {})

    # Header
    console.print()
    header = Text()
    header.append("🎨 ", style="bold")
    header.append(model.get("name", "Unknown"), style="bold magenta")
    header.append(f"  by {model.get('author', '?')}", style="dim")

    console.print(Panel(header, border_style="bright_cyan", padding=(0, 2)))

    # Dimensions Table
    table = Table(
        title="📐 Kích Thước Model (Bounding Box)",
        box=box.ROUNDED,
        border_style="cyan",
        title_style="bold white",
        show_header=True,
        header_style="bold bright_cyan",
    )

    table.add_column("Thuộc tính", style="bold white", min_width=14)
    table.add_column("Giá trị", style="bold green", justify="right", min_width=16)
    table.add_column("Đơn vị", style="dim", min_width=8)

    table.add_row("Width  (X)", format_number(dims["width"]), "units")
    table.add_row("Height (Y)", format_number(dims["height"]), "units")
    table.add_row("Depth  (Z)", format_number(dims["depth"]), "units")
    table.add_row("─" * 14, "─" * 16, "─" * 8)
    table.add_row("Diagonal", format_number(dims["diagonal"]), "units")
    table.add_row("Volume", format_number(dims["volume"]), "units³")

    console.print(table)

    # Bounds detail
    detail_table = Table(
        title="📍 Chi Tiết Bounds",
        box=box.SIMPLE_HEAVY,
        border_style="dim cyan",
        title_style="bold white",
        show_header=True,
        header_style="bold cyan",
    )

    detail_table.add_column("", style="bold", min_width=10)
    detail_table.add_column("X", justify="right", style="yellow")
    detail_table.add_column("Y", justify="right", style="yellow")
    detail_table.add_column("Z", justify="right", style="yellow")

    bmin = dims["bounds_min"]
    bmax = dims["bounds_max"]
    center = dims["center"]

    detail_table.add_row(
        "Min", format_number(bmin[0]), format_number(bmin[1]), format_number(bmin[2])
    )
    detail_table.add_row(
        "Max", format_number(bmax[0]), format_number(bmax[1]), format_number(bmax[2])
    )
    detail_table.add_row(
        "Center", format_number(center[0]), format_number(center[1]), format_number(center[2])
    )

    console.print(detail_table)

    # Geometry stats
    console.print(
        f"   [dim]Geometry: {dims['vertex_count']:,} vertices  |  "
        f"{dims['face_count']:,} faces[/]\n"
    )


def display_search_results(results: list):
    """Hiển thị kết quả tìm kiếm."""
    table = Table(
        title="🔍 Kết Quả Tìm Kiếm (Downloadable)",
        box=box.ROUNDED,
        border_style="cyan",
        title_style="bold white",
    )

    table.add_column("#", style="dim", width=3)
    table.add_column("Tên Model", style="bold white", max_width=40)
    table.add_column("Author", style="cyan", max_width=20)
    table.add_column("Vertices", justify="right", style="green")
    table.add_column("UID", style="dim yellow", max_width=34)

    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            r["name"][:40],
            r["author"][:20],
            f"{r['vertex_count']:,}",
            r["uid"],
        )

    console.print(table)
    console.print(
        "[dim]Dùng UID để lấy kích thước: python main.py <UID>[/]\n"
    )


# ─── CLI ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Lấy kích thước mô hình 3D từ Sketchfab (không cần tải hết model)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  python main.py https://sketchfab.com/3d-models/robot-abc123def456
  python main.py abc123def456789abcdef0123456789ab
  python main.py --search "car model" --count 5
        """,
    )

    parser.add_argument(
        "models",
        nargs="*",
        help="URL Sketchfab hoặc Model UID (có thể nhập nhiều cái)",
    )
    parser.add_argument(
        "--search", "-s",
        help="Tìm kiếm model downloadable trên Sketchfab",
    )
    parser.add_argument(
        "--count", "-c",
        type=int,
        default=10,
        help="Số kết quả tìm kiếm (mặc định: 10)",
    )

    args = parser.parse_args()

    # Banner
    console.print(
        Panel(
            "[bold bright_cyan]Sketchfab Model Dimension Tool[/]\n"
            "[dim]Lấy kích thước 3D model — chỉ tải geometry, bỏ qua textures[/]",
            border_style="bright_cyan",
            padding=(1, 4),
        )
    )

    # Check API key
    api_key = os.getenv("SKETCHFAB_API_KEY")
    if not api_key:
        console.print(
            "[bold red]❌ Thiếu API key![/]\n"
            "Tạo file .env với nội dung: SKETCHFAB_API_KEY=your_key_here",
            style="red",
        )
        sys.exit(1)

    api = SketchfabAPI(api_key)

    # Search mode
    if args.search:
        try:
            results = api.search_models(args.search, count=args.count)
            if not results:
                console.print(f"[yellow]Không tìm thấy model nào cho '{args.search}'[/]")
            else:
                display_search_results(results)
        except SketchfabError as e:
            console.print(f"[bold red]❌ Lỗi: {e}[/]")
            sys.exit(1)
        return

    # Dimension mode
    if not args.models:
        parser.print_help()
        console.print(
            "\n[yellow]💡 Nhập URL hoặc UID model Sketchfab, hoặc dùng --search để tìm kiếm.[/]"
        )
        sys.exit(0)

    success_count = 0
    for url_or_uid in args.models:
        try:
            uid = extract_uid_from_url(url_or_uid)
            dims = get_model_dimensions(api, uid)
            display_dimensions(dims)
            success_count += 1

        except ValueError as e:
            console.print(f"[bold red]❌ {e}[/]")
        except DownloadNotAllowedError as e:
            console.print(f"[bold yellow]⚠️  {e}[/]")
        except (ModelNotFoundError, AuthenticationError) as e:
            console.print(f"[bold red]❌ {e}[/]")
        except (ExtractionError, DimensionError) as e:
            console.print(f"[bold red]❌ {e}[/]")
        except Exception as e:
            console.print(f"[bold red]❌ Lỗi không xác định: {e}[/]")

    if len(args.models) > 1:
        console.print(
            f"\n[bold]Hoàn tất: {success_count}/{len(args.models)} model thành công.[/]"
        )


if __name__ == "__main__":
    main()
