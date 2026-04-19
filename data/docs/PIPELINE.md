# Room Search Pipeline — Tài liệu kỹ thuật

---

## 1. Bài toán lớn

> **Cho mô tả một căn phòng (gồm nhiều đồ nội thất, mỗi đồ có nhiều biến thể), tìm danh sách mô hình 3D phù hợp nhất cho từng biến thể.**

### Tại sao bài toán này khó?

| Thách thức | Mô tả |
|---|---|
| **Freeform tags** | Tag người dùng nhập (`"oak"`, `"modern"`) không nằm trong database — cần ánh xạ sang canonical tags |
| **Multi-variant** | Mỗi loại đồ có nhiều biến thể → mỗi variant cần pipeline search riêng |
| **Multi-signal** | Kết quả cần kết hợp cả **tag matching** (semantic) lẫn **visual similarity** (CLIP) |
| **Performance** | Nếu search tuần tự từng variant → I/O lặp lại nhiều lần → chậm |

### Cách giải quyết: Phân tách thành 4 bài toán con

```
Bài toán lớn: "Tìm mô hình 3D cho mỗi variant"
│
├── Bài toán 1: VALIDATE — Kiểm tra input hợp lệ
│
├── Bài toán 2: PREPARE — Thu thập dữ liệu (batch I/O một lần)
│   ├── 2a: Lọc mô hình theo loại (type filter)
│   ├── 2b: Ánh xạ raw tags → canonical tags → model_ids
│   ├── 2c: Tải trước vectors ảnh (CLIP prefetch)
│   └── 2d: Embed mô tả bằng CLIP text
│
├── Bài toán 3: RESOLVE — Tính toán kết quả (zero I/O, per variant)
│   ├── 3a: Progressive intersection (thu hẹp dần)
│   ├── 3b: Image search (cosine similarity)
│   ├── 3c: Merge kết quả
│   └── 3d: Re-rank theo mô tả
│
└── Bài toán 4: ENRICH — Bổ sung metadata từ SQLite
```

---

## 2. Pipeline tổng quan

![Pipeline tổng quan — các phase và node chính](file:///C:/Users/Admin/.gemini/antigravity/brain/f6ea66a5-e1ed-4fd0-8d80-5eaa67c9bb06/pipeline_overview_1776591280174.png)

```mermaid
flowchart TD
    INPUT["📥 JSON INPUT"] --> VALIDATE["① VALIDATE\nParse & check schema"]
    VALIDATE --> PREPARE

    subgraph PREPARE["② PHASE 1: PREPARE — Batch I/O"]
        direction LR
        TF["Type Filter"] 
        TM["Tag Match"]
        CP["CLIP Prefetch"]
        DE["Desc Embed"]
    end

    PREPARE -->|"RequestContext\n(cached in-memory)"| RESOLVE

    subgraph RESOLVE["③ PHASE 2: RESOLVE — Zero I/O, per variant"]
        direction LR
        PI["Progressive\nIntersection"]
        IS["Image\nSearch"]
        MG["Merge"]
        RR["Re-rank"]
    end

    RESOLVE --> ENRICH["④ ENRICH\nBatch SQLite metadata"]
    ENRICH --> OUTPUT["📤 JSON OUTPUT"]

    REDIS[("🗄️ Redis Cache")] -.->|"cache hit"| TF
    REDIS -.->|"cache hit"| TM
```

---

## 3. Input / Output

### Input

```json
{
  "room_description": "Modern minimalist living room",
  "items": [
    {
      "type": "table",
      "variants": [
        {
          "description": "A large rectangular wooden dining table",
          "tags": [
            { "name": "wood", "description": "Made from natural wood material" },
            { "name": "modern", "description": "Clean contemporary design style" }
          ],
          "quantity": 1
        }
      ]
    }
  ]
}
```

| Trường | Kiểu | Bắt buộc | Mô tả |
|---|---|---|---|
| `room_description` | string | Không | Mô tả chung về căn phòng |
| `items[].type` | string | **Có** | Loại đồ: `table`, `chair`, `lamp`... |
| `items[].variants[].description` | string | **Có** | Mô tả chi tiết cho biến thể |
| `items[].variants[].tags[]` | array | **Có** | Danh sách raw tags (freeform) |
| `tags[].name` | string | **Có** | Tên tag tự do |
| `tags[].description` | string | **Có** | Mô tả ý nghĩa — giúp map chính xác hơn |
| `variants[].quantity` | int | Không | Số lượng cần (default: 1) |

### Output

```json
{
  "room_description": "Modern minimalist living room",
  "results": [
    {
      "type": "table",
      "description": "A large rectangular wooden dining table",
      "quantity": 1,
      "tags_input": ["wood", "modern"],
      "matched_tags": [
        { "tag_id": 42, "tag_name": "wood", "facet": "Material", "score": 0.90 }
      ],
      "stats": { "tag_results": 25, "image_results": 20, "merged": 35 },
      "models": [
        {
          "model_id": 242,
          "uid": "abc123",
          "name": "MODEL WOOD TABLE",
          "thumbnail_path": "thumbnails/abc123.jpg",
          "viewer_url": "https://sketchfab.com/3d-models/abc123",
          "score": 0.2359,
          "tags": { "Material": ["wood"], "Style": ["interior", "minimalist"] }
        }
      ]
    }
  ]
}
```

---

## 4. Chi tiết từng bài toán con (Node)

---

### Node ① — VALIDATE

| | |
|---|---|
| **Bài toán** | JSON input có thể sai cấu trúc, thiếu trường, hoặc không parse được |
| **Cách giải** | Parse JSON → kiểm tra `items` tồn tại → mỗi item phải có `type` + `variants` → mỗi variant phải có `description` + `tags` |
| **Input** | Raw JSON string |
| **Output** | Parsed dict (hoặc raise `ValueError`) |

Đây là bước đơn giản — chỉ validation logic, không có sub-pipeline.

---

### Node ② — PHASE 1: PREPARE

> **Bài toán:** Thu thập TẤT CẢ dữ liệu cần thiết **một lần** cho toàn bộ request, để Phase 2 không cần I/O.

Đây là phase phức tạp nhất — gồm 4 sub-node song song.

---

#### Node 2a — Type Filter

| | |
|---|---|
| **Bài toán** | Từ tên loại đồ (`"table"`) → lấy tất cả model_ids thuộc loại đó trong DB |
| **Khó khăn** | Tên type freeform, không khớp chính xác với tag trong DB (VD: user nhập `"table"` nhưng DB có `"dining_table"`, `"coffee_table"`) |
| **Cách giải** | Embed tên type → vector search trong Qdrant (facet=object_type) → lấy canonical tags gần nhất → SQL query model_ids |

**Sub-pipeline:**

![Type Filter sub-pipeline](file:///C:/Users/Admin/.gemini/antigravity/brain/f6ea66a5-e1ed-4fd0-8d80-5eaa67c9bb06/type_filter_subpipeline_1776591354016.png)

```mermaid
flowchart LR
    A["type = 'table'"] -->|embed| B["E5-large\nEncoder"]
    B -->|vector| C["Qdrant\ntag_embeddings\nfacet=object_type\ntop_k=5"]
    C -->|"tag_ids\ndining_table(0.92)\ntable(0.89)"| D["SQLite\nmodel_tags\nWHERE tag_id IN (...)"]
    D --> E["Set of 51\nmodel_ids"]
    
    R[("Redis\ntype:{name}")] -.->|"cache"| D
```

| Bước | I/O | Chi tiết |
|---|---|---|
| Embed type name | GPU | `"query: table"` → E5-large → vector 1024d |
| Qdrant search | Disk | Filter `facet=object_type`, return top 5 canonical tags |
| SQL lookup | Disk | `model_tags WHERE tag_id IN (...)` → set of model_ids |
| Redis cache | Network | Key: `type:{name}`, TTL: 1 hour |

---

#### Node 2b — Tag Match (Raw → Canonical)

| | |
|---|---|
| **Bài toán** | Raw tag (`"wood"`, `"modern"`) không nằm trong DB — cần tìm canonical tag gần nhất |
| **Khó khăn** | Cùng ý nghĩa nhưng khác từ (VD: `"wood"` ↔ `"wooden"` ↔ `"timber"`). Chỉ dùng tên tag thì thiếu context |
| **Cách giải** | Embed `"name: description"` (tận dụng mô tả để tăng accuracy) → search Qdrant → filter score → SQL |

**Sub-pipeline:**

![Tag Match sub-pipeline](file:///C:/Users/Admin/.gemini/antigravity/brain/f6ea66a5-e1ed-4fd0-8d80-5eaa67c9bb06/tag_match_subpipeline_1776591295734.png)

```mermaid
flowchart LR
    A["Raw Tag\nname='wood'\ndesc='Made from wood'"] -->|concat| B["'query: wood:\nMade from wood'"]
    B -->|embed| C["E5-large\nEncoder"]
    C -->|vector| D["Qdrant\ntag_embeddings\nall facets\ntop_k=3"]
    D -->|"candidates"| E{"Score\n≥ 0.5?"}
    E -->|yes| F["SQLite\nmodel_tags"]
    F --> G["model_ids\n+\nmatched_tags"]
    
    R[("Redis\nrawtag:{hash}")] -.->|"cache"| G
```

| Bước | Chi tiết |
|---|---|
| Concat | `"query: {tag_name}: {tag_description}"` — format E5-large yêu cầu |
| Embed | E5-large encoder → vector 1024d |
| Qdrant search | Search **tất cả facets** (Material, Style, Color...), top_k=3 |
| Score filter | Chỉ giữ canonical tags có similarity ≥ 0.5 |
| SQL lookup | `model_tags WHERE tag_id IN (...)` → set of model_ids |
| Output | `{model_ids: set(), matches: [{tag_name, facet, score}]}` |

**Ví dụ cụ thể:**

```
Input:  name="wood", description="Made from natural wood material"
Embed:  "query: wood: Made from natural wood material"
Qdrant: → wood (Material, 0.92), wooden (Material, 0.88), natural (Material, 0.72)
Filter: → tất cả đều ≥ 0.5, giữ lại
SQL:    → tag_id(wood)=42 → 40 models, tag_id(wooden)=43 → 35 models
Output: model_ids = {40 ∪ 35} = 55 unique models
```

---

#### Node 2c — CLIP Vector Prefetch

| | |
|---|---|
| **Bài toán** | Phase 2 cần so sánh cosine giữa mô tả text và ảnh thumbnail — cần vectors ảnh |
| **Cách giải** | Gom TẤT CẢ model_ids từ type_cache + tag_cache → batch query Qdrant collection `model_images` |
| **Input** | `all_candidate_ids = ∪(type_cache.values()) ∪ ∪(tag_cache.values())` |
| **Output** | `clip_vectors = {model_id → np.array(1024)}` — dictionary in-memory |

Đây là bước "load trước" — đảm bảo Phase 2 không cần query Qdrant nữa.

---

#### Node 2d — Description Embedding

| | |
|---|---|
| **Bài toán** | Cần vector representation cho mô tả mỗi variant để so sánh với ảnh |
| **Cách giải** | CLIP text encoder (ViT-H-14) — cùng embedding space với ảnh thumbnail |
| **Input** | Unique descriptions: `{"A large rectangular...", "A comfortable..."}` |
| **Output** | `desc_vectors = {description → np.array(1024)}` |

> **Tại sao dùng CLIP chứ không phải E5?** Vì cần cross-modal comparison: text ↔ image. E5 chỉ so sánh text ↔ text.

---

### Node ③ — PHASE 2: RESOLVE

> **Bài toán:** Cho mỗi variant, tính toán kết quả từ dữ liệu đã cache. **Không có I/O** → latency ~0ms.

```mermaid
flowchart LR
    CTX["RequestContext\n(cached)"] --> PI["Progressive\nIntersection"]
    CTX --> IS["Cosine\nImage Search"]
    PI -->|"tag_results"| MG["Union\nMerge"]
    IS -->|"image_results"| MG
    MG -->|"merged_candidates"| RR["Cosine\nRe-rank\ntop max_results"]
    RR --> OUT["Ranked models\n[{model_id, score}]"]
```

---

#### Node 3a — Progressive Intersection

| | |
|---|---|
| **Bài toán** | Từ `type_models` (VD: 51 bàn) + nhiều tag_sets → thu hẹp dần để lấy models khớp nhiều tags nhất, nhưng đảm bảo luôn có ≥ N kết quả |
| **Khó khăn** | Intersect tất cả tags có thể ra 0 kết quả. Intersect ít tags lại quá nhiều kết quả |
| **Cách giải** | Intersect lần lượt, dừng khi ≤ N, trả về iteration trước |

**Sub-pipeline:**

![Progressive Intersection algorithm](file:///C:/Users/Admin/.gemini/antigravity/brain/f6ea66a5-e1ed-4fd0-8d80-5eaa67c9bb06/progressive_intersection_1776591309702.png)

```mermaid
flowchart TD
    START["type_models (51) + tag_sets [S0, S1, S2] + N=10"]
    START --> I0["Iter 0: type_models ∩ S0 = R0"]
    I0 --> C0{"|R0| ≤ N?"}
    C0 -->|"Không (R0=25)"| I1["Iter 1: R0 ∩ S1 = R1"]
    C0 -->|"Có"| RET0["Return R0"]
    I1 --> C1{"|R1| ≤ N?"}
    C1 -->|"Có (R1=8)"| RET1["Return R0 ✅\n(iteration trước, > N)"]
    C1 -->|"Không"| I2["Iter 2: R1 ∩ S2 = R2"]
    I2 --> C2{"|R2| ≤ N?"}
    C2 -->|"Có"| RET2["Return R1"]
    C2 -->|"Không"| RET3["Return R2\n(tightest, hết tags)"]

    style RET1 fill:#4CAF50,color:#fff
```

**3 quy tắc:**

| Quy tắc | Điều kiện | Kết quả |
|---|---|---|
| **Early return** | Iteration đầu tiên đã ≤ N | Trả về ngay (dù < N) |
| **Tight return** | Tất cả iterations đều > N | Trả về iteration cuối (tight nhất) |
| **Fallback** | Giữa chừng ≤ N | Trả về iteration **trước đó** (> N) |

---

#### Node 3b — Image Search (In-Memory Cosine)

| | |
|---|---|
| **Bài toán** | Tìm models có ảnh thumbnail giống với mô tả text |
| **Cách giải** | `cosine(desc_vector, clip_vector)` cho mỗi model trong `type_models`, filter ≥ 0.15, lấy top K |
| **Input** | `desc_vector` (from 2d), `clip_vectors` (from 2c), `type_models` (from 2a) |
| **Output** | `image_results = [model_ids]` sorted by score |

> **Tại sao min_score = 0.15?** CLIP text→image cosine thường nằm trong khoảng 0.15–0.35 (khác với text→text ở 0.5–0.95). Mặc định 0.3 sẽ loại quá nhiều kết quả.

---

#### Node 3c — Merge

| | |
|---|---|
| **Bài toán** | Kết hợp kết quả từ 2 nguồn khác nhau (tag-based vs image-based) |
| **Cách giải** | **Union** (`∪`) — không phải intersection — để tăng recall |
| **Công thức** | `merged = tag_results ∪ image_results` |

---

#### Node 3d — Cosine Re-rank

| | |
|---|---|
| **Bài toán** | Merged set có thể lớn và chưa được sắp xếp → cần ranking thống nhất |
| **Cách giải** | Tính `cosine(desc_vector, clip_vector)` cho mỗi model → sort giảm dần → lấy top `max_results` |
| **Output** | `[{model_id, score}]` — sorted descending |

---

### Node ④ — ENRICH

| | |
|---|---|
| **Bài toán** | Kết quả từ Phase 2 chỉ có `model_id + score` — UI cần tên, ảnh, link, tags |
| **Cách giải** | Batch SQL query tất cả model_ids → lấy metadata từ SQLite |
| **Input** | Tất cả model_ids từ tất cả variants |
| **Output** | Enriched JSON với `name, thumbnail_path, viewer_url, tags grouped by facet` |

```sql
-- Batch fetch metadata
SELECT id, uid, name, thumbnail_path, viewer_url FROM models WHERE id IN (?,?,...);

-- Batch fetch tags grouped by facet
SELECT mt.model_id, f.name AS facet, t.name AS tag
FROM model_tags mt
JOIN tags t ON mt.tag_id = t.id
JOIN facets f ON t.facet_id = f.id
WHERE mt.model_id IN (?,?,...);
```

---

## 5. Cấu hình (SearchConfig)

Tất cả tham số nằm trong `SearchConfig` dataclass — thay đổi hành vi mà **không cần sửa code**.

| Tham số | Default | Ảnh hưởng |
|---|---|---|
| `intersection_threshold_n` | `10` | Ngưỡng dừng progressive intersection |
| `tag_match_top_k` | `3` | Số canonical tags cho mỗi raw tag |
| `tag_match_min_score` | `0.5` | Score tối thiểu canonical tag |
| `image_search_top_k` | `20` | Số model từ CLIP image search |
| `image_search_min_score` | `0.15` | Score tối thiểu CLIP |
| `max_results_per_variant` | `15` | Số model tối đa trả về |
| `type_match_top_k` | `5` | Số object_type tags |
| `redis_enabled` | `False` | Bật/tắt Redis |
| `redis_ttl_type` | `3600` | TTL cache type (giây) |
| `redis_ttl_tag_models` | `3600` | TTL cache tag (giây) |

---

## 6. Hiệu năng

| Metric | Cold (no cache) | Warm (Redis hit) |
|---|---|---|
| Phase 1 (2 types + 3 tags) | ~1.5s | ~0.1s |
| Phase 2 (per variant) | ~0ms | ~0ms |
| Enrich (batch SQL) | ~10ms | ~10ms |
| **Total (2 variants)** | **~1.5s** | **~0.1s** |

> Model loading (lần đầu): E5-large ~9s, CLIP ViT-H-14 ~8s. Chỉ load 1 lần, reuse cho tất cả requests.

---

## 7. Công nghệ

| Component | Technology | Vai trò |
|---|---|---|
| Text Embedding | `intfloat/multilingual-e5-large` | Embed types, tags, descriptions (text↔text) |
| Image Embedding | `open_clip` ViT-H-14 | Embed descriptions ↔ thumbnails (text↔image) |
| Vector Search | Qdrant (local) | Lưu và search embedding vectors |
| Database | SQLite | Lưu models, tags, facets, model_tags |
| Cache | Redis (optional) | Cache type/tag lookup results |
| UI | Streamlit | Hiển thị kết quả + thumbnail grid |

---

## 8. Cấu trúc file

```
data/
├── ui/
│   ├── room_search.py     ← Pipeline chính (SearchConfig, prepare, resolve, search_room)  
│   └── app.py             ← Streamlit UI (3 tabs: Text, Image, Room Search)
├── db/
│   ├── furniture.db       ← SQLite: models, tags, facets, model_tags
│   └── qdrant_storage/    ← Qdrant: tag_embeddings, model_images
├── thumbnails/            ← Ảnh thumbnail mô hình 3D
└── docs/
    └── PIPELINE.md        ← Tài liệu này
```
