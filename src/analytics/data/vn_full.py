"""Dữ liệu tuyển dụng Việt Nam ĐẦY ĐỦ: lọc tin CNTT từ file Parquet gốc (606.878 tin, ~290 MB).

Quy trình minh bạch, chạy một lần:
    data/vn/data.parquet (hoặc file .parquet bất kỳ trong data/vn/)
      → đọc theo từng lô 50.000 dòng (không nạp cả file vào RAM)
      → giữ tin CNTT bằng đúng bộ luật `is_it_posting(tiêu đề, ngành)` mà ứng dụng dùng ở mọi nơi
      → ghi data/vn/it_jobs_full.csv (UTF-8 BOM) + it_jobs_full.meta.json (số tin gốc, số tin CNTT, theo năm)
Không làm sạch ở bước này: làm sạch có kiểm soát ở trang Làm sạch tương tác / Thị trường tuyển dụng (VN).
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.analytics.config import ROOT_DIR
from src.analytics.domain.jobs import auto_map_columns, is_it_posting

VN_DIR = ROOT_DIR / "data" / "vn"
FULL_CSV = VN_DIR / "it_jobs_full.csv"
FULL_META = VN_DIR / "it_jobs_full.meta.json"
BATCH_ROWS = 50_000


def find_raw_parquet(folder: Path = VN_DIR) -> Path | None:
    """File Parquet gốc trong data/vn/ (ưu tiên data.parquet, rồi data_1.parquet, rồi file lớn nhất)."""
    if not folder.exists():
        return None
    files = sorted(folder.glob("*.parquet"))
    for name in ("data.parquet", "data_1.parquet"):
        if (folder / name).exists():
            return folder / name
    return max(files, key=lambda p: p.stat().st_size) if files else None


def read_meta(path: Path = FULL_META) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _iter_batches(src: Path, batch_rows: int):
    """Đọc Parquet theo lô bằng pyarrow (ít RAM); nếu không có pyarrow.iter_batches thì đọc cả file bằng pandas."""
    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None
    if pq is not None:
        pf = pq.ParquetFile(src)
        total = pf.metadata.num_rows
        for batch in pf.iter_batches(batch_size=batch_rows):
            yield batch.to_pandas(), total
        return
    df = pd.read_parquet(src)
    for start in range(0, len(df), batch_rows):
        yield df.iloc[start:start + batch_rows], len(df)


def build_it_subset(src: Path, out: Path = FULL_CSV, meta_path: Path | None = FULL_META,
                    batch_rows: int = BATCH_ROWS,
                    progress: Callable[[float, str], None] | None = None) -> dict:
    """Lọc tin CNTT từ Parquet gốc → CSV. Trả về thống kê (cũng được ghi ra meta_path)."""
    t0 = time.time()
    src, out = Path(src), Path(out)
    mapping, cache = None, {}
    n_total, parts, it_year = 0, [], {}
    for chunk, total in _iter_batches(src, batch_rows):
        if mapping is None:
            mapping = auto_map_columns(chunk)
            if not mapping.get("title"):
                raise ValueError("Không tìm thấy cột tiêu đề công việc trong file Parquet")
        tcol, icol = mapping["title"], mapping.get("industry")
        titles = chunk[tcol]
        inds = chunk[icol] if icol else pd.Series([None] * len(chunk), index=chunk.index)
        keys = list(zip(titles.astype("string").fillna("").tolist(), inds.astype("string").fillna("").tolist()))
        for k in set(keys) - cache.keys():
            cache[k] = is_it_posting(k[0] or None, k[1] or None)
        keep = chunk[[cache[k] for k in keys]]
        n_total += len(chunk)
        if not keep.empty:
            parts.append(keep)
        if progress:
            progress(min(n_total / max(total, 1), 1.0), f"Đã đọc {n_total:,} / {total:,} tin · giữ {sum(map(len, parts)):,} tin CNTT")
    it = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    tcol_time = mapping.get("time") if mapping else None
    if tcol_time and tcol_time in it:
        years = pd.to_numeric(it[tcol_time], errors="coerce")
        if years.isna().all():
            years = pd.to_datetime(it[tcol_time], errors="coerce").dt.year
        it_year = {str(int(y)): int(n) for y, n in years.dropna().astype(int).value_counts().sort_index().items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    it.to_csv(out, index=False, encoding="utf-8-sig")
    meta = {"source": src.name, "n_total": int(n_total), "n_it": int(len(it)), "it_by_year": it_year,
            "columns": list(it.columns), "title_col": mapping.get("title") if mapping else None,
            "industry_col": mapping.get("industry") if mapping else None,
            "seconds": round(time.time() - t0, 1), "created": time.strftime("%Y-%m-%d %H:%M")}
    if meta_path:
        Path(meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
