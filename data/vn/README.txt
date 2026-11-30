Thư mục dữ liệu tuyển dụng Việt Nam (đã có sẵn đầy đủ)

- data.parquet          : file gốc 606.878 tin tuyển dụng Việt Nam 2022–2026 (~290 MB), 14 cột.
- it_jobs_full.csv      : 14.265 tin CNTT đã lọc sẵn từ data.parquet bằng đúng bộ luật is_it_posting() của app.
                          Theo năm: 2022: 2.380 · 2023: 2.141 · 2024: 2.008 · 2025: 4.385 · 2026: 3.351.
- it_jobs_full.meta.json: thống kê lần lọc (số tin gốc, số tin CNTT, theo năm, thời gian chạy).
- sample_it_jobs.csv    : mẫu 9.999 tin (mở nhanh khi máy yếu).

Cách dùng: mở app -> trang "Bộ dữ liệu phân tích" -> thẻ "Việt Nam – đầy đủ" -> bấm "Dùng dữ liệu Việt Nam (đầy đủ)".
Không cần bấm lọc nữa. Muốn lọc lại từ file gốc (ví dụ sau khi sửa bộ luật CNTT) thì bấm "Lọc lại từ file gốc"
hoặc chạy: python tools/prepare_vn_dataset.py

Lưu ý GitHub: data.parquet (~290 MB) vượt giới hạn 100 MB/file của GitHub nên vẫn nằm trong .gitignore;
it_jobs_full.csv (~34 MB) và file meta được đưa lên GitHub bình thường.
