-- =====================================================================
--  CƠ SỞ DỮ LIỆU SQLite CỦA HỆ THỐNG ITJobTrend (Nhóm 10 - CĐTN2)
--  File CSDL khi chạy ứng dụng: storage/app.db
--  Lược đồ lấy NGUYÊN VĂN từ hằng SCHEMA trong src/analytics/db/database.py
--  (ứng dụng tự chạy CREATE TABLE IF NOT EXISTS mỗi lần mở kết nối).
--  Tương ứng Hình 4.4 trong báo cáo.
--
--  Chạy thử:   sqlite3 app_mau.db < itjobtrend_database.sql
--  Gồm 4 bảng:
--    1. datasets          - các bộ dữ liệu đã nạp        (ghi bởi register_dataset())
--    2. activity_log      - nhật ký thao tác người dùng   (ghi bởi log_activity())
--    3. training_history  - lịch sử huấn luyện mô hình ML (ghi bởi log_training())
--    4. error_log         - nhật ký lỗi, bảng độc lập     (ghi bởi log_error())
--
--  Quan hệ: datasets (1) --- (n) activity_log      qua dataset_id
--           datasets (1) --- (n) training_history  qua dataset_id
--  Ghi chú: đây là KHÓA NGOẠI LOGIC (FK* trong Hình 4.4). Code không khai báo
--  REFERENCES vì nhật ký phải ghi được cả khi chưa nạp dataset (dataset_id = NULL),
--  và lỗi CSDL không được làm sập ứng dụng.
-- =====================================================================

-- 1. Bộ dữ liệu đã nạp vào hệ thống
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id  TEXT PRIMARY KEY,   -- mã băm (fingerprint) từ nội dung + tên file, 16 ký tự hex
    name        TEXT,               -- tên file / tên bộ dữ liệu
    n_rows      INTEGER,            -- số dòng
    n_cols      INTEGER,            -- số cột
    size_bytes  INTEGER,            -- dung lượng (byte)
    encoding    TEXT,               -- bảng mã phát hiện được (utf-8, utf-8-sig, cp1258...)
    delimiter   TEXT,               -- dấu phân cách CSV
    uploaded_at TEXT                -- thời điểm nạp (YYYY-MM-DD HH:MM:SS)
);

-- 2. Nhật ký hoạt động: mỗi thao tác (nạp dữ liệu, làm sạch, trích kỹ năng, huấn luyện, báo cáo...)
CREATE TABLE IF NOT EXISTS activity_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT,                -- thời điểm
    dataset_id TEXT,                -- FK logic -> datasets.dataset_id (có thể NULL)
    module     TEXT,                -- upload | cleaning | jobs | ml | mining | anomaly | report ...
    action     TEXT,                -- tên thao tác
    detail     TEXT                 -- chi tiết (đã che khóa API, tối đa 2000 ký tự)
);

-- 3. Lịch sử huấn luyện: mỗi mô hình trong một lần huấn luyện là một dòng
CREATE TABLE IF NOT EXISTS training_history (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT,              -- thời điểm
    dataset_id   TEXT,              -- FK logic -> datasets.dataset_id
    problem_type TEXT,              -- regression | classification
    target       TEXT,              -- biến mục tiêu
    model_name   TEXT,              -- tên mô hình
    metrics      TEXT,              -- chỉ số đánh giá, lưu dạng JSON
    is_best      INTEGER,           -- 1 = mô hình tốt nhất của lần huấn luyện, 0 = không
    model_path   TEXT               -- đường dẫn file mô hình đã lưu (nếu có)
);

-- 4. Nhật ký lỗi (độc lập, không liên kết bảng khác)
CREATE TABLE IF NOT EXISTS error_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT,                   -- thời điểm
    module  TEXT,                   -- trang / module phát sinh lỗi
    message TEXT,                   -- thông báo lỗi (tối đa 2000 ký tự)
    trace   TEXT                    -- traceback (tối đa 8000 ký tự)
);

-- =====================================================================
--  DỮ LIỆU MẪU (minh họa, theo đúng định dạng ứng dụng ghi)
--  dataset_id, số dòng, số cột, dung lượng, encoding là số liệu THẬT tính từ
--  data/vn/sample_it_jobs.csv và data/vn/it_jobs_full.csv bằng hàm loader của app.
--  Chỉ số mô hình lấy từ Bảng 4.3 (docs/KET_QUA_THUC_NGHIEM_4_2_4_3.md).
-- =====================================================================
INSERT OR REPLACE INTO datasets VALUES
 ('3d8c4b5dffd77419', 'sample_it_jobs.csv', 9999, 14, 22993176, 'utf-8-sig', ',', '2026-11-30 09:00:05'),
 ('805234fdd62fe2cd', 'it_jobs_full.csv',  14265, 14, 33887996, 'utf-8-sig', ',', '2026-11-30 09:10:12');

INSERT INTO activity_log (ts, dataset_id, module, action, detail) VALUES
 ('2026-11-30 09:00:05', '3d8c4b5dffd77419', 'upload',   'Chọn dataset có sẵn',      'sample_it_jobs.csv: 9999 dòng x 14 cột'),
 ('2026-11-30 09:10:12', '805234fdd62fe2cd', 'upload',   'Tải dataset',              'it_jobs_full.csv: 14265 dòng x 14 cột, encoding=utf-8-sig'),
 ('2026-11-30 09:12:40', '805234fdd62fe2cd', 'cleaning', 'Xóa dòng trùng lặp',       'Xóa các tin đăng trùng'),
 ('2026-11-30 09:15:02', '805234fdd62fe2cd', 'jobs',     'Trích xuất kỹ năng',       '14265 tin, kỹ năng theo từ điển'),
 ('2026-11-30 09:20:31', '805234fdd62fe2cd', 'ml',       'Huấn luyện mô hình',       'target=salary, best=Random Forest'),
 ('2026-11-30 09:25:10', '805234fdd62fe2cd', 'report',   'Tạo báo cáo PDF',          '6 phần');

INSERT INTO training_history (ts, dataset_id, problem_type, target, model_name, metrics, is_best, model_path) VALUES
 ('2026-11-30 09:20:31', '805234fdd62fe2cd', 'regression', 'salary', 'Random Forest',     '{"MAE": 28957, "RMSE": 39205, "R2": 0.415}', 1, 'storage/models/random_forest.joblib'),
 ('2026-11-30 09:20:31', '805234fdd62fe2cd', 'regression', 'salary', 'Gradient Boosting', '{"MAE": 29256, "RMSE": 40462, "R2": 0.377}', 0, NULL),
 ('2026-11-30 09:20:31', '805234fdd62fe2cd', 'regression', 'salary', 'Ridge',             '{"MAE": 30553, "RMSE": 41407, "R2": 0.347}', 0, NULL);

INSERT INTO error_log (ts, module, message, trace) VALUES
 ('2026-11-30 09:30:00', 'chat', 'Gemini 503: model đang quá tải, đã chuyển sang mô hình dự phòng', '');

-- =====================================================================
--  TRUY VẤN MẪU (để demo khi bảo vệ)
-- =====================================================================
-- Số thao tác và số mô hình đã huấn luyện của từng bộ dữ liệu (thể hiện quan hệ 1 - n)
SELECT d.name,
       d.n_rows,
       (SELECT COUNT(*) FROM activity_log a     WHERE a.dataset_id = d.dataset_id) AS so_thao_tac,
       (SELECT COUNT(*) FROM training_history t WHERE t.dataset_id = d.dataset_id) AS so_mo_hinh
FROM datasets d;

-- Mô hình tốt nhất của mỗi bộ dữ liệu, đọc chỉ số trong cột JSON
SELECT d.name, t.model_name,
       json_extract(t.metrics, '$.MAE') AS MAE,
       json_extract(t.metrics, '$.R2')  AS R2
FROM training_history t JOIN datasets d ON d.dataset_id = t.dataset_id
WHERE t.is_best = 1;
