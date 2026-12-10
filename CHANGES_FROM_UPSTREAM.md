# 與上游組員版本之差異說明（`CHANGES_FROM_UPSTREAM.md`）

- **上游基準版本**：`consleq/Seat_Detection` 分支 `main`，Commit `d2403bf`（2026-12-06，PR #1 合併後正式版）
- **本分支定位**：保留組員 12/6 完整 AI 占用判定邏輯（0 修改），僅加入前端網頁開發與本機模擬所需之最小化隔離與串接介面。

## 一、 未改動檔案（與上游 `d2403bf` 100% 一致）

- `pose_seat_detection.py`（組員 12/6 坐姿與髖部中心歸屬判定邏輯）
- `live_tracking.py`（組員 12/6 即時追蹤與移動判定邏輯）
- `stable_seats.py`
- `seat_selector.py`
- `camera_test.py`

## 二、 既有檔案的最小化串接調整

1. **`firebase_sync.py`**
   - 新增 `update_heartbeat(rest, status)`，寫入 `restaurants/{id}` 的 `camera_status` 與 `last_heartbeat`，供網頁判斷偵測端離線逾時（不影響 `seats` 子集合格式）。
2. **`main.py`**
   - 新增 `--restaurant-id`（預設維持 `test`，個人 UI 開發隔離可指定 `ui_dev`）。
   - 新增 `--video`、`--loop`、`--headless`、`--stop-file`、`--preview-file`，支援網頁端上傳 `.mp4` 模擬測試與即時預覽。
   - 固定座位模式（`--seats`）加入狀態快取，僅在座位狀態實際改變時寫入 Firestore，避免逐幀重複寫入。
   - 每 15 秒發送一次 `online` 心跳，結束時標記 `offline`。
3. **`.gitignore`**
   - 忽略本機虛擬環境（`.venv/`）、模型權重（`*.pt`）、Firebase 私鑰（`*firebase-adminsdk*.json`）與上傳暫存夾（`temp_uploads/`）。

## 三、 新增之獨立輔助工具（不影響組員既有指令）

1. **`init_mvp_layout.py`**：從單張空場照片或影片第 0 幀一次鎖定 2D 零重疊桌椅格局並輸出相容 `--seats` 的設定檔。
2. **`web_runner.py`**：本機 HTTP 控制服務（`127.0.0.1:8001`），供 `Seat_Detection_Web` 管理員頁面上傳影片測試與顯示預覽。
3. **`mvp_seats.json`**：以素材影片第 0 幀產生的 3 桌 18 席固定座位設定檔範例。
