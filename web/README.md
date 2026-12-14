# 即時空位平面圖（Seat Detection Web）

與 `Seat_Detection_Team`（YOLO 座位偵測 + Cloud Firestore 同步）搭配的獨立 2D 即時空位網頁介面。

## 本機啟動

```powershell
python -m http.server 8080
```

在瀏覽器開啟 `http://localhost:8080`。

## Firestore 隔離與正式切換

開啟 `firebase-config.js` 調整 `RESTAURANT_ID`：

* `"ui_dev"`：個人獨立開發測試路徑（`restaurants/ui_dev/seats`），不影響團隊偵測資料。
* `"test"`：與團隊 Python 端 `firebase_sync.py` 實機同步路徑（`restaurants/test/seats`）。
