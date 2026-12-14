# 學生餐廳即時空位回報系統規格書（SPEC.md）

* **文件版本**：`v1.0`（Spec-Driven Development 基準規格）
* **適用專案**：`Seat_Detection_Web`（前端平面圖）與 `Seat_Detection`（邊緣端 YOLO 辨識與 Firestore 同步）
* **最後定案日期**：`2026-12-05`

---

## 1. 系統目標與範疇邊界（Scope）

### 1.1 系統目標
以固定視角攝影機搭配邊緣端 YOLO 姿勢與物件偵測，即時統計學生餐廳（初期以社課教室為實驗場地）之空位數量與空間位置，透過 Cloud Firestore 同步至響應式 2D 平面圖網頁，讓用餐者於 3 秒內判讀空位與相鄰座位。

### 1.2 運作模式定案
* **主運作模式**：**全自動即時偵測模式（Live Mode）**。系統啟動後自動偵測畫面中的椅子與坐姿人員，透過四點 Homography 矩陣將斜拍座標還原為 2D 俯視平面圖座標，不要求管理員逐一手動框選與維護每張椅子的固定編號。

### 1.3 明確排除項目（Out of Scope）
1. **不含餐廳訂位 / 候位系統**：本系統僅提供即時空位回報，不處理線上訂位或排隊叫號。
2. **不含非人體物品佔位辨識**：本階段不辨識背包、外套、餐盤或筆電等物品佔位（僅以人體坐姿判定；必要時由團隊管理員於網頁臨時手動點掉該座位）。
3. **網頁端不公開即時監視畫面**：基於用餐者隱私與 Firestore 流量限制，公開網頁僅呈現抽象化 2D 平面圖，不串流現場影像（本機 `web_runner.py` 之子母預覽窗僅限團隊本機測試使用）。

---

## 2. 系統架構與責任邊界

1. **影像擷取層**：手機 / 電腦端 Iriun Webcam（或本機測試 `.mp4` 影片），透過 OpenCV 逐幀讀取。
2. **邊緣 AI 運算層（Python）**：
   * 執行 `yolov8n.pt`（椅子偵測）與 `yolov8n-pose.pt`（人體與關節點偵測）。
   * 影像僅留於本機運算，不上傳雲端。
   * 僅於座位狀態或座標變化、以及心跳週期到達時，透過 Firebase Admin SDK 寫入 Cloud Firestore。
3. **雲端中繼層（Cloud Firestore）**：
   * 作為前後端唯一資料契約介面，隔離測試路徑為 `restaurants/ui_dev`，團隊實機路徑為 `restaurants/test`。
4. **前端網頁層（靜態網站 / GitHub Pages）**：
   * 透過 Firebase Web SDK 以 `onSnapshot` 即時監聽，零自建後端依賴。

---

## 3. 權限與安全規格（Authentication & Security Rules）

### 3.1 角色切分
* **一般使用者（未登入或非團隊白名單）**：僅能檢視 2D 平面圖、空位統計、篩選相鄰空位與點選查看座位持續時間。介面上**完全隱藏**管理員工具、環境切換、手動覆寫與校正入口。
* **團隊管理員（已登入且於白名單內）**：透過 **Firebase Authentication（Google 帳號登入）** 驗證身份，並由 `ADMIN_EMAILS` 與 Firestore Security Rules 雙重比對團隊 Gmail 白名單，登入後解鎖管理功能。

### 3.2 Cloud Firestore Security Rules 規格
```javascript
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    function isTeamAdmin() {
      return request.auth != null
        && request.auth.token.email in [
          "組員1@gmail.com",
          "組員2@gmail.com"
        ];
    }

    match /restaurants/{restaurantId} {
      allow read: if true;
      allow write: if isTeamAdmin();

      match /seats/{seatId} {
        allow read: if true;
        allow write: if isTeamAdmin();
      }
    }
  }
}
```
> 備註：Python 辨識端使用 Firebase Admin SDK（Service Account 私鑰），依官方機制不受前端 Security Rules 阻擋；私鑰檔受 `.gitignore` 保護，嚴禁進入版本庫。

---

## 4. 資料契約（Firestore Schema Contract）

### 4.1 場地主文件：`restaurants/{restaurantId}`
由「Python 心跳（`#5`）」與「網頁管理員場地設定（`#4A`、`#4B`）」共用，雙方皆須使用 `merge: true` 局部寫入：

| 欄位 | 型別 | 寫入端 | 說明 |
| --- | --- | --- | --- |
| `camera_status` | `"online" \| "offline" \| null` | Python（`#5`） | 偵測端在線狀態。 |
| `last_heartbeat` | `Timestamp \| null` | Python（`#5`） | 每 15 秒更新一次之伺服器時間戳。 |
| `tables` | `Array<TableObj>` | 網頁管理員（`#4A`） | 場地固定桌子底圖清單（`{ id, shape: "rect"\|"round"\|"bar", x, y, w, h, angle, label }`）。 |
| `homography` | `{ src: number[][], matrix: number[] } \| null` | 網頁管理員（`#4B`） | 四點斜拍透視校正原點與 $3 \times 3$ 單應性矩陣（長度 9 陣列）。 |

### 4.2 座位子集合：`restaurants/{restaurantId}/seats/{seatId}`

| 欄位 | 型別 | 寫入端 | 說明 |
| --- | --- | --- | --- |
| `box` | `{ x1, y1, x2, y2 }` | Python | 鏡頭影像內之座位像素外框（基準寬度 ≤ 640）。 |
| `status` | `boolean \| "available" \| "occupied" \| "checking"` | Python | **向下相容規則**：前端須同時接受布林值（`true` = 有人、`false` = 空位）與字串。 |
| `updatedAt` | `Timestamp` | Python | 狀態最後變動時間，供前端本地計算已空出 / 入座分鐘數。 |
| `manual_override` | `"available" \| "occupied" \| null` | 網頁管理員 | 臨時手動點掉覆寫；非 `null` 時顯示優先權高於 AI `status`。 |

---

## 5. 核心演算法與狀態機規格

### 5.1 座位狀態與防抖時間
1. **`checking`（確認中）**：新偵測座位之初始狀態。
2. **`occupied`（有人）**：坐姿人體框覆蓋椅框面積 **≥ 25%** 且連續維持 **2.0 秒**。
3. **`available`（空位）**：無人覆蓋且連續維持 **5.0 秒**。

### 5.2 雙來源座位池（`#6`）與雲端穩定過濾
1. **來源 A（YOLO 椅子偵測）**：椅框四邊連續 **3.0 秒**抖動 ≤ 5%（或 4 像素）始上傳至 Firestore；連續 **15.0 秒**消失且無人坐始移除。
2. **來源 B（坐姿反推隱藏座位）**：非移動（0.5 秒內位移 < 身高 12%）且非站姿人員，若未覆蓋既有座位且靜止滿 **3.0 秒**，以下半身 58% 區域自動註冊為占用座位；離座滿 **5.0 秒**後翻轉為 `available` 並保留記憶 **120 秒**。

### 5.3 斜拍透視投影（`#4B`）與空間相鄰分群
1. **座標投影**：若場地文件存在有效 `homography.matrix`，所有 `live_` 座位中心點須透過單應性矩陣轉換至 2D 俯視座標；未設定時退回線性縮放。
2. **相鄰空位篩選（Spatial Clustering）**：不依賴手動 `table_id`。於 2D 俯視平面圖上，將所有有效狀態為 `available` 之座位以歐氏距離 **≤ `120 px`** 建立相鄰連通群組：
   * 「2 人以上相鄰」：高亮所屬連通群組大小 **≥ 2** 之空位。
   * 「4 人以上相鄰」：高亮所屬連通群組大小 **≥ 4** 之空位。

### 5.4 心跳逾時偵測（`#5`）與向下相容
* 若 `last_heartbeat` 存在且距離當前時間 **> 35 秒**，或 `camera_status === "offline"`，網頁須顯示紅色離線警示條並半透明化平面圖。
* 若連接組員原版（無 `last_heartbeat` 欄位），網頁須維持正常綠燈運作，不得誤判離線或拋出錯誤。

---

## 6. UI/UX 視覺與操作規格

1. **視覺風格**：暖木質餐飲建築平面圖（暖灰地板、粗黑建築外牆、入口開門弧線、實體暖木桌與朝外椅背）+ 右側固定 POS 控制欄（拒絕無關裝飾與漂浮抽屜）。
2. **管理員功能邊界（收斂為場地級設定）**：
   * 場地級持久化：新增 / 拖曳 / 旋轉 / 刪除不規則桌子底圖（圓桌 / 長桌 / 吧台）、四點 Homography 透視校正。
   * 臨時操作：點選當前活著的 `live_` 座位進行臨時手動點掉（`manual_override`）。
   * 不對暫時性 `live_` 座位提供無效的個別永久排版儲存。

---

## 7. 驗收標準（Acceptance Criteria）

* **AC-1（防抖準確性）**：人員坐下連續 2 秒內不誤觸占用，滿 2 秒轉為有人；起身離開滿 5 秒轉為空位。
* **AC-2（同步延遲）**：Firestore 寫入狀態變動後，已開啟之電腦與手機網頁於 **≤ 2 秒內**完成平面圖變色與空位數更新。
* **AC-3（權限隔離）**：未登入狀態下，網頁完全不顯示管理員控制項；且透過開發者工具直接對 Firestore 送出寫入請求時，須收到 `permission-denied`。
* **AC-4（空間相鄰篩選）**：在全自動 `live_` 模式（無 `table_id`）下，點擊「2 人以上相鄰」與「4 人以上相鄰」能依據 2D 俯視距離（≤ `120 px`）正確高亮對應空位群組。
* **AC-5（斷線感知與向下相容）**：啟用心跳時，強制中止 Python 後 35 秒內網頁須顯示離線警示；切換至無心跳欄位之 `test` 環境時，網頁須正常顯示且無 console 錯誤。
* **AC-6（斜拍校正精度）**：四點 Homography 矩陣對四個對應角點之重投影誤差須 `< 1 px`。

---

## 8. 現行程式碼與本規格之對齊狀態（SDD 驗證狀態）

對照 `Seat_Detection_Web` 最新程式碼，原列之兩項落差皆已依規格完成實作：

1. **已完成（對應 Section 3）**：已於 `index.html`、`styles.css`、`app.js` 接入 Firebase Auth（Email + 密碼團隊管理登入），未登入時完全隱藏管理介面與環境切換。剩餘部署動作為於 Firebase Console 啟用 Email/Password 登入、建立團隊帳號並套用 Section 3.2 之 Security Rules。
2. **已完成（對應 Section 5.3 與 Section 6.2）**：已將「2 人以上相鄰 / 4 人以上相鄰」篩選改為 **2D 俯視歐氏距離（≤ `120 px`）連通分群**，並將排版儲存收斂為場地級桌子底圖（跳過暫時性 `live_` 座位）。
