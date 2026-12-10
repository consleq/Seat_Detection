# training/

訓練 sitting / standing 偵測模型用的程式，不屬於即時辨識系統。抽圖和預標註在本機跑，訓練在 Google Colab 跑。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `extract_frames.py` | 從松果錄的影片每隔幾秒抽一張圖（本機或 Colab 都能跑） |
| `prelabel.py` | 用 yolov8n-pose + 系統的 `is_seated()` 自動產生標註草稿，再人工修正（本機跑） |
| `remap_classes.py` | 把 Roboflow 匯出的 YOLOv8 資料集類別重新對應成 0=sitting、1=standing；segmentation 多邊形會自動轉成框 |
| `train_colab.ipynb` | Colab 訓練 notebook：下載資料、轉換類別、訓練、測試，由上往下執行 |

## 自己的資料：從影片到標註

在 `Seat_Detection` 資料夾執行：

```powershell
python training/extract_frames.py videos datasets/frames --every 3
python training/prelabel.py datasets/frames datasets/prelabeled
```

把 `datasets/prelabeled` 上傳到 Roboflow 逐張修正，匯出 YOLOv8 格式後放到 Google Drive 的 `MyDrive/seat_data/songguo/`，notebook 第 7 步會把它加進訓練。
切 train / valid 時依影片或日期分開，不要隨機切。

## 類別對應

| 來源類別 | 目標類別 |
| --- | --- |
| seated | sitting (0) |
| sleeping | sitting (0) |
| standing | standing (1) |

要改對應方式，修改 `remap_classes.py` 裡的 `CLASS_MAP`；不在 `CLASS_MAP` 裡的類別會被刪掉。

## 使用的公開資料

- [sitting-standing-sleeping](https://universe.roboflow.com/abdullah-work-space-wzshq/sitting-standing-sleeping)（Roboflow Universe，CC BY 4.0）

## Colab 流程

上傳 `train_colab.ipynb` 到 Colab（或從 GitHub 開啟），由上往下執行。主要指令如下：

```bash
python training/remap_classes.py sitting-standing-sleeping-1 sss_remapped
yolo detect train model=yolov8n.pt data=sss_remapped/data.yaml epochs=80 imgsz=640 project=/content/drive/MyDrive/seat_runs
```

- 資料集在 Colab 直接用 Roboflow 的下載程式碼取得，不放進 repo。
- `project=` 指到 Google Drive，Colab 斷線時訓練結果才不會消失。
- 訓練完把 `best.pt` 下載到 `Seat_Detection/models/`。
- 驗證集只放松果餐廳自己的畫面。
