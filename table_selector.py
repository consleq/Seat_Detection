"""
用滑鼠設定桌子 ROI
不執行人體或座位占用辨識.

執行: python table_selector.py
相機編號與解析度沿用 seat_selector.py 的設定區, 儲存位置可在下方設定區修改.
若已有 seats.json, 會以灰色框顯示座位位置作為參考 (不會修改座位).
"""

# json 負責讀寫桌子設定, Path 負責組合檔案路徑
import json
from pathlib import Path

# OpenCV 負責讀取相機, 顯示畫面和接收滑鼠操作
import cv2

# 相機設定與座位設定都沿用 seat_selector.py, 確保兩個工具的座標系一致
from seat_selector import CAMERA_ID, FRAME_WIDTH, FRAME_HEIGHT, MIN_SIZE
from seat_selector import OUTPUT_PATH as SEATS_PATH, load_seats


# ========== 設定區 ==========
# tables.json 固定放在與本程式同個資料夾
OUTPUT_PATH = Path(__file__).resolve().with_name("tables.json")

WINDOW = "Table ROI Selector"
TABLE_COLOR = (255, 128, 0)  # 桌子框顏色 (BGR, 藍色)
SEAT_COLOR = (160, 160, 160)  # 參考用座位框顏色 (灰色)


def load_tables(path, width, height):
    """載入桌子並檢查格式, 之後 main.py 需要桌子時也可以匯入此函式"""
    # 尚未建立設定檔時, 回傳空清單供使用者新增桌子
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    # 像素座標依賴畫面大小, 解析度不同就不能直接沿用
    if data.get("image_size") != {"width": width, "height": height}:
        raise ValueError("桌子設定檔解析度與目前畫面不同，請使用相同解析度或修改 OUTPUT_PATH 後重新框選。")
    tables = data["tables"]
    if not isinstance(tables, list):
        raise ValueError("tables 必須是清單。")

    ids = set()  # 記錄出現過的編號, 避免重複
    for table in tables:
        table_id = table["id"]
        if not isinstance(table_id, str) or not table_id or table_id in ids:
            raise ValueError("桌子編號必須是非空白且不重複的字串。")
        ids.add(table_id)

        points = table["points"]  # 4 個 [x, y], 順序為左上, 右上, 右下, 左下
        if not isinstance(points, list) or len(points) != 4:
            raise ValueError("每張桌子必須包含四個角落。")
        for point in points:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("角落座標格式錯誤。")
            x, y = point
            if type(x) is not int or type(y) is not int:
                raise ValueError("座標必須是整數。")
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError("座標超出目前畫面範圍。")
        x1, y1 = points[0]
        x2, y2 = points[2]
        if points != [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]:
            raise ValueError("此工具只支援矩形桌子區域。")
        if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
            raise ValueError("桌子矩形太小。")
    return tables


def main():
    # CAMERA_ID 選擇相機, CAP_DSHOW 指定 Windows 的 DirectShow 介面
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"無法開啟相機 {CAMERA_ID}，請修改 seat_selector.py 的 CAMERA_ID 後重試。")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("相機已開啟，但無法讀取影格。請確認 Iriun 連線。")
        height, width = frame.shape[:2]
        latest = frame.copy()
        tables = load_tables(OUTPUT_PATH, width, height)
        saved_tables = json.loads(json.dumps(tables))

        # 座位只當參考, 讀不到或解析度不符時就不顯示, 不影響框選桌子
        try:
            seats = load_seats(SEATS_PATH, width, height)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"略過座位參考框：{exc}")
            seats = []

        drag = {"start": None, "end": None}

        def on_mouse(event, x, y, flags, param):
            # 將滑鼠座標限制在有效影像範圍內
            point = (max(0, min(x, width - 1)), max(0, min(y, height - 1)))
            if event == cv2.EVENT_LBUTTONDOWN:
                drag["start"] = point
                drag["end"] = point
            elif event == cv2.EVENT_MOUSEMOVE and drag["start"] is not None:
                drag["end"] = point
            elif event == cv2.EVENT_LBUTTONUP and drag["start"] is not None:
                x1, x2 = sorted((drag["start"][0], point[0]))
                y1, y2 = sorted((drag["start"][1], point[1]))
                drag["start"] = drag["end"] = None
                if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
                    print(f"框選太小，請重新拖曳（寬、高至少 {MIN_SIZE} 像素）。")
                    return
                # 從 T01 起尋找未使用的編號
                used = {table["id"] for table in tables}
                number = 1
                while f"T{number:02d}" in used:
                    number += 1
                table = {"id": f"T{number:02d}",
                         "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}
                tables.append(table)  # 按 S 才會寫入檔案
                print(f"新增 {table['id']}: {table['points']}")

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_mouse)
        print(f"相機 {CAMERA_ID}，實際解析度 {width} x {height}；已載入 {len(tables)} 張桌子、{len(seats)} 個座位參考。")
        print("畫面為靜態快照。滑鼠左鍵拖曳:新增矩形; U: 刪除最後一個; R: 更新快照。")
        print("S: 儲存; Q / Esc: 離開（不會自動儲存）。")
        print(f"設定檔：{OUTPUT_PATH.resolve()}")
        print("載入既有座標時，請確認相機位置與取景未變動。")

        while True:
            canvas = frame.copy()
            # 先畫座位參考框 (細線), 再畫桌子, 讓桌子在上層
            for seat in seats:
                x1, y1 = seat["points"][0]
                x2, y2 = seat["points"][2]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), SEAT_COLOR, 1)
                cv2.putText(canvas, seat["id"], (x1 + 2, y2 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, SEAT_COLOR, 1)
            for table in tables:
                x1, y1 = table["points"][0]
                x2, y2 = table["points"][2]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), TABLE_COLOR, 2)
                cv2.putText(canvas, table["id"], (x1, max(16, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, TABLE_COLOR, 2)
            if drag["start"] is not None:
                cv2.rectangle(canvas, drag["start"], drag["end"], (0, 255, 255), 2)
            dirty = tables != saved_tables
            cv2.putText(canvas, f"Tables: {len(tables)} | {'UNSAVED' if dirty else 'SAVED'}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            cv2.putText(canvas, "Drag: Add | U: Undo | R: Refresh | S: Save | Q: Quit",
                        (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                if dirty:
                    print("已離開，未儲存的變更已捨棄。")
                break
            if key in (ord("u"), ord("U")):
                drag["start"] = drag["end"] = None
                if tables:
                    print(f"刪除 {tables.pop()['id']}，按 S 才會儲存刪除結果。")
            elif key in (ord("r"), ord("R")):
                drag["start"] = drag["end"] = None
                frame = latest.copy()
                print("已更新快照，桌子座標保留。")
            elif key in (ord("s"), ord("S")):
                data = {"version": 1, "image_size": {"width": width, "height": height},
                        "tables": tables}
                try:
                    OUTPUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
                except OSError as exc:
                    print(f"儲存失敗：{exc}")
                else:
                    saved_tables = json.loads(json.dumps(tables))
                    print(f"已儲存 {len(tables)} 張桌子至 {OUTPUT_PATH.resolve()}")
            # 背景持續取得最新影格, 畫面仍維持快照直到按下 R
            ok, current = cap.read()
            if ok and current is not None:
                if current.shape[:2] != (height, width):
                    raise RuntimeError("相機解析度在執行中改變，請重新啟動並確認座標。")
                latest = current
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
        print(f"錯誤:{exc}")
        raise SystemExit(1)
