r"""空場單幀建圖工具（Single-Camera Empty-Frame MVP）。

從單張空場照片或測試影片第 0 幀自動偵測桌子與椅子，
鎖定固定座位座標並轉換為零重疊、保留相對位置的 2D 平面圖佈局。

輸出格式 100% 相容組員既有 main.py --seats <json> 介面，
並可選擇一次同步至 Firestore（restaurants/{id} 與 seats 子集合）。

使用範例：
    .\.venv\Scripts\python.exe init_mvp_layout.py --source ..\cafeteria_full_cycle_test.mp4 --output mvp_seats.json --upload --restaurant-id ui_dev
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from pose_seat_detection import compute_iou

# 對應前端 Seat_Detection_Web 2D 畫布尺寸（880 x 560，扣除頂部與底部標示區）
STAGE_W = 880
STAGE_H = 560
SAFE_X_MIN = 44
SAFE_X_MAX = 836
SAFE_Y_MIN = 70
SAFE_Y_MAX = 490
CHAIR_GAP = 6
TABLE_THICKNESS = 40


def _chair_dims_for_count(count: int) -> tuple[int, int]:
    """對齊前端 getChairSizeForCount 尺寸，確保 2D 排版零重疊。"""
    if count >= 29:
        return 32, 28
    if count >= 17:
        return 40, 36
    return 52, 46


def _capture_camera_frame(camera_id: int):
    """直接從實體 Webcam（例如 Iriun）預熱並擷取一張空場基準影格，確保解析度與 main.py 100% 一致。"""
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟相機 {camera_id}，請確認 Iriun 或 USB 攝影機已連線。")
    try:
        frame = None
        # 丟棄前 15 幀讓相機自動曝光與白平衡穩定
        for _ in range(15):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
        if frame is None:
            raise RuntimeError(f"無法從相機 {camera_id} 讀取影格。")
        return frame
    finally:
        cap.release()


def _load_reference_frame(source: Path, frame_index: int = 0):
    if not source.is_file():
        raise FileNotFoundError(f"找不到來源檔案：{source}")
    ext = source.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(source))
        if frame is None:
            raise RuntimeError(f"無法讀取圖片：{source}")
        return frame
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{source}")
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"無法讀取第 {frame_index} 幀影像：{source}")
        return frame
    finally:
        cap.release()


def _box_containment(box_a: list[float], box_b: list[float]) -> float:
    """回傳交集面積佔較小框面積的比例（用於剔除切片產生的純椅腳碎片重複框）。"""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / min(area_a, area_b)


def _dedup_boxes(items: list[dict], iou_th: float, containment_th: float = 0.65) -> list[dict]:
    """依信心值由高到低去除高度重疊或被大框包住的碎片偵測框。"""
    ordered = sorted(items, key=lambda x: x["conf"], reverse=True)
    kept: list[dict] = []
    for item in ordered:
        if any(
            compute_iou(item["box"], k["box"]) >= iou_th
            or _box_containment(item["box"], k["box"]) >= containment_th
            for k in kept
        ):
            continue
        kept.append(item)
    return kept


def _is_valid_chair_box(b: list[float], img_w: int, img_h: int) -> bool:
    """過濾過細長桌腳與極小遠景背景雜訊（寬度 < 2.8% 或高度 < 4% 視為無效遠景）。"""
    bw = b[2] - b[0]
    bh = b[3] - b[1]
    min_w = max(26.0, img_w * 0.028)
    min_h = max(26.0, img_h * 0.040)
    if bw < min_w or bh < min_h:
        return False
    return max(bw / bh, bh / bw) <= 3.2


def _merge_fragmented_tables(tables: list[dict], img_w: int, img_h: int) -> list[dict]:
    """僅合併確實重疊（IoU >= 0.25）的同桌碎片框，絕不跨越走道縫隙把兩張獨立桌子黏在一起。"""
    if len(tables) <= 1:
        return tables

    boxes = [{"box": list(t["box"]), "conf": t["conf"]} for t in tables]
    merged = True
    while merged:
        merged = False
        out: list[dict] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            ax1, ay1, ax2, ay2 = cur["box"]
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = boxes[j]["box"]
                iou = compute_iou([ax1, ay1, ax2, ay2], [bx1, by1, bx2, by2])
                if iou >= 0.25:
                    ax1 = min(ax1, bx1)
                    ay1 = min(ay1, by1)
                    ax2 = max(ax2, bx2)
                    ay2 = max(ay2, by2)
                    cur = {"box": [ax1, ay1, ax2, ay2], "conf": max(cur["conf"], boxes[j]["conf"])}
                    used[j] = True
                    merged = True
            used[i] = True
            out.append(cur)
        boxes = out
    return boxes


def _load_gemini_api_key() -> str:
    """從環境變數或本機 .env 讀取 GEMINI_API_KEY（不印出金鑰內容）。"""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    env_file = Path(__file__).resolve().with_name(".env")
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""


def detect_empty_scene_with_gemini(frame, gemini_model: str = "gemini-3.5-flash-lite"):
    """呼叫 Gemini Vision REST API 進行單張空場語意建圖，回傳桌椅外框與語意歸屬桌號。"""
    api_key = _load_gemini_api_key()
    if not api_key:
        raise RuntimeError("未提供 GEMINI_API_KEY，請在管理員網頁輸入或設定於本機 .env。")

    img_h, img_w = frame.shape[:2]
    # 壓縮至寬度上限 1280 以加速上傳，回傳座標仍依 0..1000 等比例還原至原始解析度
    send_frame = frame
    if img_w > 1280:
        scale = 1280.0 / img_w
        send_frame = cv2.resize(frame, (1280, round(img_h * scale)))
    ok_jpg, buf = cv2.imencode(".jpg", send_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_jpg:
        raise RuntimeError("無法編碼空場參考影像。")
    b64_img = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = (
        "You are an architectural floorplan vision parser. Analyze this empty dining or classroom photo.\n"
        "Detect EVERY dining table / bar counter / desk and EVERY visible individual chair or stool "
        "(including transparent acrylic chairs, plastic chairs, cushioned chairs, and bar stools).\n"
        "Do NOT detect chair legs alone as separate chairs, do NOT hallucinate completely hidden chairs, "
        "and do NOT merge separate tables across an aisle.\n"
        "In addition to image bounding boxes, infer the TRUE top-down 2D architectural floorplan layout:\n"
        "- For each table: set orientation to \"horizontal\" (long axis left-to-right in top-down view) "
        "or \"vertical\" (long axis far-to-near in top-down view), and set plan_x (0=far left, 1000=far right) "
        "and plan_y (0=farthest from camera, 1000=closest to camera) to reflect true top-down relative positions.\n"
        "- For each chair: assign table_id, side (\"top\" or \"bottom\" for horizontal tables; \"left\" or \"right\" "
        "for vertical tables), and 1-based order along that side (left-to-right for top/bottom; far-to-near for left/right).\n"
        "- For single-sided classroom rows or bar counters, put ALL chairs on the single real side only.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "tables": [{"id": "T1", "orientation": "horizontal", "plan_x": 500, "plan_y": 400, "box_2d": [ymin, xmin, ymax, xmax]}],\n'
        '  "chairs": [{"table_id": "T1", "side": "bottom", "order": 1, "box_2d": [ymin, xmin, ymax, xmax]}]\n'
        "}\n"
        "All box_2d, plan_x, plan_y MUST be integers in [0, 1000]."
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
        },
    }

    import time

    candidate_models = [gemini_model]
    for fb in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"):
        if fb not in candidate_models:
            candidate_models.append(fb)

    raw_body = None
    last_err = "未知錯誤"
    for model_name in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw_body = resp.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    err_json = json.loads(exc.read().decode("utf-8", errors="ignore"))
                    detail = err_json.get("error", {}).get("message", "")
                except Exception:
                    pass
                last_err = f"Gemini API 錯誤（{model_name}, HTTP {exc.code}）：{detail or exc.reason}"
                if exc.code in (503, 429) and attempt == 0:
                    time.sleep(2.0)
                    continue
                if exc.code in (404, 503, 429):
                    break  # 嘗試下一個備援模型
                raise RuntimeError(last_err) from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"無法連線 Gemini API：{exc.reason}") from exc
            except TimeoutError as exc:
                last_err = f"Gemini API 回應逾時（{model_name}）"
                break
        if raw_body is not None:
            break

    if raw_body is None:
        raise RuntimeError(last_err)

    data = json.loads(raw_body)
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API 未回傳任何偵測結果。")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    parsed = json.loads(text)

    def _norm_to_xyxy(box_2d):
        if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
            return None
        y1, x1, y2, x2 = [float(v) for v in box_2d]
        px1 = max(0.0, min(img_w - 2.0, (x1 / 1000.0) * img_w))
        py1 = max(0.0, min(img_h - 2.0, (y1 / 1000.0) * img_h))
        px2 = max(px1 + 1.0, min(img_w - 1.0, (x2 / 1000.0) * img_w))
        py2 = max(py1 + 1.0, min(img_h - 1.0, (y2 / 1000.0) * img_h))
        return [px1, py1, px2, py2]

    tables = []
    for idx, t in enumerate(parsed.get("tables") or [], start=1):
        xyxy = _norm_to_xyxy(t.get("box_2d"))
        if xyxy is None:
            continue
        bw, bh = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
        if bw < 40 or bh < 16:
            continue
        orient = str(t.get("orientation") or "").strip().lower()
        plan_x = t.get("plan_x")
        plan_y = t.get("plan_y")
        entry = {"id": str(t.get("id") or f"T{idx}"), "box": xyxy, "conf": 0.95}
        if orient in ("horizontal", "vertical"):
            entry["hint_vertical"] = (orient == "vertical")
        if isinstance(plan_x, (int, float)) and isinstance(plan_y, (int, float)):
            entry["plan_x"] = max(0.0, min(1000.0, float(plan_x)))
            entry["plan_y"] = max(0.0, min(1000.0, float(plan_y)))
        tables.append(entry)

    raw_chairs = []
    for c in parsed.get("chairs") or []:
        xyxy = _norm_to_xyxy(c.get("box_2d"))
        if xyxy is None:
            continue
        if _is_valid_chair_box(xyxy, img_w, img_h):
            side = str(c.get("side") or "").strip().lower()
            order = c.get("order")
            raw_chairs.append({
                "box": xyxy,
                "conf": 0.95,
                "hint_table_id": str(c.get("table_id") or "").strip(),
                "hint_side": side if side in ("top", "bottom", "left", "right") else "",
                "hint_order": float(order) if isinstance(order, (int, float)) else 999.0,
            })

    chairs = _dedup_boxes(raw_chairs, iou_th=0.45, containment_th=0.70)
    if not tables and chairs:
        xs = [c["box"][0] for c in chairs] + [c["box"][2] for c in chairs]
        ys = [c["box"][1] for c in chairs] + [c["box"][3] for c in chairs]
        tables = [{"id": "T1", "box": [min(xs), min(ys), max(xs), max(ys)], "conf": 1.0}]

    return tables, chairs, img_w, img_h


def detect_empty_scene(frame, model_path: str, chair_conf: float, table_conf: float, use_enhanced: bool = True):
    """在單張空場畫面執行一次高解析度 YOLO 推論（含 2x2 切片與 YOLO-World 透明椅補漏），回傳去重後的桌椅清單。"""
    img_h, img_w = frame.shape[:2]
    imgsz = 1280 if torch.cuda.is_available() else 640
    model = YOLO(model_path)

    chair_cls = next((k for k, v in model.names.items() if v == "chair"), None)
    table_cls = next((k for k, v in model.names.items() if v in ("dining table", "table")), None)
    if chair_cls is None:
        raise ValueError(f"模型 {model_path} 缺少 chair 類別。")

    classes = [chair_cls] if table_cls is None else [chair_cls, table_cls]
    min_conf = min(chair_conf, table_conf)
    res = model(frame, classes=classes, conf=min_conf, imgsz=imgsz, verbose=False)[0]

    raw_chairs: list[dict] = []
    raw_tables: list[dict] = []
    if res.boxes is not None:
        for b, cid, cf in zip(
            res.boxes.xyxy.cpu().tolist(),
            res.boxes.cls.int().cpu().tolist(),
            res.boxes.conf.cpu().tolist(),
        ):
            bw = b[2] - b[0]
            bh = b[3] - b[1]
            if cid == chair_cls and cf >= chair_conf:
                if _is_valid_chair_box(b, img_w, img_h):
                    raw_chairs.append({"box": b, "conf": float(cf)})
            elif table_cls is not None and cid == table_cls and cf >= table_conf:
                if bw >= 80 and bh >= 22:
                    raw_tables.append({"box": b, "conf": float(cf)})

    # 強化 1：2 x 2 重疊切片放大推論，救回中遠景與邊角小椅子（僅執行於第 0 幀一次）
    if use_enhanced and min(img_w, img_h) >= 480:
        ov_x = int(img_w * 0.15)
        ov_y = int(img_h * 0.15)
        tiles = (
            (0, 0, img_w // 2 + ov_x, img_h // 2 + ov_y),
            (img_w // 2 - ov_x, 0, img_w, img_h // 2 + ov_y),
            (0, img_h // 2 - ov_y, img_w // 2 + ov_x, img_h),
            (img_w // 2 - ov_x, img_h // 2 - ov_y, img_w, img_h),
        )
        tile_imgsz = 960 if torch.cuda.is_available() else 640
        for tx1, ty1, tx2, ty2 in tiles:
            crop = frame[ty1:ty2, tx1:tx2]
            rt = model(crop, classes=[chair_cls], conf=chair_conf, imgsz=tile_imgsz, verbose=False)[0]
            if rt.boxes is not None:
                for b, cf in zip(rt.boxes.xyxy.cpu().tolist(), rt.boxes.conf.cpu().tolist()):
                    gb = [b[0] + tx1, b[1] + ty1, b[2] + tx1, b[3] + ty1]
                    if _is_valid_chair_box(gb, img_w, img_h):
                        raw_chairs.append({"box": gb, "conf": float(cf)})

    # 強化 2：YOLO-World 零樣本開放詞彙補漏（同步強化白色長桌主體與透明壓克力椅 / 吧台椅）
    world_weights = Path(__file__).resolve().with_name("yolov8s-worldv2.pt")
    if use_enhanced and world_weights.is_file():
        try:
            from ultralytics import YOLOWorld

            chair_prompts = ["chair", "transparent chair", "plastic chair", "dining chair", "bar stool"]
            table_prompts = ["dining table", "long white table", "cafeteria table", "round table"]
            wmodel = YOLOWorld(str(world_weights))
            wmodel.set_classes(chair_prompts + table_prompts)
            wres = wmodel.predict(frame, conf=max(0.22, min(chair_conf, table_conf)), imgsz=imgsz, verbose=False)[0]
            chair_prompt_count = len(chair_prompts)
            if wres.boxes is not None:
                for b, cid, cf in zip(
                    wres.boxes.xyxy.cpu().tolist(),
                    wres.boxes.cls.int().cpu().tolist(),
                    wres.boxes.conf.cpu().tolist(),
                ):
                    if cid < chair_prompt_count:
                        if cf >= max(0.25, chair_conf) and _is_valid_chair_box(b, img_w, img_h):
                            raw_chairs.append({"box": b, "conf": float(cf)})
                    else:
                        tbw, tbh = b[2] - b[0], b[3] - b[1]
                        if (
                            cf >= max(0.22, table_conf)
                            and tbw >= 80
                            and tbh >= 24
                            and not (tbw > img_w * 0.85 and tbh > img_h * 0.70)
                        ):
                            raw_tables.append({"box": b, "conf": float(cf)})
        except Exception as exc:
            print(f"[init_mvp_layout] 略過 YOLO-World 補漏：{exc}")

    chairs = _dedup_boxes(raw_chairs, iou_th=0.42)
    tables = _dedup_boxes(raw_tables, iou_th=0.30)
    tables = _merge_fragmented_tables(tables, img_w, img_h)

    # 若畫面未偵測到桌子，以全場單一虛擬桌群組作為保底
    if not tables and chairs:
        xs = [c["box"][0] for c in chairs] + [c["box"][2] for c in chairs]
        ys = [c["box"][1] for c in chairs] + [c["box"][3] for c in chairs]
        tables = [{"box": [min(xs), min(ys), max(xs), max(ys)], "conf": 1.0}]

    # 依由左到右、由遠到近穩定編號桌子 T1, T2, ...
    tables.sort(key=lambda t: ((t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2))
    for idx, t in enumerate(tables, start=1):
        t["id"] = f"T{idx}"

    return tables, chairs, img_w, img_h


def _split_and_sort_by_axis(seats: list[dict], ref_cx: float, ref_cy: float, vertical: bool):
    """依椅子群自身中心分出真實遠側（上排）與近側（下排）；若全數椅子原本就在同一單排（如教室單側桌、吧台），絕不硬拆成兩排。"""
    if len(seats) <= 1:
        if vertical:
            left = [s for s in seats if s["scx"] <= ref_cx]
            right = [s for s in seats if s["scx"] > ref_cx]
            return left, right
        top = [s for s in seats if s["scy"] < ref_cy]
        bot = [s for s in seats if s["scy"] >= ref_cy]
        return top, bot

    hs = sorted(s.get("bh", 60.0) for s in seats)
    med_h = hs[len(hs) // 2]

    if vertical:
        xs = [s["scx"] for s in seats]
        mx = sum(xs) / len(xs)
        # 若所有椅子的 X 跨度小於半張椅高，代表全在同一側（單排），整排歸同側不硬拆
        if (max(xs) - min(xs)) < max(36.0, med_h * 0.45):
            ordered = sorted(seats, key=lambda s: s["scy"])
            return (ordered, []) if mx <= ref_cx else ([], ordered)
        left = sorted([s for s in seats if s["scx"] <= mx], key=lambda s: s["scy"])
        right = sorted([s for s in seats if s["scx"] > mx], key=lambda s: s["scy"])
        return left, right

    ys = [s["scy"] for s in seats]
    my = sum(ys) / len(ys)
    # 若所有椅子的 Y 跨度小於半張椅高（例如教室單排 4 張椅只差 3 px），全部保留在同一排，不硬拆到桌子對面
    if (max(ys) - min(ys)) < max(36.0, med_h * 0.45):
        ordered = sorted(seats, key=lambda s: s["scx"])
        return (ordered, []) if my < ref_cy else ([], ordered)
    top = sorted([s for s in seats if s["scy"] < my], key=lambda s: s["scx"])
    bot = sorted([s for s in seats if s["scy"] >= my], key=lambda s: s["scx"])
    return top, bot


def _point_to_box_distance(px: float, py: float, box: list[float], y_weight: float = 1.0) -> float:
    """計算地板點 (px, py) 到桌子外框的加權最短距離，垂直權重較高可避免平行前後桌互相搶椅。"""
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy * y_weight)


def _unify_contiguous_row_tables(tbl_nodes: list[dict]) -> None:
    """同排一致性校正：緊鄰且地板 Y 座標一致的連續椅子列，強制統一歸屬該排多數決主桌，避免中段混入鄰桌編號。"""
    flat = []
    for t_idx, t in enumerate(tbl_nodes):
        for s in t["seats"]:
            flat.append({"seat": s, "t_idx": t_idx})
    if len(flat) < 3:
        return

    visited = [False] * len(flat)
    for i in range(len(flat)):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        comp = []
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            sa = flat[cur]["seat"]
            aw = sa["box"][2] - sa["box"][0]
            ah = sa["box"][3] - sa["box"][1]
            for j in range(len(flat)):
                if visited[j]:
                    continue
                sb = flat[j]["seat"]
                bw = sb["box"][2] - sb["box"][0]
                bh = sb["box"][3] - sb["box"][1]
                same_floor_line = abs(sa["scy"] - sb["scy"]) <= max(24.0, 0.35 * min(ah, bh))
                horiz_gap = max(0.0, max(sa["box"][0], sb["box"][0]) - min(sa["box"][2], sb["box"][2]))
                near_x = horiz_gap <= max(36.0, 0.75 * max(aw, bw))
                if same_floor_line and near_x:
                    visited[j] = True
                    queue.append(j)
        if len(comp) >= 3:
            counts: dict[int, int] = {}
            for idx in comp:
                tid = flat[idx]["t_idx"]
                counts[tid] = counts.get(tid, 0) + 1
            majority_t = max(counts.items(), key=lambda kv: kv[1])[0]
            if len(counts) > 1:
                for idx in comp:
                    flat[idx]["t_idx"] = majority_t

    for t in tbl_nodes:
        t["seats"] = []
    for item in flat:
        tbl_nodes[item["t_idx"]]["seats"].append(item["seat"])


def build_2d_floorplan(tables: list[dict], chairs: list[dict], img_w: int, img_h: int):
    """將空場照片中的桌椅轉譯為零重疊、具透視景深補償的 2D 平面圖資料。"""
    chair_w, chair_h = _chair_dims_for_count(len(chairs))

    # 1. 以桌子為主體建立節點，再以「桌緣最短距離 + 環繞半徑」收編周圍椅子
    tbl_nodes = []
    for t in tables:
        x1, y1, x2, y2 = t["box"]
        cx = (x1 + x2) / 2.0
        gy = y1 + (y2 - y1) * 0.65
        bw = x2 - x1
        bh = y2 - y1
        is_vertical = (
            bool(t["hint_vertical"])
            if "hint_vertical" in t
            else ((x2 >= img_w * 0.92) and (bh >= bw * 0.85))
        )
        tbl_nodes.append({
            "id": t["id"],
            "label": t["id"],
            "cam_box": t["box"],
            "cam_cx": cx,
            "cam_cy": gy,
            "vertical": is_vertical,
            "plan_x": t.get("plan_x"),
            "plan_y": t.get("plan_y"),
            "cx": 0.0,
            "cy": 0.0,
            "seats": [],
        })

    orphans = []
    tbl_by_id = {t["id"]: t for t in tbl_nodes}
    for ch in chairs:
        bx1, by1, bx2, by2 = ch["box"]
        scx = (bx1 + bx2) / 2.0
        scy = float(by2)
        sbw = max(24.0, float(bx2 - bx1))
        sbh = max(24.0, float(by2 - by1))
        seat_item = {
            "box": ch["box"],
            "scx": scx,
            "scy": scy,
            "bh": sbh,
            "hint_side": ch.get("hint_side", ""),
            "hint_order": ch.get("hint_order", 999.0),
        }

        # 若外部 VLM（Gemini）已給出有效語意歸屬桌號，優先沿用該桌歸屬
        hint_tid = ch.get("hint_table_id", "")
        if hint_tid and hint_tid in tbl_by_id:
            tbl_by_id[hint_tid]["seats"].append(seat_item)
            continue

        if tbl_nodes:
            # 依加權桌緣最短距離找歸屬桌子，垂直距離加權 2.2 倍避免前後平行桌互搶椅子
            best_tbl = min(
                tbl_nodes,
                key=lambda t: (
                    _point_to_box_distance(scx, scy, t["cam_box"], y_weight=2.2),
                    abs(scy - t["cam_box"][3]) * 1.8 + abs(scx - t["cam_cx"]) * 0.5,
                ),
            )
            edge_dist = _point_to_box_distance(scx, scy, best_tbl["cam_box"])
            max_reach = max(85.0, sbw * 1.4)
            if edge_dist <= max_reach:
                best_tbl["seats"].append(seat_item)
            else:
                orphans.append(seat_item)
        else:
            orphans.append(seat_item)

    # 步驟 3：若存在落在所有桌緣外的孤立椅群（白桌漏抓），依相鄰距離聚類自動補建桌子
    if orphans:
        visited = [False] * len(orphans)
        cluster_radius = max(140.0, img_w * 0.14)
        for i in range(len(orphans)):
            if visited[i]:
                continue
            queue = [i]
            visited[i] = True
            group = []
            while queue:
                cur = queue.pop(0)
                group.append(orphans[cur])
                for j in range(len(orphans)):
                    if visited[j]:
                        continue
                    if math.hypot(orphans[cur]["scx"] - orphans[j]["scx"], orphans[cur]["scy"] - orphans[j]["scy"]) <= cluster_radius:
                        visited[j] = True
                        queue.append(j)
            gx1 = min(s["box"][0] for s in group)
            gy1 = min(s["box"][1] for s in group)
            gx2 = max(s["box"][2] for s in group)
            gy2 = max(s["box"][3] for s in group)
            tbl_nodes.append({
                "id": f"T_auto_{len(tbl_nodes) + 1}",
                "label": f"T{len(tbl_nodes) + 1}",
                "cam_box": [gx1, gy1, gx2, gy2],
                "cam_cx": (gx1 + gx2) / 2.0,
                "cam_cy": (gy1 + gy2) / 2.0,
                "vertical": False,
                "cx": 0.0,
                "cy": 0.0,
                "seats": group,
            })

    # 同排一致性校正：消除同一排連續椅子中段混入鄰桌編號的問題
    _unify_contiguous_row_tables(tbl_nodes)

    # 移除沒有任何椅子歸屬的零散遠景桌框
    tbl_nodes = [t for t in tbl_nodes if t["seats"]]

    # 幾何升級 2：單目椅高反推相對景深（近大遠小補償），展開遠景壓縮與角落梯形收斂
    for t in tbl_nodes:
        hs = sorted(s["bh"] for s in t["seats"])
        med_h = hs[len(hs) // 2]
        # 高度越小代表離鏡頭越遠（front_score 越小越遠、越大越近）
        t["front_raw"] = med_h
        t["ground_y"] = sum(s["scy"] for s in t["seats"]) / len(t["seats"])
        t["ground_x"] = sum(s["scx"] for s in t["seats"]) / len(t["seats"])

    min_f = min(t["front_raw"] for t in tbl_nodes)
    max_f = max(t["front_raw"] for t in tbl_nodes)
    span_f = max(1.0, max_f - min_f)
    min_gy = min(t["ground_y"] for t in tbl_nodes)
    max_gy = max(t["ground_y"] for t in tbl_nodes)
    span_gy = max(1.0, max_gy - min_gy)

    # 若全數桌子皆具備 Gemini 直接提供的 2D 俯視座標 (plan_x, plan_y)，優先直接使用；否則走單目椅高景深反推
    use_vlm_plan = bool(tbl_nodes) and all(
        t.get("plan_x") is not None and t.get("plan_y") is not None for t in tbl_nodes
    )

    if use_vlm_plan:
        for t in tbl_nodes:
            t["cx"] = SAFE_X_MIN + 76 + (t["plan_x"] / 1000.0) * (SAFE_X_MAX - SAFE_X_MIN - 152)
            t["cy"] = SAFE_Y_MIN + 56 + (t["plan_y"] / 1000.0) * (SAFE_Y_MAX - SAFE_Y_MIN - 112)
    else:
        for t in tbl_nodes:
            depth_front = (t["front_raw"] - min_f) / span_f if len(tbl_nodes) > 1 else 0.5
            y_front = (t["ground_y"] - min_gy) / span_gy if len(tbl_nodes) > 1 else 0.5
            # 混合 60% 椅高景深 + 40% 地板 Y 位置，避免單桌遮擋導致極端跳位
            front_ratio = 0.60 * depth_front + 0.40 * y_front

            # 遠端梯形橫向展開補償（越遠離鏡頭的桌子越往外展開回真實寬度）
            x_offset_norm = (t["ground_x"] - img_w / 2.0) / (img_w / 2.0)
            unwarped_x_norm = max(-1.0, min(1.0, x_offset_norm * (1.0 + 0.35 * (1.0 - front_ratio))))
            stage_x_ratio = (unwarped_x_norm + 1.0) / 2.0

            t["cx"] = SAFE_X_MIN + 80 + stage_x_ratio * (SAFE_X_MAX - SAFE_X_MIN - 160)
            t["cy"] = SAFE_Y_MIN + 56 + front_ratio * (SAFE_Y_MAX - SAFE_Y_MIN - 112)

    # 2. 依歸屬椅子數與語意側邊（或幾何分側），計算每張 2D 桌子的實際長寬與包圍盒
    for t in tbl_nodes:
        if t["vertical"]:
            if all(s.get("hint_side") in ("left", "right") for s in t["seats"]):
                t["left_seats"] = sorted(
                    [s for s in t["seats"] if s["hint_side"] == "left"],
                    key=lambda s: (s["hint_order"], s["scy"]),
                )
                t["right_seats"] = sorted(
                    [s for s in t["seats"] if s["hint_side"] == "right"],
                    key=lambda s: (s["hint_order"], s["scy"]),
                )
            else:
                t["left_seats"], t["right_seats"] = _split_and_sort_by_axis(
                    t["seats"], t["cam_cx"], t["cam_cy"], vertical=True
                )
            rows = max(2, len(t["left_seats"]), len(t["right_seats"]))
            t["w"] = TABLE_THICKNESS
            t["h"] = max(100, rows * (chair_h + CHAIR_GAP) + 12)
            t["pad_l"] = (chair_w + 8) if t["left_seats"] else 0
            t["pad_r"] = (chair_w + 8) if t["right_seats"] else 0
            t["pad_t"] = 0
            t["pad_b"] = 0
        else:
            if all(s.get("hint_side") in ("top", "bottom") for s in t["seats"]):
                t["top_seats"] = sorted(
                    [s for s in t["seats"] if s["hint_side"] == "top"],
                    key=lambda s: (s["hint_order"], s["scx"]),
                )
                t["bot_seats"] = sorted(
                    [s for s in t["seats"] if s["hint_side"] == "bottom"],
                    key=lambda s: (s["hint_order"], s["scx"]),
                )
            else:
                t["top_seats"], t["bot_seats"] = _split_and_sort_by_axis(
                    t["seats"], t["cam_cx"], t["cam_cy"], vertical=False
                )
            cols = max(2, len(t["top_seats"]), len(t["bot_seats"]))
            t["w"] = max(110, cols * (chair_w + CHAIR_GAP) + 12)
            t["h"] = TABLE_THICKNESS
            t["pad_l"] = 0
            t["pad_r"] = 0
            t["pad_t"] = (chair_h + 8) if t["top_seats"] else 0
            t["pad_b"] = (chair_h + 8) if t["bot_seats"] else 0

        t["x"] = max(SAFE_X_MIN + t["pad_l"], min(SAFE_X_MAX - t["w"] - t["pad_r"], t["cx"] - t["w"] / 2.0))
        t["y"] = max(SAFE_Y_MIN + t["pad_t"], min(SAFE_Y_MAX - t["h"] - t["pad_b"], t["cy"] - t["h"] / 2.0))

    # 3. 確定性桌群防碰撞分離：把每桌含椅子的完整外框推開至少 14 px 走道，保證 0 重疊
    aisle_gap = 14
    for _ in range(60):
        moved = False
        for i in range(len(tbl_nodes)):
            for j in range(i + 1, len(tbl_nodes)):
                a, b = tbl_nodes[i], tbl_nodes[j]
                ax1, ay1 = a["x"] - a["pad_l"], a["y"] - a["pad_t"]
                ax2, ay2 = a["x"] + a["w"] + a["pad_r"], a["y"] + a["h"] + a["pad_b"]
                bx1, by1 = b["x"] - b["pad_l"], b["y"] - b["pad_t"]
                bx2, by2 = b["x"] + b["w"] + b["pad_r"], b["y"] + b["h"] + b["pad_b"]

                acx, acy = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
                bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                ox = ((ax2 - ax1) + (bx2 - bx1)) / 2.0 + aisle_gap - abs(bcx - acx)
                oy = ((ay2 - ay1) + (by2 - by1)) / 2.0 + aisle_gap - abs(bcy - acy)
                if ox > 0 and oy > 0:
                    moved = True
                    if ox < oy:
                        push = (1 if bcx >= acx else -1) * (ox / 2.0 + 0.5)
                        a["x"] -= push
                        b["x"] += push
                    else:
                        push = (1 if bcy >= acy else -1) * (oy / 2.0 + 0.5)
                        a["y"] -= push
                        b["y"] += push
                    for node in (a, b):
                        node["x"] = max(
                            SAFE_X_MIN + node["pad_l"],
                            min(SAFE_X_MAX - node["w"] - node["pad_r"], node["x"]),
                        )
                        node["y"] = max(
                            SAFE_Y_MIN + node["pad_t"],
                            min(SAFE_Y_MAX - node["h"] - node["pad_b"], node["y"]),
                        )
        if not moved:
            break

    # 4. 依最終 2D 平面位置（由上到下分排、同排由左到右）重新穩定編號 T1, T2, ...，確保圖面順序與編號一致
    tbl_nodes.sort(key=lambda t: (round((t["y"] + t["h"] / 2.0) / 90.0), t["x"]))
    for idx, t in enumerate(tbl_nodes, start=1):
        t["id"] = f"T{idx}"
        t["label"] = f"T{idx}"

    out_tables = []
    out_seats = []
    seat_seq = 1

    def clamp_box(raw_box):
        bx1 = max(0, min(img_w - 2, round(raw_box[0])))
        by1 = max(0, min(img_h - 2, round(raw_box[1])))
        bx2 = max(bx1 + 1, min(img_w - 1, round(raw_box[2])))
        by2 = max(by1 + 1, min(img_h - 1, round(raw_box[3])))
        return bx1, by1, bx2, by2

    for t in tbl_nodes:
        tx = round(t["x"])
        ty = round(t["y"])
        tw = round(t["w"])
        th = round(t["h"])
        out_tables.append({
            "id": f"tbl_{t['id'].lower()}",
            "shape": "rect",
            "x": tx,
            "y": ty,
            "w": tw,
            "h": th,
            "angle": 0,
            "label": t["label"],
            "has_outlet": False,
        })

        slot_num = 1
        if t["vertical"]:
            for side_list, cx_pos, angle in (
                (t["left_seats"], tx - chair_w - 6, 270),
                (t["right_seats"], tx + tw + 6, 90),
            ):
                if not side_list:
                    continue
                total_h = len(side_list) * chair_h + (len(side_list) - 1) * CHAIR_GAP
                start_y = ty + (th - total_h) / 2.0
                for idx, item in enumerate(side_list):
                    bx1, by1, bx2, by2 = clamp_box(item["box"])
                    sy = round(start_y + idx * (chair_h + CHAIR_GAP))
                    out_seats.append({
                        "id": f"S{seat_seq:02d}",
                        "label": f"{t['id']}-{slot_num}",
                        "points": [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                        "layout": {
                            "x": round(cx_pos),
                            "y": sy,
                            "table_id": t["id"],
                            "angle": angle,
                        },
                    })
                    seat_seq += 1
                    slot_num += 1
        else:
            for side_list, cy_pos, angle in (
                (t["top_seats"], ty - chair_h - 6, 0),
                (t["bot_seats"], ty + th + 6, 180),
            ):
                if not side_list:
                    continue
                total_w = len(side_list) * chair_w + (len(side_list) - 1) * CHAIR_GAP
                start_x = tx + (tw - total_w) / 2.0
                for idx, item in enumerate(side_list):
                    bx1, by1, bx2, by2 = clamp_box(item["box"])
                    sx = round(start_x + idx * (chair_w + CHAIR_GAP))
                    out_seats.append({
                        "id": f"S{seat_seq:02d}",
                        "label": f"{t['id']}-{slot_num}",
                        "points": [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]],
                        "layout": {
                            "x": sx,
                            "y": round(cy_pos),
                            "table_id": t["id"],
                            "angle": angle,
                        },
                    })
                    seat_seq += 1
                    slot_num += 1

    return out_tables, out_seats, chair_w, chair_h


def verify_zero_overlap(out_tables: list[dict], out_seats: list[dict], chair_w: int, chair_h: int) -> int:
    """驗證所有 2D 座位之間完全不重疊，回傳重疊對數（目標為 0）。"""
    overlaps = 0
    for i in range(len(out_seats)):
        a = out_seats[i]["layout"]
        for j in range(i + 1, len(out_seats)):
            b = out_seats[j]["layout"]
            if (
                a["x"] < b["x"] + chair_w
                and a["x"] + chair_w > b["x"]
                and a["y"] < b["y"] + chair_h
                and a["y"] + chair_h > b["y"]
            ):
                overlaps += 1
    return overlaps


def upload_mvp_layout(restaurant_id: str, config: dict) -> None:
    """將鎖定好的桌子與座位一次寫入 Firestore，並清除舊的殘留座位。"""
    import time
    import firebase_sync

    rest = firebase_sync.init_firebase(restaurant_id=restaurant_id)
    # 先清空舊座位（包含過去測試遺留的 live_ 座位）
    for doc in rest.collection("seats").stream():
        doc.reference.delete()

    rest.set({
        "tables": config["tables"],
        "auto_tables": [],
        "image_size": config["image_size"],
        "ref_updated_at": int(time.time()),
        "camera_status": None,
        "last_heartbeat": None,
    }, merge=True)

    for seat in config["seats"]:
        (x1, y1), _, (x2, y2), _ = seat["points"]
        rest.collection("seats").document(seat["id"]).set({
            "label": seat["label"],
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "layout": seat["layout"],
            "status": False,
        })
    print(f"已同步鎖定格局至 Firestore：restaurants/{restaurant_id}（{len(config['tables'])} 桌、{len(config['seats'])} 席）")


def parse_args():
    from seat_selector import CAMERA_ID

    parser = argparse.ArgumentParser(description="從單張空場圖、影片第 0 幀或實體 Webcam 建立鎖定版 2D 座位配置。")
    parser.add_argument("--source", type=Path, default=None, help="空場照片或測試影片路徑")
    parser.add_argument("--camera", action="store_true", help="直接從實體 Webcam 擷取一張空場畫面建圖")
    parser.add_argument("--camera-id", type=int, default=CAMERA_ID, help=f"搭配 --camera 使用的相機編號（預設 {CAMERA_ID}）")
    parser.add_argument("--frame-index", type=int, default=0, help="若為影片，擷取第幾幀作為空場基準（預設 0）")
    parser.add_argument("--model", default="yolov8m.pt", help="YOLO 偵測模型（預設 yolov8m.pt）")
    parser.add_argument("--use-gemini", action="store_true", help="改用 Gemini Vision API 進行空場語意建圖（需設定 GEMINI_API_KEY）")
    parser.add_argument("--gemini-model", default="gemini-3.5-flash-lite", help="Gemini 視覺模型名稱（預設 gemini-3.5-flash-lite）")
    parser.add_argument("--chair-conf", type=float, default=0.20, help="椅子偵測信心門檻")
    parser.add_argument("--table-conf", type=float, default=0.20, help="桌子偵測信心門檻")
    parser.add_argument("--output", type=Path, default=Path("mvp_seats.json"), help="輸出固定座位設定檔路徑")
    parser.add_argument("--ref-image", type=Path, default=None, help="同步輸出空場基準照片（供網頁實景對照視窗顯示）")
    parser.add_argument("--upload", action="store_true", help="同步將鎖定格局寫入 Firestore")
    parser.add_argument("--restaurant-id", default="ui_dev", help="Firestore 餐廳文件 ID（預設 ui_dev）")
    args = parser.parse_args()
    if not args.camera and args.source is None:
        parser.error("請指定 --source <圖片或影片> 或加上 --camera 直接由鏡頭擷取。")
    return args


def main() -> None:
    args = parse_args()
    if args.camera:
        frame = _capture_camera_frame(args.camera_id)
        source_name = f"camera_{args.camera_id}"
    else:
        frame = _load_reference_frame(args.source, args.frame_index)
        source_name = str(args.source.name)
    if args.use_gemini:
        tables, chairs, img_w, img_h = detect_empty_scene_with_gemini(frame, args.gemini_model)
    else:
        tables, chairs, img_w, img_h = detect_empty_scene(frame, args.model, args.chair_conf, args.table_conf)
    out_tables, out_seats, chair_w, chair_h = build_2d_floorplan(tables, chairs, img_w, img_h)
    overlaps = verify_zero_overlap(out_tables, out_seats, chair_w, chair_h)

    config = {
        "version": 1,
        "source": source_name,
        "image_size": {"width": img_w, "height": img_h},
        "tables": out_tables,
        "seats": out_seats,
    }
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.ref_image is not None:
        args.ref_image.parent.mkdir(parents=True, exist_ok=True)
        ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok_jpg:
            args.ref_image.write_bytes(buf.tobytes())
    print(f"建圖完成：{args.output}（解析度 {img_w}x{img_h}，{len(out_tables)} 張桌、{len(out_seats)} 張椅，2D 重疊數={overlaps}）")

    if args.upload:
        upload_mvp_layout(args.restaurant_id, config)


if __name__ == "__main__":
    import sys

    try:
        main()
    except Exception as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        raise SystemExit(1)
