r"""本機影片上傳與辨識控制服務（供 Seat_Detection_Web 管理員介面呼叫）。

啟動方式：
    .\.venv\Scripts\python.exe web_runner.py

預設監聽 http://127.0.0.1:8001，提供：
    GET  /api/status  回傳目前是否正在辨識、檔名與目標 restaurant_id
    POST /api/upload  接收 .mp4 影片並啟動 main.py 背景辨識與 Firestore 同步
    POST /api/stop    優雅停止目前的辨識程序並清理本次 live_ 雲端座位
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "temp_uploads"
PREVIEW_FILE = UPLOAD_DIR / "preview.jpg"
REF_IMAGE_FILE = UPLOAD_DIR / "reference_frame.jpg"
MVP_SEATS_FILE = UPLOAD_DIR / "active_mvp_seats.json"
DEFAULT_SEATS_FILE = BASE_DIR / "mvp_seats.json"
MAIN_SCRIPT = BASE_DIR / "main.py"
INIT_SCRIPT = BASE_DIR / "init_mvp_layout.py"
HOST = "127.0.0.1"
PORT = 8001
MAX_UPLOAD_BYTES = 300 * 1024 * 1024  # 300 MB
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DetectionManager:
    """管理單一 main.py 辨識子行程與優雅停止生命週期。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stop_file: Path | None = None
        self._filename: str | None = None
        self._restaurant_id: str | None = None
        self._started_at: int | None = None
        self._last_error: str | None = None

    def _refresh_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            rc = self._proc.returncode
            if rc != 0:
                self._last_error = f"辨識程序異常結束（exit code {rc}），請查看終端機訊息。"
            self._cleanup_stop_file_locked()
            self._proc = None

    def _cleanup_stop_file_locked(self) -> None:
        if self._stop_file is not None and self._stop_file.exists():
            try:
                self._stop_file.unlink()
            except OSError:
                pass
        self._stop_file = None

    def status(self) -> dict[str, object]:
        with self._lock:
            self._refresh_locked()
            running = self._proc is not None
            return {
                "running": running,
                "filename": self._filename if running else None,
                "restaurant_id": self._restaurant_id if running else None,
                "started_at": self._started_at if running else None,
                "last_error": self._last_error,
            }

    def stop(self) -> dict[str, object]:
        with self._lock:
            self._refresh_locked()
            proc = self._proc
            stop_file = self._stop_file
            if proc is None:
                return self._status_dict_locked()
            if stop_file is not None:
                stop_file.write_text("stop\n", encoding="utf-8")

        # 鎖外等待 main.py 優雅結束（清理 Firestore live_ 座位）
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()

        with self._lock:
            self._cleanup_stop_file_locked()
            if PREVIEW_FILE.exists():
                try:
                    PREVIEW_FILE.unlink()
                except OSError:
                    pass
            self._proc = None
            self._last_error = None
            return self._status_dict_locked()

    def _status_dict_locked(self) -> dict[str, object]:
        running = self._proc is not None
        return {
            "running": running,
            "filename": self._filename if running else None,
            "restaurant_id": self._restaurant_id if running else None,
            "started_at": self._started_at if running else None,
            "last_error": self._last_error,
        }

    def start_video(
        self,
        video_path: Path,
        display_name: str,
        restaurant_id: str,
        chair_conf: float = 0.25,
        loop: bool = True,
        headless: bool = False,
        reinit: bool = False,
        use_gemini: bool = False,
        gemini_api_key: str = "",
    ) -> dict[str, object]:
        # 若已有進行中的辨識，先優雅停止
        self.stop()

        with self._lock:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            stop_file = UPLOAD_DIR / f"stop_{int(time.time() * 1000)}.flag"
            if stop_file.exists():
                stop_file.unlink()

            # 決定沿用既有固定座位檔（保留網頁微調好的 2D 排版與座號），或重新執行空場建圖
            seats_file: Path | None = None
            if not reinit:
                for candidate in (MVP_SEATS_FILE, DEFAULT_SEATS_FILE):
                    if candidate.is_file():
                        seats_file = candidate
                        break

            # 若影片解析度與既有座位檔不符，仍需重新建圖避免 main.py 解析度報錯
            if seats_file is not None:
                try:
                    import cv2

                    cfg = json.loads(seats_file.read_text(encoding="utf-8"))
                    cfg_w = cfg.get("image_size", {}).get("width")
                    cfg_h = cfg.get("image_size", {}).get("height")
                    cap_chk = cv2.VideoCapture(str(video_path))
                    vid_w = int(cap_chk.get(cv2.CAP_PROP_FRAME_WIDTH))
                    vid_h = int(cap_chk.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cap_chk.release()
                    if (vid_w, vid_h) != (cfg_w, cfg_h):
                        print(f"[web_runner] 影片解析度 {vid_w}x{vid_h} 與既有設定 {cfg_w}x{cfg_h} 不符，自動重新建圖。")
                        seats_file = None
                except Exception:
                    seats_file = None

            if seats_file is None:
                # 階段 1：從影片第 0 幀空場畫面一次鎖定 2D 桌椅佈局並上傳 Firestore
                chair_model = str(BASE_DIR / "yolov8m.pt") if (BASE_DIR / "yolov8m.pt").is_file() else "yolov8n.pt"
                init_cmd = [
                    sys.executable,
                    str(INIT_SCRIPT),
                    "--source",
                    str(video_path),
                    "--model",
                    chair_model,
                    "--chair-conf",
                    str(chair_conf),
                    "--output",
                    str(MVP_SEATS_FILE),
                    "--ref-image",
                    str(REF_IMAGE_FILE),
                    "--upload",
                    "--restaurant-id",
                    restaurant_id,
                ]
                if use_gemini:
                    init_cmd.append("--use-gemini")
                sub_env = os.environ.copy()
                if gemini_api_key:
                    sub_env["GEMINI_API_KEY"] = gemini_api_key
                print(f"[web_runner] 空場單幀建圖：{' '.join(init_cmd)}")
                init_res = subprocess.run(init_cmd, cwd=str(BASE_DIR), env=sub_env, capture_output=True, text=True)
                if init_res.returncode != 0:
                    raw_err = (init_res.stderr or init_res.stdout or "空場建圖失敗").strip()
                    last_line = [ln.strip() for ln in raw_err.splitlines() if ln.strip()][-1]
                    self._last_error = f"空場單幀建圖失敗：{last_line[:220]}"
                    return self._status_dict_locked()
                print(init_res.stdout.strip())
                seats_file = MVP_SEATS_FILE
            else:
                print(f"[web_runner] 保留既有雲端 2D 排版與座號，沿用固定座位檔：{seats_file.name}")

            # 階段 2：以固定座位模式啟動 main.py，僅更新占用狀態（不覆寫已儲存之 2D layout 與 label）
            cmd = [
                sys.executable,
                str(MAIN_SCRIPT),
                "--seats",
                str(seats_file),
                "--video",
                str(video_path),
                "--restaurant-id",
                restaurant_id,
                "--stop-file",
                str(stop_file),
                "--preview-file",
                str(PREVIEW_FILE),
            ]
            if loop:
                cmd.append("--loop")
            if headless:
                cmd.append("--headless")

            print(f"[web_runner] 啟動辨識：{' '.join(cmd)}")
            self._proc = subprocess.Popen(cmd, cwd=str(BASE_DIR))
            self._stop_file = stop_file
            self._filename = display_name
            self._restaurant_id = restaurant_id
            self._started_at = int(time.time())
            self._last_error = None
            return self._status_dict_locked()

    def build_from_image(
        self,
        image_path: Path,
        display_name: str,
        restaurant_id: str,
        chair_conf: float = 0.20,
        use_gemini: bool = False,
        gemini_api_key: str = "",
    ) -> dict[str, object]:
        """針對單張空場照片執行一次建圖並同步至 Firestore（供快速測試不同場地圖）。"""
        self.stop()
        with self._lock:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            chair_model = str(BASE_DIR / "yolov8m.pt") if (BASE_DIR / "yolov8m.pt").is_file() else "yolov8n.pt"
            init_cmd = [
                sys.executable,
                str(INIT_SCRIPT),
                "--source",
                str(image_path),
                "--model",
                chair_model,
                "--chair-conf",
                str(chair_conf),
                "--output",
                str(MVP_SEATS_FILE),
                "--ref-image",
                str(REF_IMAGE_FILE),
                "--upload",
                "--restaurant-id",
                restaurant_id,
            ]
            if use_gemini:
                init_cmd.append("--use-gemini")
            sub_env = os.environ.copy()
            if gemini_api_key:
                sub_env["GEMINI_API_KEY"] = gemini_api_key
            print(f"[web_runner] 單圖建圖測試：{' '.join(init_cmd)}")
            init_res = subprocess.run(init_cmd, cwd=str(BASE_DIR), env=sub_env, capture_output=True, text=True)
            if init_res.returncode != 0:
                raw_err = (init_res.stderr or init_res.stdout or "單圖建圖失敗").strip()
                last_line = [ln.strip() for ln in raw_err.splitlines() if ln.strip()][-1]
                self._last_error = f"單圖建圖失敗：{last_line[:220]}"
                return self._status_dict_locked()
            summary = "｜".join(line.strip() for line in init_res.stdout.splitlines() if line.strip())
            print(summary)
            self._last_error = None
            return {
                **self._status_dict_locked(),
                "image_loaded": True,
                "filename": display_name,
                "restaurant_id": restaurant_id,
                "summary": summary,
            }

    def init_from_camera(
        self,
        restaurant_id: str,
        camera_id: int = 1,
        chair_conf: float = 0.20,
        use_gemini: bool = False,
        gemini_api_key: str = "",
    ) -> dict[str, object]:
        """從實體 Webcam（Iriun）擷取一張空場畫面建圖並同步至 Firestore。"""
        self.stop()
        with self._lock:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            chair_model = str(BASE_DIR / "yolov8m.pt") if (BASE_DIR / "yolov8m.pt").is_file() else "yolov8n.pt"
            init_cmd = [
                sys.executable,
                str(INIT_SCRIPT),
                "--camera",
                "--camera-id",
                str(camera_id),
                "--model",
                chair_model,
                "--chair-conf",
                str(chair_conf),
                "--output",
                str(MVP_SEATS_FILE),
                "--ref-image",
                str(REF_IMAGE_FILE),
                "--upload",
                "--restaurant-id",
                restaurant_id,
            ]
            if use_gemini:
                init_cmd.append("--use-gemini")
            sub_env = os.environ.copy()
            if gemini_api_key:
                sub_env["GEMINI_API_KEY"] = gemini_api_key
            print(f"[web_runner] 實體鏡頭空場建圖：{' '.join(init_cmd)}")
            init_res = subprocess.run(init_cmd, cwd=str(BASE_DIR), env=sub_env, capture_output=True, text=True)
            if init_res.returncode != 0:
                raw_err = (init_res.stderr or init_res.stdout or "鏡頭建圖失敗").strip()
                last_line = [ln.strip() for ln in raw_err.splitlines() if ln.strip()][-1]
                self._last_error = f"鏡頭空場建圖失敗：{last_line[:220]}"
                return self._status_dict_locked()
            summary = "｜".join(line.strip() for line in init_res.stdout.splitlines() if line.strip())
            print(summary)
            self._last_error = None
            return {
                **self._status_dict_locked(),
                "image_loaded": True,
                "filename": f"Webcam #{camera_id}",
                "restaurant_id": restaurant_id,
                "summary": summary,
            }

    def start_camera(
        self,
        restaurant_id: str,
        camera_id: int = 1,
        headless: bool = False,
        reinit: bool = False,
        use_gemini: bool = False,
        gemini_api_key: str = "",
    ) -> dict[str, object]:
        """以固定座位模式啟動實體 Webcam（Iriun）即時辨識。"""
        self.stop()
        with self._lock:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            stop_file = UPLOAD_DIR / f"stop_{int(time.time() * 1000)}.flag"
            if stop_file.exists():
                stop_file.unlink()

            seats_file: Path | None = None
            if not reinit:
                for candidate in (MVP_SEATS_FILE, DEFAULT_SEATS_FILE):
                    if candidate.is_file():
                        seats_file = candidate
                        break

            if seats_file is None:
                chair_model = str(BASE_DIR / "yolov8m.pt") if (BASE_DIR / "yolov8m.pt").is_file() else "yolov8n.pt"
                init_cmd = [
                    sys.executable,
                    str(INIT_SCRIPT),
                    "--camera",
                    "--camera-id",
                    str(camera_id),
                    "--model",
                    chair_model,
                    "--output",
                    str(MVP_SEATS_FILE),
                    "--ref-image",
                    str(REF_IMAGE_FILE),
                    "--upload",
                    "--restaurant-id",
                    restaurant_id,
                ]
                if use_gemini:
                    init_cmd.append("--use-gemini")
                sub_env = os.environ.copy()
                if gemini_api_key:
                    sub_env["GEMINI_API_KEY"] = gemini_api_key
                print(f"[web_runner] 鏡頭啟動前先空場建圖：{' '.join(init_cmd)}")
                init_res = subprocess.run(init_cmd, cwd=str(BASE_DIR), env=sub_env, capture_output=True, text=True)
                if init_res.returncode != 0:
                    raw_err = (init_res.stderr or init_res.stdout or "鏡頭建圖失敗").strip()
                    last_line = [ln.strip() for ln in raw_err.splitlines() if ln.strip()][-1]
                    self._last_error = f"鏡頭空場建圖失敗：{last_line[:220]}"
                    return self._status_dict_locked()
                seats_file = MVP_SEATS_FILE

            cmd = [
                sys.executable,
                str(MAIN_SCRIPT),
                "--seats",
                str(seats_file),
                "--restaurant-id",
                restaurant_id,
                "--stop-file",
                str(stop_file),
                "--preview-file",
                str(PREVIEW_FILE),
            ]
            if headless:
                cmd.append("--headless")

            print(f"[web_runner] 啟動實體鏡頭即時辨識：{' '.join(cmd)}")
            self._proc = subprocess.Popen(cmd, cwd=str(BASE_DIR))
            self._stop_file = stop_file
            self._filename = f"Webcam #{camera_id}"
            self._restaurant_id = restaurant_id
            self._started_at = int(time.time())
            self._last_error = None
            return self._status_dict_locked()


MANAGER = DetectionManager()


def sanitize_filename(raw_name: str) -> str:
    base = Path(raw_name).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", base).strip("._")
    if not cleaned:
        cleaned = "uploaded_video.mp4"
    if "." not in cleaned:
        cleaned += ".mp4"
    return cleaned


class RunnerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        print(f"[web_runner] {self.address_string()} - {format % args}")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Gemini-Api-Key")

    def _send_json(self, code: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/status":
            self._send_json(200, MANAGER.status())
            return
        if parsed.path == "/api/reference.jpg":
            if not REF_IMAGE_FILE.is_file():
                self._send_json(404, {"error": "尚未產生空場基準圖。"})
                return
            data = REF_IMAGE_FILE.read_bytes()
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/preview.mjpg":
            self.send_response(200)
            self._send_cors_headers()
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_mtime = 0.0
            try:
                while MANAGER.status()["running"]:
                    if PREVIEW_FILE.exists():
                        try:
                            stat = PREVIEW_FILE.stat()
                            if stat.st_mtime != last_mtime and stat.st_size > 0:
                                data = PREVIEW_FILE.read_bytes()
                                last_mtime = stat.st_mtime
                                header = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
                                )
                                self.wfile.write(header + data + b"\r\n")
                                self.wfile.flush()
                        except OSError:
                            pass
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/stop":
            self._send_json(200, MANAGER.stop())
            return

        if parsed.path in ("/api/camera/init", "/api/camera/start"):
            params = urllib.parse.parse_qs(parsed.query)
            restaurant_id = (params.get("restaurant_id") or ["ui_dev"])[0].strip() or "ui_dev"
            headless = (params.get("headless") or ["0"])[0] == "1"
            reinit = (params.get("reinit") or ["0"])[0] == "1"
            use_gemini = (params.get("use_gemini") or ["0"])[0] == "1"
            gemini_api_key = (self.headers.get("X-Gemini-Api-Key") or "").strip()
            try:
                camera_id = int((params.get("camera_id") or ["1"])[0])
            except ValueError:
                camera_id = 1
            if parsed.path == "/api/camera/init":
                status = MANAGER.init_from_camera(
                    restaurant_id=restaurant_id,
                    camera_id=camera_id,
                    use_gemini=use_gemini,
                    gemini_api_key=gemini_api_key,
                )
            else:
                status = MANAGER.start_camera(
                    restaurant_id=restaurant_id,
                    camera_id=camera_id,
                    headless=headless,
                    reinit=reinit,
                    use_gemini=use_gemini,
                    gemini_api_key=gemini_api_key,
                )
            self._send_json(200, status)
            return

        if parsed.path == "/api/upload":
            params = urllib.parse.parse_qs(parsed.query)
            raw_name = (params.get("filename") or ["uploaded_video.mp4"])[0]
            restaurant_id = (params.get("restaurant_id") or ["ui_dev"])[0].strip() or "ui_dev"
            loop = (params.get("loop") or ["1"])[0] != "0"
            headless = (params.get("headless") or ["0"])[0] == "1"
            reinit = (params.get("reinit") or ["0"])[0] == "1"
            use_gemini = (params.get("use_gemini") or ["0"])[0] == "1"
            gemini_api_key = (self.headers.get("X-Gemini-Api-Key") or "").strip()
            try:
                chair_conf = float((params.get("chair_conf") or ["0.20"])[0])
                if not 0 < chair_conf <= 1:
                    raise ValueError
            except ValueError:
                self._send_json(400, {"error": "chair_conf 必須介於 0 與 1 之間。"})
                return

            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length <= 0:
                self._send_json(400, {"error": "未收到影片內容。"})
                return
            if content_length > MAX_UPLOAD_BYTES:
                self._send_json(413, {"error": "影片大小超過 300 MB 上限。"})
                return

            safe_name = sanitize_filename(raw_name)
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            saved_path = UPLOAD_DIR / f"{int(time.time())}_{safe_name}"

            remaining = content_length
            with saved_path.open("wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)

            if saved_path.suffix.lower() in IMAGE_EXTS:
                status = MANAGER.build_from_image(
                    image_path=saved_path,
                    display_name=safe_name,
                    restaurant_id=restaurant_id,
                    chair_conf=chair_conf,
                    use_gemini=use_gemini,
                    gemini_api_key=gemini_api_key,
                )
            else:
                status = MANAGER.start_video(
                    video_path=saved_path,
                    display_name=safe_name,
                    restaurant_id=restaurant_id,
                    chair_conf=chair_conf,
                    loop=loop,
                    headless=headless,
                    reinit=reinit,
                    use_gemini=use_gemini,
                    gemini_api_key=gemini_api_key,
                )
            self._send_json(200, status)
            return

        self._send_json(404, {"error": "Not found"})


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), RunnerHandler)
    print(f"本機影片辨識服務已啟動：http://{HOST}:{PORT}")
    print("請在網頁切換至「管理員模式」即可上傳 .mp4 進行即時辨識。按 Ctrl + C 結束。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在關閉服務並清理執行中的辨識程序...")
    finally:
        MANAGER.stop()
        server.server_close()


if __name__ == "__main__":
    main()
