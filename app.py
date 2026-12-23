import json
import os
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from tracker.tracker import Tracker
from utils.player_stats import PlayerStatsCalculator

MODEL_PATH = "models/best.pt"
UPLOAD_DIR = os.path.join("output_data", "uploads")
RESULT_DIR = os.path.join("output_data", "live_results")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

print(f"Đang nạp model {MODEL_PATH}...")
TRACKER = Tracker(MODEL_PATH)
TRACKER_LOCK = threading.Lock()
SESSIONS: dict[str, dict] = {}

HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Football Player Detection &amp; Tracking (Live)</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 20px 16px;
    }
    .container {
      width: 100%;
      max-width: 1320px;
      background: #1e293b;
      border: 1px solid #334155;
      border-radius: 16px;
      padding: 22px;
      box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
    }
    h1 {
      font-size: 1.45rem;
      font-weight: 700;
      margin-bottom: 6px;
      color: #f8fafc;
    }
    .subtitle {
      color: #94a3b8;
      font-size: 0.9rem;
      margin-bottom: 18px;
    }
    .controls {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-bottom: 16px;
    }
    input[type="file"] { display: none; }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 18px;
      border-radius: 10px;
      border: none;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.1s ease, opacity 0.15s ease, background 0.15s ease;
      text-decoration: none;
    }
    .btn:active { transform: scale(0.98); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: #3b82f6; color: #fff; }
    .btn-primary:hover:not(:disabled) { background: #2563eb; }
    .btn-danger { background: #ef4444; color: #fff; }
    .btn-danger:hover:not(:disabled) { background: #dc2626; }
    .btn-success { background: #10b981; color: #fff; }
    .btn-success:hover:not(:disabled) { background: #059669; }
    .filename {
      color: #cbd5e1;
      font-size: 0.88rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 340px;
    }
    .progress-wrap {
      width: 100%;
      height: 9px;
      background: #0f172a;
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 14px;
    }
    .progress-bar {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #3b82f6, #10b981);
      transition: width 0.2s ease;
    }
    .stats {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 18px;
    }
    .stat-card {
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 10px 14px;
    }
    .stat-label { font-size: 0.76rem; color: #94a3b8; margin-bottom: 4px; }
    .stat-value { font-size: 1.08rem; font-weight: 700; color: #f8fafc; }

    .main-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.85fr) minmax(300px, 1fr);
      gap: 16px;
      align-items: start;
    }
    @media (max-width: 960px) {
      .main-grid { grid-template-columns: 1fr; }
    }

    .viewer {
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #020617;
      border: 1px solid #334155;
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      position: relative;
    }
    .viewer img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: none;
    }
    .placeholder {
      color: #64748b;
      text-align: center;
      padding: 20px;
      font-size: 0.96rem;
    }

    .panel {
      background: #0f172a;
      border: 1px solid #334155;
      border-radius: 12px;
      display: flex;
      flex-direction: column;
      max-height: 540px;
      overflow: hidden;
    }
    .panel-header {
      padding: 12px 14px;
      border-bottom: 1px solid #334155;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .panel-title {
      font-size: 0.95rem;
      font-weight: 700;
      color: #f8fafc;
    }
    .sort-group {
      display: flex;
      gap: 4px;
    }
    .sort-btn {
      background: #1e293b;
      color: #94a3b8;
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 4px 8px;
      font-size: 0.75rem;
      font-weight: 600;
      cursor: pointer;
    }
    .sort-btn.active {
      background: #3b82f6;
      color: #fff;
      border-color: #3b82f6;
    }
    .table-wrap {
      overflow-y: auto;
      flex: 1;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }
    thead th {
      position: sticky;
      top: 0;
      background: #1e293b;
      color: #94a3b8;
      font-weight: 600;
      text-align: left;
      padding: 9px 12px;
      border-bottom: 1px solid #334155;
      font-size: 0.78rem;
    }
    thead th.num, tbody td.num { text-align: right; }
    tbody td {
      padding: 8px 12px;
      border-bottom: 1px solid #1e293b;
      color: #e2e8f0;
    }
    tbody tr.has-ball {
      background: rgba(16, 185, 129, 0.16);
    }
    tbody tr.has-ball td {
      color: #6ee7b7;
      font-weight: 600;
    }
    .id-badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-weight: 700;
    }
    .empty-row {
      text-align: center;
      color: #64748b;
      padding: 24px 12px;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>⚽ Football Player Detection &amp; Tracking (BoT-SORT Live)</h1>
    <p class="subtitle">Tải video lên để xem tracking trực tiếp cùng quãng đường chạy (m) và số lần chạm bóng của từng cầu thủ theo thời gian thực.</p>

    <div class="controls">
      <label for="videoInput" class="btn btn-primary" id="uploadBtn">📁 Chọn Video để Upload</label>
      <input type="file" id="videoInput" accept="video/*,.mp4,.avi,.mov,.mkv" />
      <button class="btn btn-danger" id="stopBtn" disabled>⏹ Dừng</button>
      <a class="btn btn-success" id="downloadBtn" style="display:none;" download>⬇ Tải video kết quả</a>
      <span class="filename" id="fileLabel">Chưa chọn video nào</span>
    </div>

    <div class="progress-wrap"><div class="progress-bar" id="progressBar"></div></div>

    <div class="stats">
      <div class="stat-card">
        <div class="stat-label">Trạng thái</div>
        <div class="stat-value" id="statState">Sẵn sàng</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tiến độ Frame</div>
        <div class="stat-value" id="statFrame">0 / 0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Cầu thủ (frame hiện tại)</div>
        <div class="stat-value" id="statPlayers">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tổng chạm bóng</div>
        <div class="stat-value" id="statTouches">0</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tổng quãng đường</div>
        <div class="stat-value" id="statTotalDist">0.0 m</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Tốc độ xử lý</div>
        <div class="stat-value" id="statFps">0.0 FPS</div>
      </div>
    </div>

    <div class="main-grid">
      <div class="viewer">
        <img id="streamImg" alt="Live Tracking Stream" />
        <div class="placeholder" id="placeholder">Nhấn <b>"Chọn Video để Upload"</b> để bắt đầu xem kết quả và thống kê trực tiếp.</div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">📊 Thông số cầu thủ (Live)</span>
          <div class="sort-group">
            <button class="sort-btn active" data-sort="touches">Chạm bóng</button>
            <button class="sort-btn" data-sort="distance">Quãng đường</button>
            <button class="sort-btn" data-sort="id">ID</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Cầu thủ</th>
                <th class="num">Quãng đường (m)</th>
                <th class="num">Chạm bóng</th>
              </tr>
            </thead>
            <tbody id="statsBody">
              <tr><td colspan="3" class="empty-row">Chưa có dữ liệu thống kê</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <script>
    const videoInput = document.getElementById('videoInput');
    const stopBtn = document.getElementById('stopBtn');
    const downloadBtn = document.getElementById('downloadBtn');
    const fileLabel = document.getElementById('fileLabel');
    const streamImg = document.getElementById('streamImg');
    const placeholder = document.getElementById('placeholder');
    const progressBar = document.getElementById('progressBar');
    const statState = document.getElementById('statState');
    const statFrame = document.getElementById('statFrame');
    const statPlayers = document.getElementById('statPlayers');
    const statTouches = document.getElementById('statTouches');
    const statTotalDist = document.getElementById('statTotalDist');
    const statFps = document.getElementById('statFps');
    const statsBody = document.getElementById('statsBody');
    const sortButtons = document.querySelectorAll('.sort-btn');

    let currentSessionId = null;
    let pollTimer = null;
    let currentSort = 'touches';
    let lastPlayerStats = [];

    sortButtons.forEach((btn) => {
      btn.addEventListener('click', () => {
        sortButtons.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        currentSort = btn.dataset.sort;
        renderStatsTable(lastPlayerStats);
      });
    });

    function renderStatsTable(rows) {
      if (!rows || rows.length === 0) {
        statsBody.innerHTML = '<tr><td colspan="3" class="empty-row">Đang chờ dữ liệu...</td></tr>';
        return;
      }
      const sorted = [...rows].sort((a, b) => {
        if (currentSort === 'distance') {
          return (b.distance_m - a.distance_m) || (b.touches - a.touches) || (a.id - b.id);
        }
        if (currentSort === 'id') {
          return a.id - b.id;
        }
        return (b.touches - a.touches) || (b.distance_m - a.distance_m) || (a.id - b.id);
      });

      statsBody.innerHTML = sorted.map((r) => `
        <tr class="${r.has_ball ? 'has-ball' : ''}">
          <td><span class="id-badge">ID #${r.id}${r.has_ball ? ' ⚽' : ''}</span></td>
          <td class="num">${r.distance_m.toFixed(1)} m</td>
          <td class="num">${r.touches}</td>
        </tr>
      `).join('');
    }

    function stopPolling() {
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    }

    async function stopCurrentSession() {
      if (!currentSessionId) return;
      try {
        await fetch('/stop?id=' + encodeURIComponent(currentSessionId), { method: 'POST' });
      } catch (e) {}
    }

    videoInput.addEventListener('change', async () => {
      const file = videoInput.files[0];
      if (!file) return;

      await stopCurrentSession();
      stopPolling();

      fileLabel.textContent = file.name;
      statState.textContent = 'Đang tải lên...';
      progressBar.style.width = '0%';
      downloadBtn.style.display = 'none';
      stopBtn.disabled = true;
      lastPlayerStats = [];
      renderStatsTable([]);

      try {
        const resp = await fetch('/upload', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/octet-stream',
            'X-Filename': encodeURIComponent(file.name)
          },
          body: file
        });
        if (!resp.ok) throw new Error('Upload thất bại');
        const data = await resp.json();
        currentSessionId = data.session_id;

        placeholder.style.display = 'none';
        streamImg.style.display = 'block';
        streamImg.src = '/stream?id=' + encodeURIComponent(currentSessionId) + '&t=' + Date.now();
        stopBtn.disabled = false;
        statState.textContent = 'Đang chạy trực tiếp...';

        pollTimer = setInterval(async () => {
          if (!currentSessionId) return;
          try {
            const sResp = await fetch('/status?id=' + encodeURIComponent(currentSessionId));
            if (!sResp.ok) return;
            const s = await sResp.json();
            statFrame.textContent = s.frame + ' / ' + s.total_frames;
            statPlayers.textContent = s.players;
            statTouches.textContent = s.total_touches ?? 0;
            statTotalDist.textContent = (s.total_distance_m ?? 0).toFixed(1) + ' m';
            statFps.textContent = s.fps.toFixed(1) + ' FPS';

            lastPlayerStats = s.player_stats || [];
            renderStatsTable(lastPlayerStats);

            if (s.total_frames > 0) {
              const pct = Math.min(100, (s.frame / s.total_frames) * 100);
              progressBar.style.width = pct.toFixed(1) + '%';
            }
            if (s.state === 'done') {
              statState.textContent = 'Hoàn tất';
              stopBtn.disabled = true;
              downloadBtn.href = '/download?id=' + encodeURIComponent(currentSessionId);
              downloadBtn.style.display = 'inline-flex';
              stopPolling();
            } else if (s.state === 'stopped') {
              statState.textContent = 'Đã dừng';
              stopBtn.disabled = true;
              if (s.output_ready) {
                downloadBtn.href = '/download?id=' + encodeURIComponent(currentSessionId);
                downloadBtn.style.display = 'inline-flex';
              }
              stopPolling();
            } else if (s.state === 'error') {
              statState.textContent = 'Lỗi xử lý';
              stopBtn.disabled = true;
              stopPolling();
            }
          } catch (e) {}
        }, 400);
      } catch (err) {
        statState.textContent = 'Lỗi upload';
        alert('Không thể upload video: ' + err.message);
      } finally {
        videoInput.value = '';
      }
    });

    stopBtn.addEventListener('click', async () => {
      stopBtn.disabled = true;
      await stopCurrentSession();
      statState.textContent = 'Đang dừng...';
    });
  </script>
</body>
</html>
"""


class LiveTrackingHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        session_id = params.get("id", [""])[0]
        session = SESSIONS.get(session_id)

        if parsed.path == "/status":
            if not session:
                self._send_json({"error": "session not found"}, 404)
                return
            self._send_json({
                "state": session["state"],
                "frame": session["frame"],
                "total_frames": session["total_frames"],
                "players": session["players"],
                "fps": session["fps"],
                "output_ready": session["output_ready"],
                "total_touches": session["total_touches"],
                "total_distance_m": session["total_distance_m"],
                "ball_holder": session["ball_holder"],
                "player_stats": session["player_stats"],
            })
            return

        if parsed.path == "/download":
            if not session or not os.path.exists(session["output_path"]):
                self.send_error(404, "Output video not found")
                return
            out_path = session["output_path"]
            file_size = os.path.getsize(out_path)
            self.send_response(200)
            self.send_header("Content-Type", "video/x-msvideo")
            self.send_header("Content-Disposition", f'attachment; filename="tracked_{session_id[:8]}.avi"')
            self.send_header("Content-Length", str(file_size))
            self.end_headers()
            with open(out_path, "rb") as f:
                while chunk := f.read(65536):
                    self.wfile.write(chunk)
            return

        if parsed.path == "/stream":
            if not session:
                self.send_error(404, "Session not found")
                return
            self._stream_video(session)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/upload":
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length <= 0:
                self._send_json({"error": "Empty body"}, 400)
                return

            raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "video.mp4"))
            ext = os.path.splitext(raw_name)[1] or ".mp4"
            session_id = uuid.uuid4().hex
            input_path = os.path.join(UPLOAD_DIR, f"{session_id}{ext}")
            output_path = os.path.join(RESULT_DIR, f"tracked_{session_id}.avi")

            remaining = content_length
            with open(input_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)

            SESSIONS[session_id] = {
                "input_path": input_path,
                "output_path": output_path,
                "state": "ready",
                "frame": 0,
                "total_frames": 0,
                "players": 0,
                "fps": 0.0,
                "total_touches": 0,
                "total_distance_m": 0.0,
                "ball_holder": None,
                "player_stats": [],
                "stop_event": threading.Event(),
                "output_ready": False,
            }
            self._send_json({"session_id": session_id})
            return

        if parsed.path == "/stop":
            session_id = params.get("id", [""])[0]
            session = SESSIONS.get(session_id)
            if session:
                session["stop_event"].set()
            self._send_json({"ok": True})
            return

        self.send_error(404, "Not found")

    def _stream_video(self, session: dict):
        cap = cv2.VideoCapture(session["input_path"])
        if not cap.isOpened():
            session["state"] = "error"
            self.send_error(500, "Cannot open video")
            return

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        session["total_frames"] = total_frames
        session["state"] = "running"

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(session["output_path"], fourcc, fps_in, (width, height))
        stats_calc = PlayerStatsCalculator(fps=fps_in)

        self.send_response(200)
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        try:
            with TRACKER_LOCK:
                TRACKER.reset_trackers(frame_rate=int(round(fps_in)))
                frame_idx = 0
                while not session["stop_event"].is_set():
                    t0 = time.perf_counter()
                    ret, frame = cap.read()
                    if not ret:
                        break

                    annotated, frame_tracks = TRACKER.process_frame(frame)
                    stats_summary = stats_calc.update(frame, frame_tracks)
                    writer.write(annotated)

                    # Resize preview if > 1280px wide for smooth browser streaming
                    preview = annotated
                    if width > 1280:
                        scale = 1280 / width
                        preview = cv2.resize(annotated, (1280, int(height * scale)))

                    ok, jpeg = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if not ok:
                        continue

                    frame_idx += 1
                    dt = max(time.perf_counter() - t0, 1e-6)
                    session["frame"] = frame_idx
                    session["players"] = len(frame_tracks["player"])
                    session["fps"] = 1.0 / dt
                    session["total_touches"] = stats_summary["total_touches"]
                    session["total_distance_m"] = stats_summary["total_distance_m"]
                    session["ball_holder"] = stats_summary["ball_holder"]
                    session["player_stats"] = stats_summary["player_stats"]

                    jpg_bytes = jpeg.tobytes()
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg_bytes)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(header + jpg_bytes + b"\r\n")
                    self.wfile.flush()

            session["output_ready"] = session["frame"] > 0
            session["state"] = "stopped" if session["stop_event"].is_set() else "done"
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            session["output_ready"] = session["frame"] > 0
            session["state"] = "stopped"
        except Exception:
            session["state"] = "error"
        finally:
            cap.release()
            writer.release()


def main():
    host = "127.0.0.1"
    port = 8000
    server = ThreadingHTTPServer((host, port), LiveTrackingHandler)
    print(f"Mở trình duyệt tại: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
