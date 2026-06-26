#!/usr/bin/env python3
import argparse
import html
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


CAMERAS = {
    "base": "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._HD_USB_CAMERA_HD_USB_CAMERA-video-index0",
    "wrist": "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Dabai_DC1_CC1T353006S-video-index0",
}


class CameraStream:
    def __init__(self, name: str, path: str, width: int, height: int, fps: int):
        self.name = name
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.lock = threading.Lock()
        self.jpeg = None
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)

    def _open(self):
        cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def _loop(self):
        interval = 1.0 / max(self.fps, 1)
        cap = self._open()
        while self.running:
            if not cap.isOpened():
                cap.release()
                time.sleep(0.5)
                cap = self._open()
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                time.sleep(0.2)
                cap = self._open()
                continue

            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self.lock:
                    self.jpeg = encoded.tobytes()
            time.sleep(interval)
        cap.release()

    def get_jpeg(self):
        with self.lock:
            return self.jpeg


def make_handler(streams):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._index()
            if self.path.startswith("/stream/"):
                name = self.path.rsplit("/", 1)[-1]
                if name in streams:
                    return self._stream(streams[name])
            if self.path == "/health":
                return self._text("ok\n")
            self.send_error(404)

        def _text(self, text):
            data = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _index(self):
            cards = []
            for name, stream in streams.items():
                cards.append(
                    f"""
                    <section>
                      <h2>{html.escape(name)} camera</h2>
                      <p>{html.escape(stream.path)}</p>
                      <img src="/stream/{html.escape(name)}" />
                    </section>
                    """
                )
            page = f"""<!doctype html>
            <html>
            <head>
              <meta charset="utf-8" />
              <title>Piper Camera Preview</title>
              <style>
                body {{ margin: 0; font-family: Arial, sans-serif; background: #111; color: #eee; }}
                header {{ padding: 14px 18px; background: #202020; border-bottom: 1px solid #333; }}
                main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; padding: 12px; }}
                section {{ background: #181818; border: 1px solid #333; padding: 10px; }}
                h1, h2, p {{ margin: 0 0 8px; }}
                p {{ color: #aaa; font-size: 13px; word-break: break-all; }}
                img {{ display: block; width: 100%; height: auto; background: #000; }}
              </style>
            </head>
            <body>
              <header><h1>Piper Camera Preview</h1></header>
              <main>{''.join(cards)}</main>
            </body>
            </html>"""
            data = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, stream: CameraStream):
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            while True:
                frame = stream.get_jpeg()
                if frame is None:
                    time.sleep(0.05)
                    continue
                try:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    time.sleep(1.0 / max(stream.fps, 1))
                except (BrokenPipeError, ConnectionResetError):
                    break

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve live preview for Piper base and wrist cameras.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--base-camera", default=CAMERAS["base"])
    parser.add_argument("--wrist-camera", default=CAMERAS["wrist"])
    args = parser.parse_args()

    streams = {
        "base": CameraStream("base", args.base_camera, args.width, args.height, args.fps),
        "wrist": CameraStream("wrist", args.wrist_camera, args.width, args.height, args.fps),
    }
    for stream in streams.values():
        stream.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(streams))
    print(f"Camera preview server: http://{args.host}:{args.port}")
    print("Open this from another machine with the server IP, for example: http://SERVER_IP:8090")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping camera preview server.")
    finally:
        server.server_close()
        for stream in streams.values():
            stream.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
