#!/usr/bin/env python3
"""Local HTTP + Server-Sent Events (SSE) bridge from MQTT telemetry to the demo dashboard."""

from __future__ import annotations

import argparse
import html
import json
import queue
import signal
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class TelemetryBroker:
    """Subscribes to MQTT via mosquitto_sub and broadcasts JSON payloads to SSE clients."""

    def __init__(self, mosquitto_sub: str, host: str, port: int, topic: str) -> None:
        self.mosquitto_sub = mosquitto_sub
        self.host = host
        self.port = port
        self.topic = topic

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._subscribers: set[queue.Queue[str]] = set()
        self.mqtt_connected = False
        self.frames_seen = 0
        self.last_frame: str | None = None
        self.last_error: str | None = None
        self._thread = threading.Thread(target=self._run, name="mqtt-sub", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._thread.join(timeout=2)

    def subscribe(self) -> tuple[queue.Queue[str], str | None]:
        q: queue.Queue[str] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.add(q)
            latest = self.last_frame
        return q, latest

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "mqtt_connected": self.mqtt_connected,
                "frames_seen": self.frames_seen,
                "last_error": self.last_error,
            }

    def _broadcast(self, payload: str) -> None:
        with self._lock:
            self.mqtt_connected = True
            self.frames_seen += 1
            self.last_frame = payload
            self.last_error = None
            subs = list(self._subscribers)

        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass

    def _run(self) -> None:
        cmd = [
            self.mosquitto_sub,
            "-h",
            self.host,
            "-p",
            str(self.port),
            "-t",
            self.topic,
        ]
        while not self._stop.is_set():
            proc: subprocess.Popen[str] | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                with self._lock:
                    self._proc = proc

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if self._stop.is_set():
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self._broadcast(json.dumps(parsed, separators=(",", ":")))

                rc = proc.wait()
                err_text = ""
                if proc.stderr is not None:
                    err_text = proc.stderr.read().strip()
                if not self._stop.is_set():
                    with self._lock:
                        self.mqtt_connected = False
                        self.last_error = (
                            err_text or f"mosquitto_sub exited with status {rc}"
                        )
            except OSError as exc:
                with self._lock:
                    self.mqtt_connected = False
                    self.last_error = str(exc)
            finally:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None

            if not self._stop.is_set():
                time.sleep(1.0)


def make_handler(
    broker: TelemetryBroker, rendered_html: bytes
) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(rendered_html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(rendered_html)
                return

            if path == "/health":
                body = json.dumps(broker.health()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                q, latest = broker.subscribe()
                try:
                    if latest is not None:
                        self.wfile.write(f"data: {latest}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    while True:
                        try:
                            payload = q.get(timeout=5.0)
                            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    broker.unsubscribe(q)
                return

            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Length", "0")
            self.end_headers()

    return DashboardHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve edge-anonymizer live side-by-side demo dashboard and SSE bridge."
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mqtt-host", default="100.105.136.38")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--mqtt-topic", default="robotics/telemetry/kinematics")
    parser.add_argument("--webrtc-port", type=int, default=8889)
    parser.add_argument("--hls-port", type=int, default=8888)
    parser.add_argument(
        "--html-file",
        default=str(Path(__file__).resolve().with_name("dashboard.html")),
    )
    parser.add_argument("--mosquitto-sub", default="mosquitto_sub")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    template = Path(args.html_file).read_text(encoding="utf-8")
    rendered = (
        template.replace("{{WEBRTC_PORT}}", str(args.webrtc_port))
        .replace("{{HLS_PORT}}", str(args.hls_port))
        .replace("{{MQTT_HOST}}", html.escape(args.mqtt_host, quote=True))
        .replace("{{MQTT_PORT}}", str(args.mqtt_port))
        .replace("{{MQTT_TOPIC}}", html.escape(args.mqtt_topic, quote=True))
    ).encode("utf-8")

    broker = TelemetryBroker(
        mosquitto_sub=args.mosquitto_sub,
        host=args.mqtt_host,
        port=args.mqtt_port,
        topic=args.mqtt_topic,
    )
    broker.start()

    class ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = ReusableThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(broker, rendered)
    )

    def shutdown_handler(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        broker.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
