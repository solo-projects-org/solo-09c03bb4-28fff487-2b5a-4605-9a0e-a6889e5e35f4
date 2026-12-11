"""对齐页 HTTP 服务：仅依赖 Python 标准库。"""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:  # 兼容 `python -m app.server` 与 `python server.py` 两种启动方式
    from .engine import MoEError, MoEEngine
except ImportError:  # pragma: no cover
    from engine import MoEError, MoEEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"

ENGINE = MoEEngine()
ENGINE_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "MoEAlign/1.0"

    def log_message(self, fmt, *args):  # 安静一点
        pass

    # ----------------------------- 基础工具 ----------------------------- #
    def _send_json(self, obj, status=200):
        # allow_nan=False：任何泄漏到响应里的 Inf/NaN 都会立即抛错，
        # 而不是生成浏览器 JSON.parse 无法解析的 NaN/Infinity 令牌。
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, msg, status=400):
        self._send_json({"ok": False, "error": msg}, status)

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise MoEError("请求体必须是 JSON")
        if length <= 0:
            raise MoEError("请求体必须是 JSON")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise MoEError("请求体不是合法 JSON")
        if not isinstance(data, dict):
            raise MoEError("请求体必须是 JSON 对象")
        return data

    def _require(self, data, key):
        if key not in data:
            raise MoEError(f"缺少字段 {key}")
        return data[key]

    # ------------------------------- 路由 ------------------------------- #
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self._serve_static("index.html", "text/html; charset=utf-8")
            elif path == "/app.js":
                self._serve_static("app.js", "application/javascript; charset=utf-8")
            elif path == "/style.css":
                self._serve_static("style.css", "text/css; charset=utf-8")
            elif path == "/api/state":
                with ENGINE_LOCK:
                    self._send_json({"ok": True, "state": ENGINE.state()})
            elif path == "/api/stats":
                with ENGINE_LOCK:
                    self._send_json({"ok": True, "stats": ENGINE.stats()})
            elif path.startswith("/api/shards/"):
                try:
                    shard_id = int(path[len("/api/shards/"):])
                except ValueError:
                    raise MoEError("片号必须是整数")
                with ENGINE_LOCK:
                    out = ENGINE.shard_output(shard_id)
                self._send_json({"ok": True, "shard": out})
            else:
                self._send_error("未找到路径", 404)
        except MoEError as exc:
            self._send_error(str(exc))
        except Exception as exc:  # noqa: BLE001
            self._send_error(f"服务内部错误: {exc}", 500)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            data = self._read_json()
            if path == "/api/config":
                with ENGINE_LOCK:
                    state = ENGINE.configure(
                        self._require(data, "R"),
                        self._require(data, "W"),
                        self._require(data, "alpha"),
                    )
                self._send_json({"ok": True, "state": state})
            elif path == "/api/alpha":
                with ENGINE_LOCK:
                    ENGINE.set_alpha(self._require(data, "alpha"))
                    state = ENGINE.state()
                self._send_json({"ok": True, "state": state})
            elif path == "/api/shards":
                with ENGINE_LOCK:
                    out = ENGINE.add_shard(
                        self._require(data, "shard_id"),
                        self._require(data, "rows"),
                        self._require(data, "masks"),
                    )
                self._send_json({"ok": True, "shard": out})
            elif path == "/api/reset":
                with ENGINE_LOCK:
                    state = ENGINE.reset()
                self._send_json({"ok": True, "state": state})
            else:
                self._send_error("未找到路径", 404)
        except MoEError as exc:
            self._send_error(str(exc))
        except Exception as exc:  # noqa: BLE001
            self._send_error(f"服务内部错误: {exc}", 500)

    def do_DELETE(self):
        path = self.path.split("?", 1)[0]
        prefix = "/api/shards/"
        try:
            if path.startswith(prefix):
                try:
                    shard_id = int(path[len(prefix):])
                except ValueError:
                    raise MoEError("片号必须是整数")
                with ENGINE_LOCK:
                    ENGINE.withdraw_shard(shard_id)
                    state = ENGINE.state()
                self._send_json({"ok": True, "state": state})
            else:
                self._send_error("未找到路径", 404)
        except MoEError as exc:
            self._send_error(str(exc))
        except Exception as exc:  # noqa: BLE001
            self._send_error(f"服务内部错误: {exc}", 500)

    def _serve_static(self, name, content_type):
        file_path = STATIC_DIR / name
        if not file_path.is_file():
            self._send_error("静态资源缺失", 404)
            return
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"MoE 对齐页服务已启动: http://0.0.0.0:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
