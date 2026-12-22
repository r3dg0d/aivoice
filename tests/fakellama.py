"""A stand-in for ``llama-server`` used by the Drama 3 tests.

Serves /health, /props and /tts (float32 PCM, streamed in chunks) on the
UNIX socket given with ``--host``. Every /tts request body is appended to
``$FAKE_LLAMA_LOG`` so tests can inspect what the client sent.
Behaviour switches (environment): FAKE_LLAMA_FAIL=1 exits during "loading";
FAKE_LLAMA_MODEL overrides the reported model path; FAKE_LLAMA_DELAY sleeps per
/tts request; FAKE_LLAMA_LOAD is the pretend load time.
"""

from __future__ import annotations

import json
import os
import socketserver
import sys
import time
from http.server import BaseHTTPRequestHandler

import numpy as np

RATE = 44100
START = time.monotonic()


def arg(name: str) -> str:
    return sys.argv[sys.argv.index(name) + 1]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self) -> str:
        return "unix"

    def log_message(self, *a: object) -> None:
        pass

    def _json(self, code: int, obj: object) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            ok = time.monotonic() - START > float(os.environ.get("FAKE_LLAMA_LOAD", "0.3"))
            self._json(200 if ok else 503, {"status": "ok" if ok else "loading"})
        elif self.path == "/props":
            model = os.environ.get("FAKE_LLAMA_MODEL") or arg("-m")
            self._json(
                200,
                {"model_path": model, "build_info": "fake-1", "modalities": {"audio": True}},
            )
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(os.environ["FAKE_LLAMA_LOG"], "a") as fh:
            fh.write(json.dumps(body) + "\n")
        text = body.get("input", "")
        if os.environ.get("FAKE_LLAMA_DELAY"):
            time.sleep(float(os.environ["FAKE_LLAMA_DELAY"]))
        if "FAIL" in text:
            self._json(400, {"error": {"message": "bad input"}})
            return
        n = int(RATE * 0.01 * max(1, len(text)))
        t = np.arange(n) / RATE
        amp = 0.5 if body.get("speaker_ref_b64") else 0.25
        audio = (amp * np.sin(2 * np.pi * 220 * t)).astype("<f4").tobytes()
        self.send_response(200)
        self.send_header("Content-Type", f"audio/pcm;rate={RATE};encoding=float;bits=32")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        step = 4093  # deliberately not a multiple of 4
        for i in range(0, len(audio), step):
            part = audio[i : i + step]
            self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main() -> None:
    if os.environ.get("FAKE_LLAMA_FAIL"):
        print("0.00.1 E failed to load model: fake failure", flush=True)
        sys.exit(1)
    sock = arg("--host")
    print(f"listening on unix://{sock}", flush=True)
    with Server(sock, Handler) as srv:
        srv.serve_forever()


if __name__ == "__main__":
    main()
