"""Offline, single-user English-note encoder for the research demonstrator.

Place beside frozen.py, encode.py, sites.py, and response_text.py. Open the
printed loopback URL in a local browser. Keep the trusted HTML, GGUF, and
frozen.py bundle private. No model data or request text are sent to a service.
Only use a pickle you produced yourself or authenticated independently.
"""
import argparse
import ctypes
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import pickle
import re
import sys
import threading
from unittest.mock import patch

sys.dont_write_bytecode = True
import frozen
import encode
import sites
import response_text
import numpy as np

BUNDLE_SHA = "48812634eecc2933d6ab386970adb03a216a79e54c8ce074092d9ed9c5fba8fe"
MAX_BODY = 131072


class InvalidNote(ValueError):
    """Messages here never contain the original input."""


def load_bundle(path, expected):
    data = path.read_bytes()
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or not hmac.compare_digest(
            hashlib.sha256(data).hexdigest(), expected):
        raise ValueError("Untrusted model digest. Refusing to deserialize.")
    b = pickle.loads(data)
    if (b["gguf_sha256"] != encode.WEIGHT or tuple(b["topics"]) != tuple(encode.TOPICS)
            or list(map(len, b["keys"])) != [14, 14, 18]
            or list(map(len, b["centers"])) != [14, 14, 18, 1536, 1536, 1536]
            or b["beta"].shape != (4654,) or not np.isfinite(b["beta"]).all()):
        raise ValueError("Incompatible text adjustment bundle.")
    return b


def local_encoder(path):
    import llama_cpp
    from llama_cpp import llama_cpp as api
    if not hmac.compare_digest(encode.digest(path), encode.WEIGHT):
        raise ValueError("GGUF digest mismatch.")
    # As in example.py, explicitly request an empty list of accelerators.
    defaults = api.llama_model_default_params
    no_devices = (ctypes.c_void_p * 1)(None)

    def cpu_params():
        opts = defaults()
        opts.devices = ctypes.cast(no_devices, ctypes.c_void_p)
        return opts

    with patch.object(api, "llama_model_default_params", cpu_params):
        return llama_cpp.Llama(
            model_path=str(path), n_gpu_layers=0, offload_kqv=False, op_offload=False,
            n_ctx=1024, n_batch=1024, n_ubatch=1024, embedding=True,
            pooling_type=llama_cpp.LLAMA_POOLING_TYPE_MEAN, verbose=False, seed=2407)


def parse(payload):
    if (type(payload) is not dict or set(payload) != {"notes"} or
            type(payload["notes"]) is not list or len(payload["notes"]) > 100):
        raise InvalidNote("Expected a list of up to 100 notes.")
    rows = []
    for i, note in enumerate(payload["notes"]):
        if type(note) is not dict or set(note) != {"observed_hour", "available_hour", "text"}:
            raise InvalidNote("Each note needs observation and availability hours plus text.")
        t, a, text = note["observed_hour"], note["available_hour"], note["text"]
        if not all(type(v) in (int, float) and abs(v) <= 1e6 and math.isfinite(v) for v in (t, a)):
            raise InvalidNote("Hours must be finite numbers.")
        if type(text) is not str or len(text) > 20000 or "\x00" in text:
            raise InvalidNote("Use plain text of at most 20,000 characters per note.")
        if not 0 <= t <= a < 24 or not text.strip() or sites.BAD_NOTE.search(text):
            continue
        if (not re.search(r"[A-Za-z]{2}", text)
                or re.search(r"[\u3400-\u9fff\uac00-\ud7af\u3040-\u30ff]", text)):
            raise InvalidNote("Use English clinical notes only.")
        rows.append(dict(observed_hour=t, available_hour=a, note_id=str(i), text=text))
    return rows


def calculate(payload, model, bundle):
    rows = parse(payload)
    if not rows:
        return dict(adjustments=[0.0]*6, flags=[], eligible=0, docs=[""]*3)
    sites_result = sites.extract(rows)
    response = response_text.extract(rows)
    flags = sites_result["features"] | response["features"]
    docs = [encode.render((response if task == "response" else sites_result)[task], task)
            for task in encode.TOPICS]
    # Only rule-positive, selected snippets enter the encoder. A missing task
    # contributes a zero vector after centering, exactly as in increment.py.
    present = [i for i, doc in enumerate(docs) if doc]
    vectors = np.zeros((3, 1536), dtype=float)
    if present:
        texts = [docs[i] for i in present]
        if any(len(model.tokenize(txt.encode("utf8"))) > 1024 for txt in texts):
            raise InvalidNote("Selected excerpts exceed the context limit.")
        embedded = np.asarray(model.embed(texts, normalize=True, truncate=False), dtype="f4")
        if embedded.shape != (len(present), 1536) or not np.isfinite(embedded).all():
            raise RuntimeError("Unexpected embedding dimensions.")
        vectors[present] = embedded
    parts = [np.array([[flags[k] for k in keys]], float) for keys in bundle["keys"]]
    parts += [v[None, :] for v in vectors]
    masks = [True]*3 + list(map(bool, docs))
    features = frozen.design(bundle["centers"], [(v, np.array([m])) for v, m in zip(parts, masks)])[0]
    changes = np.split(features*bundle["beta"], np.cumsum([v.shape[1] for v in parts])[:-1])
    adjustments = [float(term.sum()) for term in changes]
    if not all(map(math.isfinite, adjustments)):
        raise RuntimeError("Non-finite text adjustment.")
    return dict(adjustments=adjustments, flags=[name for name, bit in flags.items() if bit],
                eligible=len(rows), docs=[d.partition("\n")[2] for d in docs])


class LocalServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # Never print request details or stack traces containing submitted data.
        pass


class Handler(BaseHTTPRequestHandler):
    server_version = "ResearchDemo"
    sys_version = ""
    timeout = 20

    def log_message(self, *args):
        pass

    def reply(self, status, payload, mime="application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "private, no-store, max-age=0")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'self'; "
                         "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        self.reply(code, {"error": "Request rejected."})

    def allowed(self, post):
        if self.client_address[0] != "127.0.0.1":
            return False
        host = "127.0.0.1:" + str(self.server.server_port)
        if self.headers.get_all("Host") != [host]:
            return False
        origins = self.headers.get_all("Origin")
        if (post or origins) and origins != ["http://" + host]:
            return False
        if post and self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            return False
        return True

    def do_GET(self):
        if not self.allowed(False):
            return self.reply(403, {"error": "Loopback origin required."})
        if self.path != "/":
            return self.reply(404, {"error": "Not found."})
        self.reply(200, self.server.page, "text/html; charset=utf-8")

    def do_POST(self):
        if not self.allowed(True):
            return self.reply(403, {"error": "Same-origin POST required."})
        if self.path != "/encode":
            return self.reply(404, {"error": "Not found."})
        if (self.headers.get_content_type() != "application/json" or
                "Transfer-Encoding" in self.headers or "Content-Encoding" in self.headers):
            return self.reply(415, {"error": "Use uncompressed UTF-8 JSON."})
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,9}", lengths[0]):
            return self.reply(400, {"error": "One content length is required."})
        n = int(lengths[0])
        if not 0 < n <= MAX_BODY:
            return self.reply(413, {"error": "Use a nonempty request up to 128 KiB."})
        try:
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            with self.server.model_lock:
                output = calculate(payload, self.server.encoder, self.server.bundle)
        except InvalidNote as err:
            return self.reply(400, {"error": str(err)})
        except (UnicodeError, ValueError, RecursionError, OverflowError):
            return self.reply(400, {"error": "Invalid request data."})
        except Exception:
            return self.reply(500, {"error": "Local encoding failed. No adjustment was calculated."})
        self.reply(200, output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for item in ("html", "bundle", "gguf"):
        ap.add_argument("--"+item, type=Path, required=True)
    ap.add_argument("--bundle-sha256", default=BUNDLE_SHA,
                    help="Only override using an independently trusted digest for your own local refit.")
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args()
    if not 1024 <= args.port <= 65535:
        ap.error("Choose a loopback port from 1024 to 65535.")
    page = args.html.read_bytes()
    bundle = load_bundle(args.bundle, args.bundle_sha256)
    encoder = local_encoder(args.gguf)
    with LocalServer(("127.0.0.1", args.port), Handler) as server:
        server.page, server.bundle, server.encoder = page, bundle, encoder
        server.model_lock = threading.Lock()
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
