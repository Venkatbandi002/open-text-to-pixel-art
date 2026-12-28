"""Local single-user studio. Run from the project root with python -m pixelart.studio."""
import argparse
import io
import json
import mimetypes
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import torch
from PIL import Image

from .diffusion import DDPM
from .palette import clean_icon
from .sample import load_model, sample
from .text import encode, guided, load_encoder

WEB = Path(__file__).with_name("web")
ROOT = Path("runs/studio")
MODELS = {"inventory": Path("runs/phase5/latest.pt"), "solid": Path("runs/phase6/latest.pt"),
          "large": Path("runs/phase9/latest.pt")}
EXAMPLES = ["a purple potion", "a blue sword", "a red mushroom", "a green crystal",
            "a purple book", "a red shield", "a blue ring", "a green treasure chest"]


def validate(data):
    if not isinstance(data, dict) or set(data) != {"model", "prompt", "count", "seed", "guidance", "clean"}:
        raise ValueError("Incomplete settings")
    if data["model"] not in tuple(MODELS):
        raise ValueError("Unknown model")
    if not isinstance(data["prompt"], str) or not 1 <= len(data["prompt"].strip()) <= 160:
        raise ValueError("Enter a prompt of up to 160 characters")
    if type(data["count"]) is not int or data["count"] not in (1, 4, 9, 16):
        raise ValueError("Invalid variation count")
    if type(data["seed"]) is not int or not 0 <= data["seed"] < 2**32:
        raise ValueError("Invalid seed")
    if type(data["guidance"]) not in (float, int) or not 0 <= data["guidance"] <= 5:
        raise ValueError("Invalid guidance")
    if type(data["clean"]) is not bool or (data["clean"] and data["model"] == "inventory"):
        raise ValueError("Cleanup requires Solid icons")
    return dict(data, prompt=data["prompt"].strip())


class Engine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpu = self.device.type == "cuda"
        self.name = torch.cuda.get_device_name() if self.gpu else "CPU"
        self.encoder = None
        self.models = {}
        self.status = {"busy": False}
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def submit(self, settings):
        with self.lock:
            if self.status["busy"]:
                return False
            self.status = {"busy": True, "step": 0}
            self.worker.submit(self.run, settings)
            return True

    def run(self, settings):
        try:
            result = self.generate(settings)
            self.status = {"busy": False, "result": result}
        except Exception as exc:
            traceback.print_exc()
            self.status = {"busy": False, "error": str(exc)[:300]}

    @torch.inference_mode()
    def generate(self, settings, example=False):
        name = settings["model"]
        if name not in self.models:
            self.models[name] = load_model(MODELS[name], self.device, True)
        model, size, _ = self.models[name]
        if self.encoder is None:
            self.encoder = load_encoder()
        count = settings["count"]
        context = encode([settings["prompt"], ""], self.encoder)
        features = tuple(torch.cat([a[:1].expand(count, *a.shape[1:]), a[1:]]).to(self.device)
                         for a in context)
        predict = guided(model, features, settings["guidance"])
        initial = torch.randn(count, 3, size, size,
                              generator=torch.Generator().manual_seed(settings["seed"])).to(self.device)
        schedule = DDPM().to(self.device)
        if self.gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        def progress(step, total):
            if step % 5 == 0:
                if self.gpu:
                    torch.cuda.synchronize()
                self.status = {"busy": True, "step": step}

        result = sample(predict, schedule, initial, 50, model.sample_grid, progress)
        if not torch.isfinite(result).all():
            raise RuntimeError("Sampler returned invalid pixels")
        if settings["clean"]:
            result = clean_icon(result)
        pixels = ((result + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        record = dict(settings, id=uuid4().hex, created=time.time(), example=example, size=size,
                      seconds=round(time.perf_counter() - start, 3),
                      memory=round(torch.cuda.max_memory_allocated()/2**20) if self.gpu else None)
        folder = ROOT / record["id"]
        folder.mkdir(parents=True)
        for i, rgb in enumerate(pixels):
            Image.fromarray(rgb).save(folder / f"{i}.png")
        tmp = folder / "record.tmp"
        tmp.write_text(json.dumps(record), encoding="utf8")
        tmp.replace(folder / "record.json")
        return record


def history():
    records = [json.loads(p.read_text(encoding="utf8")) for p in ROOT.glob("*/record.json")]
    return sorted(records, key=lambda r: (r["example"], r["created"] if r["example"] else -r["created"]))


def double_png(path):
    buffer = io.BytesIO()
    with Image.open(path) as image:
        if image.size != (64, 64):
            raise ValueError("Expected a 64px sprite")
        image.resize((128, 128), Image.Resampling.NEAREST).save(buffer, format="PNG")
    return buffer.getvalue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        port = self.server.server_port
        hosts = (f"localhost:{port}", f"127.0.0.1:{port}")
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin") in (None, "http://" + host)

    def reply(self, value, code=200, mime="application/json"):
        content = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        path = self.path.split("?")[0]
        engine = self.server.engine
        if path == "/api/state":
            return self.reply(dict(device=engine.name, history=history(), status=engine.status))
        if path == "/api/status":
            return self.reply(engine.status)
        if path in ("/", "/app.js", "/style.css", "/sky.js", "/logo.svg"):
            file = WEB / (path[1:] or "index.html")
        elif re.fullmatch(r"/(images|double)/[0-9a-f]{32}/[0-9]{1,2}\.png", path):
            file = ROOT / path.split("/", 2)[2]
        else:
            return self.send_error(404)
        if not file.is_file():
            return self.send_error(404)
        if path.startswith("/double/"):
            try:
                return self.reply(double_png(file), mime="image/png")
            except ValueError:
                return self.send_error(400)
        mime = "text/javascript" if file.suffix == ".js" else mimetypes.guess_type(file)[0]
        self.reply(file.read_bytes(), mime=mime)

    def do_POST(self):
        if not self.allowed() or self.path != "/api/generate" or self.headers.get_content_type() != "application/json":
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 4096:
                raise ValueError("Invalid request size")
            settings = validate(json.loads(self.rfile.read(length)))
        except ValueError as exc:
            return self.reply({"error": str(exc)}, 400)
        if not self.server.engine.submit(settings):
            return self.reply({"error": "Another generation is running"}, 409)
        self.reply({"busy": True}, 202)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--examples", action="store_true", help="Generate missing starter images and exit")
    args = parser.parse_args()
    engine = Engine()
    if args.examples:
        existing = {r["prompt"] for r in history() if r["example"]}
        for prompt in EXAMPLES:
            if prompt not in existing:
                print(engine.generate(dict(prompt=prompt, model="inventory", count=1, seed=123,
                                           guidance=1.5, clean=False), example=True), flush=True)
    else:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.engine = engine
            print(f"Studio ready at http://127.0.0.1:{args.port}", flush=True)
            server.serve_forever()
