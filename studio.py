"""Start ReelCutter Studio on loopback. Run with the project virtual environment."""

import argparse
import hashlib
import json
import mimetypes
import re
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from reelcutter.config import load_config
from reelcutter.download import load_download
from reelcutter.studio import Jobs, library, revision, video_url, words
from reelcutter.utils import read_json, sanitize_filename

WEB = Path(__file__).parent / "studio_ui"
EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def byte_range(header: str, size: int) -> tuple[int, int]:
    """Resolve a single inclusive byte range for HTML video seeking."""
    if not header:
        return 0, size - 1
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
    if not match or not any(match.groups()):
        raise ValueError("Invalid range")
    first, last = match.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(size - 1, int(last)) if first and last else size - 1
    if start > end:
        raise ValueError("Outside file")
    return start, end


class Handler(BaseHTTPRequestHandler):
    """Serve only static assets, registered videos and queue operations."""

    @property
    def jobs(self) -> Jobs:
        return self.server.jobs

    def log_message(self, *args) -> None:
        pass

    def reply(self, data: object, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream(self, path: Path) -> None:
        size = path.stat().st_size
        header = self.headers.get("Range", "")
        try:
            start, end = byte_range(header, size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        with path.open("rb") as f:
            f.seek(start)
            self.send_response(206 if header else 200)
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            remaining = end-start+1
            self.send_header("Content-Length", str(remaining))
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            while remaining:
                block = f.read(min(remaining, 512*1024))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def upload(self, name: str, size: int) -> None:
        suffix = Path(name).suffix.lower()
        if suffix not in EXTENSIONS or not 0 < size <= 32 * 1024**3:
            raise ValueError("Choose a supported video up to 32 GB.")
        folder = self.jobs.cfg.work_dir / "studio" / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            temp = Path(f.name)
            try:
                while size:
                    block = self.rfile.read(min(size, 1024**2))
                    if not block:
                        raise ValueError("Upload incomplete.")
                    f.write(block)
                    digest.update(block)
                    size -= len(block)
                f.close()
                stem = sanitize_filename(Path(name).stem, 32, "video")
                dest = folder / f"{stem}_{digest.hexdigest()[:16]}{suffix}"
                if not dest.exists():
                    temp.replace(dest)
                self.reply(dest.name)
            finally:
                f.close()
                temp.unlink(missing_ok=True)

    def dispatch(self) -> None:
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin", "http://"+host) != "http://"+host:
            return self.send_error(403)
        url = urlsplit(self.path)
        route = url.path
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        jobs = self.jobs
        if self.command == "POST":
            if self.headers.get("X-ReelCutter") != "studio":
                return self.send_error(403)
            length = int(self.headers.get("Content-Length", "0"))
            if route == "/upload":
                return self.upload(query["name"], length)
            if not 0 < length <= 4*1024**2:
                raise ValueError("Invalid request size")
            data = json.loads(self.rfile.read(length))
            if route == "/queue":
                if "project" in data:
                    if data["project"] not in library(jobs.cfg):
                        raise ValueError("Select a project.")
                else:
                    source = data["source"]
                    if not video_url(source) and not (
                        re.fullmatch(r"[^\\/:]+_[a-f0-9]{16}\.\w+", source)
                        and (jobs.cfg.work_dir / "studio" / "uploads" / source).is_file()
                    ):
                        raise ValueError("Provide a YouTube link or upload a file.")
                return self.reply(jobs.add(data))
            if route == "/change":
                jobs.change(data["id"], data["action"])
                return self.reply(True)
            return self.send_error(404)
        if route in ("/", "/app.js", "/style.css"):
            return self.stream(WEB / ("index.html" if route == "/" else route[1:]))
        if route == "/revision":
            with jobs.lock:
                item = next(i for i in jobs.items if i["id"] == query["id"])
            return self.reply(revision(jobs.cfg, item, int(query["n"])))
        if route in ("/title-sizes", "/caption-sizes"):
            from reelcutter.captions import PRESETS
            cfg = jobs.cfg
            return self.reply({
                key: (cfg.get("render.hook_font_size") if route == "/title-sizes" else None)
                     or style.get("font_size", cfg.get("captions.font_size"))
                for key, style in PRESETS.items()
            })
        if route == "/jobs":
            with jobs.lock:
                entries = [dict(id=i["id"], state=i["state"], detail=i["detail"],
                                percent=i.get("percent", 100 if i["state"] == "Done" else 0),
                                label=i["data"].get("title") or i["data"].get("source"),
                                outputs=[Path(p).name for p in i["outputs"]]) for i in jobs.items]
            return self.reply(entries)
        if route == "/export":
            with jobs.lock:
                item = next(i for i in jobs.items if i["id"] == query["id"])
                path = Path(item["outputs"][int(query["n"])]).resolve()
            if path.suffix != ".mp4" or not path.is_relative_to((jobs.cfg.output_dir / "studio").resolve()):
                return self.send_error(403)
            return self.stream(path)
        if route == "/library":
            choices = {}
            for key, folder in library(jobs.cfg).items():
                try:
                    info = read_json(folder / "approved_clips.json")
                    if info["clips"]:
                        choices[key] = info.get("title") or key
                except (OSError, ValueError, KeyError):
                    continue
            return self.reply(choices)
        if route in ("/project", "/video"):
            folder = library(jobs.cfg)[query["key"]]
            dl = load_download(folder)
            if route == "/video":
                if dl.video_path.suffix.lower() not in EXTENSIONS:
                    raise ValueError("Unsupported preview format.")
                return self.stream(dl.video_path)
            return self.reply(dict(duration=dl.info["duration"],
                                   clips=read_json(folder / "approved_clips.json")["clips"],
                                   words=words(read_json(folder / "transcript.json"))))
        self.send_error(404)

    def do_GET(self) -> None:
        try:
            self.dispatch()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        except Exception as exc:
            self.reply({"error": str(exc) or "Item unavailable."}, 400)

    do_POST = do_GET


def main() -> None:
    # Rich prints the ranked titles even for automatically approved batches.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    with ThreadingHTTPServer(("127.0.0.1", int(cfg.get("studio.port", 8765))), Handler) as server:
        server.jobs = Jobs(cfg)
        threading.Thread(target=server.jobs.run, daemon=True).start()
        address = f"http://127.0.0.1:{server.server_port}"
        print(f"ReelCutter Studio at {address}", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
