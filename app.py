"""Local-only HTTP interface to exactly the same engine as the CLI."""

import json
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from corpus import RESULTS
from search import load

METHODS = ("V6", "Templates", "Linear", "MiniLM", "BM25", "RRF", "Final")


def rank_query(system, q):
    engine, weights, enc = system
    ranks = engine.rank(q, enc.encode([q])[0], weights)
    return {name: [engine.docs[i].id for i in ranks[name]] for name in METHODS}


def page():
    source = (RESULTS / "SkateSearch.html").read_text(encoding="utf-8")
    assert source.count("const live=false;") == 1
    return source.replace("const live=false;", "const live=true;").encode()


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, system, html, lock):
        self.system = system
        self.html = html
        self.lock = lock
        super().__init__(*args)

    def send_body(self, mime, body):
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path)
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        if path.path == "/":
            return self.send_body("text/html", self.html)
        if path.path != "/api/search":
            return self.send_error(404)
        q = parse_qs(path.query).get("q", [""])[0].strip()
        if not 0 < len(q) <= 400:
            return self.send_error(400)
        with self.lock:
            data = rank_query(self.system, q)
        self.send_body("application/json", json.dumps(data).encode())


def main():
    print("Загружаю поисковые модели…", flush=True)
    handler = partial(Handler, system=load(), html=page(), lock=Lock())
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Откройте {url} в браузере. Для остановки нажмите Ctrl+C.", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
