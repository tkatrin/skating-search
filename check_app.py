"""Smoke-test the local web interface against the CLI without opening a browser."""

import json
from functools import partial
from http.server import ThreadingHTTPServer
from threading import Lock, Thread
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener

from app import METHODS, Handler, page
from search import load, search

if __name__ == "__main__":
    system = load()
    handler = partial(Handler, system=system, html=page(), lock=Lock())
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            opener = build_opener(ProxyHandler({}))
            with opener.open(url + "/", timeout=20) as r:
                assert b"const live=true;" in r.read()
            for query in [
                "Малинин ЧМ 2024",
                "Пары на Олимпиаде 2018",
                "Кто лидировал после короткой программы у женщин на ЧМ 2025?",
            ]:
                with opener.open(
                    url + "/api/search?q=" + quote(query), timeout=20
                ) as r:
                    rankings = json.load(r)
                for method in METHODS:
                    assert rankings[method][:5] == [
                        d.id for d in search(system, query, method, 5)
                    ]
            for path, code in [("/api/search?q=", 400), ("/not-exist", 404)]:
                try:
                    opener.open(url + path, timeout=10)
                except HTTPError as e:
                    assert e.code == code
                else:
                    raise AssertionError(path)
            print("Local server OK")
        finally:
            server.shutdown()
            thread.join()
