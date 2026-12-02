"""An example plugin's server: the manifest, the script and the key, nothing else.

    python examples/plugin/server.py --omniscient http://127.0.0.1:8770

Omniscient is served by the Prophet core, so its address is the core's too.
A node can run it while it is connected to the core, from the node's config:
"plugins": {"hello": {"command": "python3", "args": ["<repo>/examples/plugin/server.py"]}}.
Then Settings → Plugins → Add plugin → http://127.0.0.1:8790. Omniscient hands
the key to /prophet/connect; it is kept in ./key (not in the repository). With
the key the server can do what its scopes allow, for example read its settings:
GET <prophet>/api/v1/plugin/settings. Standard library only.
"""

import argparse
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
FILES = {
    "/prophet-plugin.json": ("prophet-plugin.json", "application/json"),
    "/omniscient.js": ("omniscient.js", "text/javascript"),
}
KEY = HERE / "key"


def settings(prophet: str) -> dict:
    """The owner's settings, read with the plugin's own key. `prophet` is the
    address this server was started with, never one sent to it."""
    if not prophet.startswith(("http://", "https://")):
        raise ValueError("Prophet's address is http:// or https://")
    request = urllib.request.Request(  # noqa: S310 - checked just above
        prophet + "/api/v1/plugin/settings",
        headers={"Authorization": f"Bearer {KEY.read_text().strip()}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
        return json.load(response)


def handler(omniscient: str):
    class Handler(BaseHTTPRequestHandler):
        def cors(self):
            # Only Omniscient's page may read the plugin and hand it the key.
            self.send_header("Access-Control-Allow-Origin", omniscient)
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")

        def do_OPTIONS(self):
            self.send_response(204)
            self.cors()
            self.end_headers()

        def do_GET(self):
            if self.path not in FILES:
                self.send_error(404)
                return
            name, kind = FILES[self.path]
            body = (HERE / name).read_bytes()
            self.send_response(200)
            self.cors()
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/prophet/connect" or self.headers.get("Origin") != omniscient:
                self.send_error(403)
                return
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            KEY.write_text(data["key"])
            os.chmod(KEY, 0o600)
            self.send_response(200)
            self.cors()
            self.end_headers()
            print("got a key; settings now:", settings(omniscient)["settings"], flush=True)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--omniscient",
        # A node that runs this server passes the core's address in PROPHET_URL.
        default=os.environ.get("PROPHET_URL") or "http://127.0.0.1:8770",
        help="Omniscient's address (default: PROPHET_URL, set by a node)",
    )
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.omniscient.rstrip("/")))
    print(f"plugin on http://127.0.0.1:{args.port}, for {args.omniscient}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
