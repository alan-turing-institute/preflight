"""A stand-in for GitHub in the integration cluster: OAuth without a page, and the three API answers Dex and the installer
read. Every sign-in is the person `/run/fake-github-user` names. Run as: fake_github.py CERT KEY."""

import json
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

PORT = 8443
SIGNED_IN = Path("/run/fake-github-user")
ACCOUNTS = {"al-ice": 1234567, "dave-gh": 4242, "bob": 666}  # GitHub's "bob" is a stranger to the machine's user bob


class Handler(BaseHTTPRequestHandler):
    def answer(self, payload: object, status: int = 200, location: str | None = None) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def person(self, login: str) -> dict[str, object]:
        return {"login": login, "id": ACCOUNTS[login], "type": "User", "name": login, "email": f"{login}@example.org"}

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        login = SIGNED_IN.read_text().strip() if SIGNED_IN.exists() else ""
        if url.path == "/login/oauth/authorize":
            self.answer({}, 302, f"{query['redirect_uri'][0]}?code=c0de&state={quote(query['state'][0])}")
        elif url.path == "/api/v3/user":
            self.answer(self.person(login))
        elif url.path == "/api/v3/user/emails":
            self.answer([{"email": f"{login}@example.org", "primary": True, "verified": True}])
        elif url.path.startswith("/api/v3/users/") and url.path.rsplit("/", 1)[1] in ACCOUNTS:
            self.answer(self.person(url.path.rsplit("/", 1)[1]))
        else:
            self.answer({"message": "Not Found"}, 404)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.answer({"access_token": "t0ken", "token_type": "bearer", "scope": "user:email"})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(sys.argv[1], sys.argv[2])
    server.socket = context.wrap_socket(server.socket, server_side=True)
    server.serve_forever()
