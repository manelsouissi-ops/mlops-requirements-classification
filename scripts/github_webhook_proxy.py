import os
import hmac
import hashlib
import http.client
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SECRET = os.environ["GITHUB_WEBHOOK_SECRET"].encode()
MAX_BODY = 5 * 1024 * 1024
REPOSITORY = "manelsouissi-ops/mlops-requirements-classification"

class WebhookProxy(BaseHTTPRequestHandler):

    def respond(self, status, message):
        self.send_response(status)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(message.encode())

    def do_GET(self):
        self.respond(403, "Forbidden")

    def do_POST(self):
        if self.path != "/github-webhook/":
            return self.respond(403, "Forbidden")

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.respond(400, "Invalid length")

        if length <= 0 or length > MAX_BODY:
            return self.respond(413, "Invalid payload size")

        self.connection.settimeout(15)
        body = self.rfile.read(length)

        signature = self.headers.get("X-Hub-Signature-256", "")
        expected = "sha256=" + hmac.new(
            SECRET, body, hashlib.sha256
        ).hexdigest()

        if not hmac.compare_digest(signature, expected):
            return self.respond(401, "Invalid signature")

        event = self.headers.get("X-GitHub-Event", "")

        if event not in ("push", "ping"):
            return self.respond(403, "Unsupported event")

        try:
            payload = json.loads(body)
            repository = payload["repository"]["full_name"]
        except (ValueError, KeyError, TypeError):
            return self.respond(400, "Invalid payload")

        if repository != REPOSITORY:
            return self.respond(403, "Unauthorized repository")

        if event == "push" and payload.get("ref") != "refs/heads/develop":
            return self.respond(200, "Branch ignored")

        headers = {
            "Content-Type": "application/json",
            "X-GitHub-Event": event,
            "X-GitHub-Delivery": self.headers.get("X-GitHub-Delivery", ""),
            "X-Hub-Signature-256": signature
        }

        conn = http.client.HTTPConnection(
            "127.0.0.1", 8080, timeout=15
        )

        try:
            conn.request(
                "POST", "/github-webhook/",
                body=body, headers=headers
            )
            response = conn.getresponse()
            status = response.status
            response.read()
            print(f"Verified {event} event - Jenkins HTTP {status}")
            self.respond(status, f"Jenkins HTTP {status}")
        except (OSError, http.client.HTTPException):
            self.respond(502, "Jenkins unavailable")
        finally:
            conn.close()

server = ThreadingHTTPServer(("127.0.0.1", 8081), WebhookProxy)
print("Secure webhook proxy listening on 127.0.0.1:8081")
server.serve_forever()
