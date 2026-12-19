"""Opens the app in the browser: python serve.py (from any folder, Ctrl+C to stop)."""
import sys
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# On some Windows computers .js files are served as plain text, and the browser then refuses them
SimpleHTTPRequestHandler.extensions_map[".js"] = "text/javascript"


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # otherwise Windows accepts a port that is already used


handler = partial(SimpleHTTPRequestHandler, directory=str(Path(__file__).resolve().parent))
for port in range(8000, 8020):
    try:
        server = Server(("127.0.0.1", port), handler)
        break
    except OSError:
        continue
else:
    sys.exit("No free port between 8000 and 8019.")

url = f"http://127.0.0.1:{port}/"
print(f"The app is on {url}\nKeep this window open, Ctrl+C to stop.", flush=True)
if "--no-browser" not in sys.argv:
    webbrowser.open(url)
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
