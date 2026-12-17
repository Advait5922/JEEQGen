"""Hugging Face Space entry (free Gradio/ZeroGPU tier). The Space's own app.py clones this repo into ./src and execs
this file. Serves the FastAPI app on :7860 and mounts a tiny Gradio status page at /status."""
import os, subprocess, sys

SRC = os.path.abspath("src") if os.path.isdir(os.path.join("src", "web")) else os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(SRC, "requirements.txt")], check=False)
os.environ.setdefault("JEEQGEN_DISABLE_RAG", "1")
os.environ.setdefault("JEEQGEN_DATA_DIR", "/data" if os.access("/data", os.W_OK) else "/tmp/jeeqgen-data")
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("JEEQGEN_DAILY_CALL_CAP", "1500")
os.makedirs(os.environ["JEEQGEN_DATA_DIR"], exist_ok=True)
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.chdir(SRC)

from web.backup import restore            # noqa: E402  bring back profiles + usage history before the DB opens
restore(os.environ["JEEQGEN_DATA_DIR"])

os.environ["GRADIO_SSR_MODE"] = "false"   # Gradio's Node SSR server would otherwise grab port 7860
import gradio as gr                     # noqa: E402
import uvicorn                          # noqa: E402
from web.server import app as api       # noqa: E402

try:                                    # ZeroGPU refuses to start without one @spaces.GPU function (never called)
    import spaces

    @spaces.GPU
    def _noop():
        return "ok"
except ImportError:
    pass

with gr.Blocks(title="JEEQGen status") as status:
    gr.Markdown("### JEEQGen is running – open the app at [/](/)")

try:
    application = gr.mount_gradio_app(api, status, path="/status", ssr_mode=False)
except TypeError:
    application = gr.mount_gradio_app(api, status, path="/status")

import socket                           # noqa: E402
PORT = int(os.environ.get("PORT", 7860))
with socket.socket() as _s:
    busy = _s.connect_ex(("127.0.0.1", PORT)) == 0
if busy:                                # diagnostics: who already holds the port?
    print(f"[hf_space] port {PORT} is already in use; processes:", flush=True)
    subprocess.run("ps -eo pid,ppid,cmd | head -40", shell=True)
uvicorn.run(application, host="0.0.0.0", port=PORT, proxy_headers=True, forwarded_allow_ips="*")
