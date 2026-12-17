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

import gradio as gr                     # noqa: E402
import uvicorn                          # noqa: E402
from web.server import app as api       # noqa: E402

try:
    import spaces                       # ZeroGPU runtime wants one GPU-decorated function; it is never called

    @spaces.GPU
    def _noop():
        return "ok"
except Exception:
    pass

with gr.Blocks(title="JEEQGen status") as status:
    gr.Markdown("### JEEQGen is running – open the app at [/](/)")

application = gr.mount_gradio_app(api, status, path="/status")
uvicorn.run(application, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), proxy_headers=True, forwarded_allow_ips="*")
