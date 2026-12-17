"""
Optional durable storage for free hosts with an ephemeral disk (e.g. Hugging Face Spaces free tier).

If HF_TOKEN (a *write* token) and JEEQGEN_BACKUP_REPO (e.g. "Akshat5922/jeeqgen-data", a PRIVATE dataset)
are set, the two SQLite databases (student profiles + usage/money) are:
  * restored from the dataset at start-up when the local copy is missing, and
  * uploaded every JEEQGEN_BACKUP_EVERY seconds (default 600) when they changed.
Uses SQLite's online backup API, so the copy is consistent while the app is running.
"""
import os
import sqlite3
import threading
import time

FILES = ["jeeqgen_users.db", "usage.db"]


def _cfg():
    token = os.environ.get("HF_TOKEN", "").strip()
    repo = os.environ.get("JEEQGEN_BACKUP_REPO", "").strip()
    return (token, repo) if token and repo else (None, None)


def enabled() -> bool:
    return all(_cfg())


_status = {"enabled": False, "last_upload": None, "last_error": "", "restored": []}


def status() -> dict:
    return dict(_status, enabled=enabled())


def restore(data_dir: str):
    token, repo = _cfg()
    if not token:
        return
    try:
        from huggingface_hub import hf_hub_download, create_repo
        create_repo(repo, repo_type="dataset", private=True, exist_ok=True, token=token)
        os.makedirs(data_dir, exist_ok=True)
        for f in FILES:
            dst = os.path.join(data_dir, f)
            if os.path.exists(dst):
                continue
            try:
                p = hf_hub_download(repo, f, repo_type="dataset", token=token, local_dir=data_dir)
                if os.path.abspath(p) != os.path.abspath(dst):
                    os.replace(p, dst)
                _status["restored"].append(f)
                print(f"[backup] restored {f} from {repo}", flush=True)
            except Exception as exc:                 # first run: nothing to restore yet
                print(f"[backup] no remote copy of {f}: {exc.__class__.__name__}", flush=True)
    except Exception as exc:
        _status["last_error"] = str(exc)[:200]
        print(f"[backup] restore failed: {exc}", flush=True)


def _snapshot(src: str, dst: str):
    s = sqlite3.connect(src, timeout=15)
    d = sqlite3.connect(dst)
    with d:
        s.backup(d)
    s.close(); d.close()


def upload_now(data_dir: str) -> bool:
    token, repo = _cfg()
    if not token:
        return False
    try:
        from huggingface_hub import HfApi, CommitOperationAdd
        tmp = os.path.join(data_dir, ".backup")
        os.makedirs(tmp, exist_ok=True)
        ops = []
        for f in FILES:
            src = os.path.join(data_dir, f)
            if os.path.exists(src):
                _snapshot(src, os.path.join(tmp, f))
                ops.append(CommitOperationAdd(path_in_repo=f, path_or_fileobj=os.path.join(tmp, f)))
        if ops:
            HfApi(token=token).create_commit(repo, ops, repo_type="dataset", commit_message="JEEQGen backup")
        _status.update(last_upload=time.time(), last_error="")
        return True
    except Exception as exc:
        _status["last_error"] = str(exc)[:200]
        print(f"[backup] upload failed: {exc}", flush=True)
        return False


def start(data_dir: str):
    if not enabled() or _status["enabled"]:
        return
    _status["enabled"] = True
    every = int(os.environ.get("JEEQGEN_BACKUP_EVERY", "600"))

    def loop():
        last_sig = None
        while True:
            time.sleep(every)
            sig = tuple(os.path.getmtime(os.path.join(data_dir, f + suf)) if os.path.exists(os.path.join(data_dir, f + suf)) else 0
                        for f in FILES for suf in ("", "-wal"))
            if sig != last_sig and upload_now(data_dir):
                last_sig = sig
    threading.Thread(target=loop, daemon=True, name="jeeqgen-backup").start()
