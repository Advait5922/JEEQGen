"""Zip what the Colab notebooks need: data/train.jsonl, data/val.jsonl and the animator package.

    python -m finetune.make_bundle --data finetune/data --out colab_bundle.zip
Upload colab_bundle.zip to Google Drive -> MyDrive/jeeqgen_animator/ (both notebooks look there first).
"""
import argparse
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "finetune", "data"))
    ap.add_argument("--out", default="colab_bundle.zip")
    ap.add_argument("--seed", nargs="*", default=[], help="validated pairs.jsonl files to start the dataset from")
    ap.add_argument("--db", default=None, help="JEEQGen SQLite DB: reuse your own verified questions (stays in your Drive)")
    a = ap.parse_args()
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("train.jsonl", "val.jsonl"):
            p = os.path.join(a.data, f)
            if os.path.exists(p):
                z.write(p, f"data/{f}")
            else:
                print(f"note: {p} missing (fine for the render notebook)")
        for i, p in enumerate(a.seed):
            if os.path.exists(p):
                z.write(p, f"data/seed/seed{i}.jsonl")
        if a.db and os.path.exists(a.db):
            z.write(a.db, "data/jeeqgen.db")
        for dirpath, _, files in os.walk(os.path.join(ROOT, "finetune")):
            for f in files:
                if f.endswith(".py"):
                    full = os.path.join(dirpath, f)
                    z.write(full, os.path.relpath(full, ROOT))
        for dirpath, _, files in os.walk(os.path.join(ROOT, "animator")):
            for f in files:
                if f.endswith((".py", ".json")):
                    full = os.path.join(dirpath, f)
                    z.write(full, os.path.relpath(full, ROOT))
    print(f"wrote {a.out} ({os.path.getsize(a.out) // 1024} KB)")


if __name__ == "__main__":
    main()
