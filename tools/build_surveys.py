"""Assemble surveys_src/* into templates/survey_<kind>.html (served by the app) and surveys/<name>.html (standalone)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = lambda p: open(os.path.join(ROOT, "surveys_src", p), encoding="utf-8").read()

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><title>{title}</title>
<style>{css}</style></head>
<body><div id="app"></div>
<script>window.SURVEY_DATA={data};window.JEEQGEN_BASE={base};</script>
<script>{common}</script>
<script>{form}</script>
</body></html>"""

FORMS = {"aspirants": ("JEE aspirants study · JEEQGen", "JEE_Aspirants_Survey"),
         "iitians": ("IITians study · JEEQGen", "IITians_Survey")}


def main(base=""):
    items_path = os.path.join(ROOT, "static", "survey_items.json")
    data = {"items": [], "diagnoses": []}
    if os.path.exists(items_path):
        raw = json.load(open(items_path, encoding="utf-8"))
        data = raw if isinstance(raw, dict) else {"items": raw, "diagnoses": []}
        data["items"] = [{k: v for k, v in i.items() if k != "answer"} for i in data.get("items", [])]
    os.makedirs(os.path.join(ROOT, "surveys"), exist_ok=True)
    for kind, (title, name) in FORMS.items():
        html = PAGE.format(title=title, css=S("common.css"), common=S("common.js"), form=S(kind + ".js"),
                           data=json.dumps(data if kind == "iitians" else {}, ensure_ascii=False).replace("</", "<\\/"),
                           base=json.dumps(base))
        open(os.path.join(ROOT, "templates", f"survey_{kind}.html"), "w", encoding="utf-8").write(html)
        open(os.path.join(ROOT, "surveys", name + ".html"), "w", encoding="utf-8").write(html)
        print("built", kind, len(html) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
