"""
Web utilities — LaTeX normalisation and markdown-to-HTML rendering.
"""

import re
import markdown


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX delimiter normaliser
# ─────────────────────────────────────────────────────────────────────────────

def normalize_latex(text: str) -> str:
    r"""
    Normalise LaTeX formatting to ensure consistent MathJax rendering.
    Converts various delimiter formats to MathJax-compatible form:
    - Single $ for inline math  → \( \)
    - Double $$                 → kept as $$
    """
    if not text:
        return text

    # Step 1: protect existing correct delimiters
    inline_protected:  list = []
    display_protected: list = []

    def _protect_inline(match):
        inline_protected.append(match.group(0))
        return f"<<INLINE{len(inline_protected)-1}>>"

    def _protect_display(match):
        display_protected.append(match.group(0))
        return f"<<DISPLAY{len(display_protected)-1}>>"

    text = re.sub(r'\\\((?:[^\\]|\\(?!\)))*?\\\)', _protect_inline, text)
    text = re.sub(r'\$\$(?:[^$]|\$(?!\$))+?\$\$', _protect_display, text)

    # Step 2: convert lone $...$ to \( \)
    text = re.sub(r'(?<!\$)\$(?!\$)([^$]+?)\$(?!\$)', r'\\(\1\\)', text)

    # Step 3: convert some common plain-text math patterns
    subpart_labels: list = []

    def _protect_subpart(match):
        subpart_labels.append(match.group(0))
        return f"<<SUBPART{len(subpart_labels)-1}>>"

    text = re.sub(r'\(([a-z]|[ivxlcdm]+)\)(?=\s)', _protect_subpart, text, flags=re.IGNORECASE)
    text = re.sub(r'\(([A-Z][A-Za-z]*(?:_\{?[0-9A-Za-z]+\}?)+)\)', r'\\(\1\\)', text)
    text = re.sub(r'\(([A-Z][A-Za-z]*_[0-9A-Za-z]+)\)',             r'\\(\1\\)', text)
    text = re.sub(r'\(([A-Z])\)(?!\))',                              r'\\(\1\\)', text)

    greek_letters = [
        'alpha','beta','gamma','delta','epsilon','zeta','eta','theta',
        'iota','kappa','lambda','mu','nu','xi','omicron','pi','rho',
        'sigma','tau','upsilon','phi','chi','psi','omega',
    ]
    for greek in greek_letters:
        text = re.sub(rf'\(\\*{greek}\)', rf'\\(\\{greek}\\)', text, flags=re.IGNORECASE)

    # Step 4: restore protected tokens
    for i, protected in enumerate(subpart_labels):
        text = text.replace(f"<<SUBPART{i}>>", protected)
    for i, protected in enumerate(inline_protected):
        text = text.replace(f"<<INLINE{i}>>", protected)
    for i, protected in enumerate(display_protected):
        text = text.replace(f"<<DISPLAY{i}>>", protected)

    return text


# ─────────────────────────────────────────────────────────────────────────────
# Markdown + LaTeX → HTML
# ─────────────────────────────────────────────────────────────────────────────

def render_solution_html(solution_raw: str) -> str:
    """Convert raw markdown + LaTeX solution text to rendered HTML."""
    solution_raw = normalize_latex(solution_raw or "")
    solution_raw = re.sub(r'\\\[', '$$', solution_raw)
    solution_raw = re.sub(r'\\\]', '$$', solution_raw)
    solution_raw = re.sub(r'(?m)^[ \t]*(?:>[ \t]*)+', '', solution_raw)
    solution_raw = re.sub(r'>\s*(\$\$)', r'\1', solution_raw)
    solution_raw = re.sub(r'(\$\$)\s*>', r'\1', solution_raw)

    latex_inline: list = []

    def _protect_inline(m):
        latex_inline.append(m.group(0))
        return f'\x00LATEXINLINE{len(latex_inline)-1}\x00'

    solution_raw = re.sub(r'\\\(.*?\\\)', _protect_inline, solution_raw, flags=re.DOTALL)

    latex_display: list = []

    def _protect_display(m):
        latex_display.append(m.group(0))
        return f'\x00LATEXDISPLAY{len(latex_display)-1}\x00'

    solution_raw = re.sub(r'\$\$.*?\$\$', _protect_display, solution_raw, flags=re.DOTALL)

    html = markdown.markdown(solution_raw, extensions=['extra', 'nl2br'])

    for i, tex in enumerate(latex_inline):
        html = html.replace(f'\x00LATEXINLINE{i}\x00', tex)
    for i, tex in enumerate(latex_display):
        html = html.replace(f'\x00LATEXDISPLAY{i}\x00', tex)
    return html


# ─────────────────────────────────────────────────────────────────────────────
# File-extension helper
# ─────────────────────────────────────────────────────────────────────────────

def ext_for_content_type(content_type: str, fallback_name: str = "") -> str:
    """Pick a safe file extension for a saved upload."""
    ct = (content_type or "").lower()
    mapping = {
        "image/png":  ".png",
        "image/jpeg": ".jpg",
        "image/jpg":  ".jpg",
        "image/webp": ".webp",
        "image/gif":  ".gif",
        "image/bmp":  ".bmp",
        "image/heic": ".heic",
        "image/heif": ".heif",
    }
    if ct in mapping:
        return mapping[ct]
    import os
    _, ext = os.path.splitext(fallback_name or "")
    ext = (ext or "").lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif"}:
        return ext
    return ".png"
