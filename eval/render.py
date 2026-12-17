"""Render a list of lines as a handwriting-style page photo (a proxy, not a real scan)."""
import os, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps

_FONT_CANDIDATES = [
    os.environ.get("JEEQGEN_EVAL_FONT", ""),
    "C:/Windows/Fonts/segoepr.ttf", "C:/Windows/Fonts/segoesc.ttf", "C:/Windows/Fonts/ariali.ttf",
    "/usr/share/fonts/truetype/google-fonts/ofl/comicrelief/ComicRelief-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
]


def _font(size):
    for p in _FONT_CANDIDATES:
        if p and os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def render_page(lines, seed=0, blank=False, size=(1100, 1400), hard=None):
    rnd = random.Random(seed)
    hard = (os.environ.get('JEEQGEN_EVAL_HARD', '') == '1') if hard is None else hard
    paper = Image.new("RGB", size, (rnd.randint(236, 250), rnd.randint(234, 248), rnd.randint(225, 240)))
    d = ImageDraw.Draw(paper)
    for y in range(120, size[1], 70):                                   # ruled lines
        d.line([(40, y), (size[0] - 40, y)], fill=(175, 190, 215), width=2)
    if not blank:
        longest = max((len(l) for l in lines), default=1)
        font = _font(max(26, min(40, int(40 * 52 / longest))))
        y = 70
        for ln in lines:
            x = 70 + rnd.randint(-6, 12)
            for ch in ln:                                               # per-glyph jitter
                if ch == " ":
                    x += 14; continue
                g = Image.new("RGBA", (70, 80), (0, 0, 0, 0))
                ImageDraw.Draw(g).text((10, 10), ch, font=font, fill=(25 + rnd.randint(0, 25), 25, 60 + rnd.randint(0, 40), 255))
                g = g.rotate(rnd.uniform(-5, 5), resample=Image.BICUBIC)
                paper.paste(g, (int(x), int(y + rnd.randint(-4, 4))), g)
                x += font.getlength(ch) + rnd.uniform(-1.5, 2.5)
            y += 70
    paper = paper.filter(ImageFilter.GaussianBlur(1.4 if hard else 0.7))
    if hard:                                                            # phone-photo look: uneven light, low contrast, tilt
        sh = Image.linear_gradient("L").rotate(rnd.choice([0, 90, 180, 270])).resize(size)
        paper = Image.composite(paper, Image.blend(paper, Image.new("RGB", size, (90, 85, 80)), 0.55), sh)
        paper = Image.blend(paper, Image.new("RGB", size, (200, 195, 185)), 0.25)
    paper = paper.rotate(rnd.uniform(-4.5, 4.5) if hard else rnd.uniform(-1.8, 1.8), resample=Image.BICUBIC, fillcolor=(235, 233, 225))
    px = paper.load()
    for _ in range(9000):                                               # speckle noise
        px[rnd.randrange(size[0]), rnd.randrange(size[1])] = (rnd.randint(120, 200),) * 3
    if not hard:
        paper = ImageOps.autocontrast(paper, cutoff=0)
    return paper


def to_jpeg_bytes(img, q=80):
    import io
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); return b.getvalue()
