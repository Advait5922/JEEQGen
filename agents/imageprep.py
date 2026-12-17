"""Upload hygiene: orientation, size, contrast. Smaller images = faster, cheaper, more reliable reads."""

import io
from typing import Tuple

MAX_SIDE = 1800
MAX_BYTES_IN = 12 * 1024 * 1024


def prepare_image(data: bytes, mime: str = "image/png") -> Tuple[bytes, str]:
    """Return (jpeg_bytes, 'image/jpeg'); falls back to the original bytes if Pillow cannot decode."""
    try:
        from PIL import Image, ImageOps
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            im = im.convert("RGBA")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        w, h = im.size
        scale = MAX_SIDE / max(w, h)
        if scale < 1:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        g = ImageOps.autocontrast(im.convert("L"), cutoff=1)      # lifts faint pencil / shadowed photos
        im = Image.merge("RGB", (g, g, g)) if _is_mostly_gray(im) else ImageOps.autocontrast(im, cutoff=1)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=86, optimize=True)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        return data, mime or "image/png"


def _is_mostly_gray(im) -> bool:
    small = im.resize((64, 64))
    px = list(small.getdata())
    off = sum(1 for r, g, b in px if max(r, g, b) - min(r, g, b) > 40)
    return off / len(px) < 0.05
