"""
Builds and renders a SceneSpec inside Blender.

    blender -b --factory-startup -P animator/blender_scene.py -- job.json

job.json = {"spec": {...normalized SceneSpec...}, "timings": [[start, end], ...] (seconds, one per beat),
            "out": "clip.mp4" (or a folder for PNG frames), "engine": "EEVEE|WORKBENCH|CYCLES",
            "res": [1280, 720], "fps": 24, "samples": 16, "dry": false, "still": null}

Also works with the `bpy` pip module (python animator/blender_scene.py job.json).
Everything is low-poly and emission-lit so a 20 s clip renders in about 1-3 minutes with EEVEE on a laptop.
"""
import json
import math
import os
import sys

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from animator.spec import COLORS, ELEMENTS, eval_fn   # noqa: E402

BG = (0.012, 0.016, 0.03)
SEG = 20                     # circle segments: low-poly but smooth enough at 720p
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
]


# ─────────────────────────────────────────────────────────────────────────────
# Scene, materials, text
# ─────────────────────────────────────────────────────────────────────────────

class Ctx:
    def __init__(self, job):
        self.job = job
        self.fps = int(job.get("fps", 24))
        self.font = None
        self.groups = {}          # id -> empty
        self.curves = {}          # id -> [curve objects] (for grow / flow)
        self.base_scale = {}      # id -> Vector
        self.label_holders = {}
        self.label_spots = []
        self.callouts = []
        self.cam = None
        self.cam_target = None

    def f(self, t):              # seconds -> frame
        return 1 + int(round(t * self.fps))


def reset_scene(ctx: Ctx):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = ctx.fps
    w, h = ctx.job.get("res", [1280, 720])
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = int(w), int(h), 100
    world = bpy.data.worlds.new("World")
    sc.world = world
    world.use_nodes = True
    bgn = world.node_tree.nodes.get("Background")
    bgn.inputs[0].default_value = (*BG, 1)
    bgn.inputs[1].default_value = 1.0
    world.color = BG                                       # Workbench background
    try:
        sc.view_settings.view_transform = "Standard"
    except Exception:
        pass
    for p in [ctx.job.get("font")] + FONT_CANDIDATES:      # after the reset, which clears loaded fonts
        if p and os.path.exists(p):
            try:
                ctx.font = bpy.data.fonts.load(p, check_existing=True)
                break
            except Exception:
                pass


_mats = {}


def mat(color, emission=0.0, alpha=1.0, metallic=0.0, rough=0.45, key=None):
    """One principled material; emission makes thin lines/arrows readable without lighting tricks."""
    rgb = COLORS.get(color, color) if isinstance(color, str) else color
    k = key or (tuple(rgb), emission, alpha, metallic, rough)
    if key is None and k in _mats:
        return _mats[k]
    m = bpy.data.materials.new(f"m{len(_mats)}")
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metallic
    if emission > 0:
        for name in ("Emission Color", "Emission"):
            if name in p.inputs:
                p.inputs[name].default_value = (*rgb, 1)
                break
        p.inputs["Emission Strength"].default_value = emission
    if alpha < 1:
        p.inputs["Alpha"].default_value = alpha
        for attr, val in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
            try:
                setattr(m, attr, val)
            except Exception:
                pass
        try:
            m.use_backface_culling = False
            m.show_transparent_back = False
        except Exception:
            pass
    m.diffuse_color = (*rgb, alpha)            # workbench uses this
    _mats[k] = m
    return m


def link(obj, parent=None):
    bpy.context.scene.collection.objects.link(obj) if obj.name not in bpy.context.scene.collection.objects else None
    if parent is not None:
        obj.parent = parent
    return obj


def mesh_obj(name, bm, material, parent=None, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for poly in me.polygons:
            poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    me.materials.append(material)
    return link(ob, parent)


def text_obj(body, size=0.32, color="white", parent=None, loc=(0, 0, 0), face_camera=True, emission=2.0,
             align="CENTER"):
    cu = bpy.data.curves.new("txt", "FONT")
    cu.body = str(body)
    cu.size = size * (getattr(CTX, "ls", 1.0) if face_camera else 1.0)     # labels grow with the scene
    cu.align_x = align
    cu.align_y = "CENTER"
    if CTX.font:
        cu.font = CTX.font
    ob = bpy.data.objects.new("txt", cu)
    ob.data.materials.append(mat(color, emission=emission))
    link(ob, parent)
    ob.location = loc
    if face_camera and CTX.cam is not None:
        c = ob.constraints.new("COPY_ROTATION")
        c.target = CTX.cam
    return ob


def group(oid, anchor):
    e = bpy.data.objects.new(oid, None)
    e.empty_display_size = 0.2
    link(e)
    e.location = Vector(anchor)
    CTX.groups[oid] = e
    return e


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers (bmesh, no operators: fast and deterministic)
# ─────────────────────────────────────────────────────────────────────────────

def bm_sphere(r, seg=SEG, rings=None):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings or max(8, seg // 2), radius=r)
    return bm


def bm_cyl(r1, r2, depth, seg=SEG, cap=True):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=seg, radius1=r1, radius2=r2, depth=depth)
    return bm


def bm_box(dims):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(dims), verts=bm.verts)
    return bm


def bm_torus(R, r, seg=32, seg2=10):
    bm = bmesh.new()
    rings = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        ring = []
        for j in range(seg2):
            b = 2 * math.pi * j / seg2
            ring.append(bm.verts.new(((R + r * math.cos(b)) * math.cos(a), (R + r * math.cos(b)) * math.sin(a), r * math.sin(b))))
        rings.append(ring)
    for i in range(seg):
        for j in range(seg2):
            a, b = rings[i], rings[(i + 1) % seg]
            bm.faces.new((a[j], b[j], b[(j + 1) % seg2], a[(j + 1) % seg2]))
    return bm


def bm_lathe(profile, seg=SEG):
    """Revolve [(radius, z), ...] around z."""
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z))
                      for i in range(seg)])
    for k in range(len(rings) - 1):
        for i in range(seg):
            a, b = rings[k], rings[k + 1]
            try:
                bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]))
            except ValueError:
                pass
    return bm


def rot_to(direction):
    d = Vector(direction)
    if d.length < 1e-9:
        return Euler((0, 0, 0))
    return Vector((0, 0, 1)).rotation_difference(d.normalized()).to_euler()


def euler_deg(rot):
    return Euler([math.radians(a) for a in (rot or (0, 0, 0))])


def cyl_between(a, b, r, material, parent, origin, seg=12):
    a, b = Vector(a), Vector(b)
    d = b - a
    ob = mesh_obj("seg", bm_cyl(r, r, max(d.length, 1e-4), seg), material, parent)
    ob.location = (a + b) / 2 - Vector(origin)
    ob.rotation_euler = rot_to(d)
    return ob


def poly_curve(name, pts, r, material, parent, origin, dashed=False, closed=False):
    """Polyline curve with a round bevel. Grows with bevel_factor_end; dashes are separate splines."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    P = [Vector(p) - Vector(origin) for p in pts]
    chunks = [P]
    if dashed:
        dense = densify(P, 0.18)
        chunks = [dense[i:i + 2] for i in range(0, len(dense) - 1, 2)]
    for ch in chunks:
        sp = cu.splines.new("POLY")
        sp.points.add(len(ch) - 1)
        for i, p in enumerate(ch):
            sp.points[i].co = (p.x, p.y, p.z, 1)
        sp.use_cyclic_u = closed
    ob = bpy.data.objects.new(name, cu)
    cu.materials.append(material)
    link(ob, parent)
    return ob


def densify(P, step):
    out = [P[0]]
    for a, b in zip(P, P[1:]):
        n = max(1, int((b - a).length / step))
        for i in range(1, n + 1):
            out.append(a.lerp(b, i / n))
    return out


def arrow_parts(length, r, material, parent):
    head = min(0.32, max(0.12, length * 0.28))
    shaft = mesh_obj("shaft", bm_cyl(r, r, max(length - head, 1e-3), 10), material, parent)
    shaft.location = (0, 0, (length - head) / 2)
    cone = mesh_obj("head", bm_cyl(r * 3.2, 0.0, head, 14), material, parent)
    cone.location = (0, 0, length - head / 2)
    return shaft, cone


def arrowhead_at(p_from, p_to, r, material, parent, origin):
    d = Vector(p_to) - Vector(p_from)
    if d.length < 1e-6:
        return
    h = r * 6
    cone = mesh_obj("ah", bm_cyl(r * 2.6, 0.0, h, 12), material, parent)
    cone.location = Vector(p_to) - Vector(origin) - d.normalized() * h / 2
    cone.rotation_euler = rot_to(d)


def sphere_dirs(n):
    out, ga = [], math.pi * (3 - math.sqrt(5))
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(1 - z * z)
        out.append(Vector((r * math.cos(ga * i), r * math.sin(ga * i), z)))
    return out


def label_holder(g):
    """Labels follow the object's position and scale but not its rotation (a spinning ring keeps its label on top)."""
    h = CTX.label_holders.get(g.name)
    if h is None:
        h = bpy.data.objects.new(g.name + "_labels", None)
        link(h)
        for kind in ("COPY_LOCATION", "COPY_SCALE"):
            c = h.constraints.new(kind)
            c.target = g
        CTX.label_holders[g.name] = h
    return h


def _screen_axes():
    """Screen right/up vectors for the opening camera view (labels are laid out for that view)."""
    fwd = -VIEW_DIRS.get(CTX.view, VIEW_DIRS["iso"]).normalized()
    right = fwd.cross(Vector((0, 0, 1)))
    right = right.normalized() if right.length > 1e-6 else Vector((1, 0, 0))
    return right, right.cross(fwd).normalized()


def callout(text, anchor, size, color, g, nudge=None):
    """Ask for a label near `anchor` (world). It is placed later, once every object exists, in a spot that
    doesn't cover the diagram (see place_callouts)."""
    if text is None or str(text).strip() == "":
        return
    CTX.callouts.append({"text": str(text), "anchor": Vector(anchor), "size": size, "color": color, "g": g,
                         "pref": Vector(nudge) if nudge is not None else None})


def _geometry_points(right, up):
    """Sample points (screen u, v, weight) covering every visible mesh and curve: vertices, filled faces, curve
    lines. A label's cost is how many of these it would hide."""
    bpy.context.view_layer.update()
    pts = [(q.dot(right), q.dot(up), 1.0) for q in swept_points(CTX.spec)] if getattr(CTX, "spec", None) else []
    for ob in bpy.context.scene.objects:
        if ob.type not in ("MESH", "CURVE") or ob.name.startswith(("hudbg", "dot", "lblbg", "lead")):
            continue
        if ob.parent is CTX.cam:
            continue
        w = 1.0
        try:
            m0 = ob.data.materials[0]
            if m0.diffuse_color[3] < 0.5:
                w = 0.25                      # see-through shells: covering them matters less
        except Exception:
            pass
        M = ob.matrix_world
        if ob.type == "MESH":
            me = ob.data
            vs = me.vertices
            step = max(1, len(vs) // 250)
            for i in range(0, len(vs), step):
                q = M @ vs[i].co
                pts.append((q.dot(right), q.dot(up), w))
            for poly in me.polygons:          # big flat faces (inclines, plates) have few vertices: fill them
                a = poly.area * (M.median_scale ** 2)
                if a > 0.15:
                    c = M @ poly.center
                    corners = [M @ vs[k].co for k in poly.vertices]
                    n = min(30, int(a / 0.12))
                    for j in range(n):
                        t = (j + 0.5) / n
                        k = corners[j % len(corners)]
                        q = c.lerp(k, t * 0.9)
                        pts.append((q.dot(right), q.dot(up), w))
        else:
            for sp in ob.data.splines:
                P = [M @ Vector(pt.co[:3]) for pt in sp.points] or [M @ b.co for b in sp.bezier_points]
                for a, b in zip(P, P[1:]):
                    n = max(1, int((b - a).length / 0.15))
                    for j in range(n + 1):
                        q = a.lerp(b, j / n)
                        pts.append((q.dot(right), q.dot(up), w * 0.8))
    return pts


def place_callouts():
    """Put every label where it hides the least of the diagram, stays on screen and off the caption bars,
    and doesn't touch other labels; draw a thin leader line back to its object when it had to move away."""
    if not CTX.callouts:
        return
    right, up = _screen_axes()
    pts = _geometry_points(right, up)
    cu, cv = CTX.center.dot(right), CTX.center.dot(up)
    cam = CTX.cam.data
    w, h = bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y
    half_w = cam.sensor_width / cam.lens / 2 * CTX.dist
    half_h = half_w * h / w
    top_band, bottom_band = cv + half_h * 0.66, cv - half_h * 0.56      # FIND card / caption bars
    placed = []
    dirs = [(math.cos(a), math.sin(a)) for a in [math.pi / 2 + k * math.pi / 6 for k in range(12)]]
    # big labels first: they have the fewest good spots
    for c in sorted(CTX.callouts, key=lambda c: -len(c["text"]) * c["size"]):
        s = c["size"] * CTX.ls
        hw, hh = max(0.22, 0.27 * s * len(c["text"])) + 0.06, 0.6 * s + 0.05
        au, av = c["anchor"].dot(right), c["anchor"].dot(up)
        best, best_cost = None, 1e18
        radii = [0.0, 0.6, 1.0, 1.5, 2.1, 2.8, 3.6]
        for r in radii:
            for dx, dy in (dirs if r else [(0.0, 0.0)]):
                u = au + dx * r * (hw * 0.9 + hh)
                v = av + dy * r * (hh * 2.0 + 0.15)
                cover = sum(pw for (pu, pv, pw) in pts if abs(pu - u) < hw and abs(pv - v) < hh)
                clash = sum(1 for (u2, v2, hw2, hh2) in placed if abs(u - u2) < hw + hw2 + 0.05 and abs(v - v2) < hh + hh2 + 0.04)
                off = max(0.0, abs(u - cu) + hw - half_w * 0.95) + max(0.0, v + hh - top_band) + max(0.0, bottom_band - (v - hh))
                cost = cover * 6 + clash * 400 + off * 1500 + r * 7 + (0 if dy >= 0 else 2 * r)
                if cost < best_cost:
                    best, best_cost = (u, v), cost
            if best_cost < 2:                 # good enough: stay close to the object
                break
        u, v = best
        placed.append((u, v, hw, hh))
        world = c["anchor"] + right * (u - au) + up * (v - av)
        holder = label_holder(c["g"])
        rel = world - c["g"].location
        ob = text_obj(c["text"], size=c["size"], color=c["color"], parent=holder, loc=rel)
        bpy.context.view_layer.update()
        tw, th = ob.dimensions.x or hw * 2, ob.dimensions.y or hh * 2
        bg = mesh_obj("lblbg", bm_box((tw + 0.14 * CTX.ls, th + 0.1 * CTX.ls, 0.001)), mat("black", alpha=0.5), ob, smooth=False)
        # centre the plate on the glyphs (Blender centres text on its baseline box, not its ink)
        loc = sum((Vector(v) for v in ob.bound_box), Vector()) / 8
        bg.location = (loc.x, loc.y, -0.02)   # a soft dark plate behind the text keeps it readable on anything
        if (Vector((u, v)) - Vector((au, av))).length > max(hw, hh) * 1.3 + 0.2:
            tip = world - (right * (u - au) + up * (v - av)).normalized() * hh   # stop at the plate's edge
            turns = {a.get("id") for b in (CTX.spec or {}).get("beats") or [] for a in (b.get("do") or [])
                     if isinstance(a, dict) and a.get("act") in ("rotate", "spin")}
            # touch the object itself; for objects that turn, touch the pivot, the one point that stays put
            end = c["g"].location.copy() if c["g"].name in turns else (_nearest_on(c["g"], tip) or c["anchor"])
            poly_curve("lead", [end, tip], 0.008 * CTX.ls, mat("grey", emission=1.2), holder, c["g"].location)


def _nearest_on(g, p):
    """Closest vertex of the object's own meshes to point p (world), for leader lines that end on the object."""
    best, bd = None, 1e9
    for ob in [g] + list(g.children_recursive):
        if ob.type != "MESH" or ob.name.startswith(("lblbg", "lead", "dot")) or ob.parent is CTX.cam:
            continue
        M, vs = ob.matrix_world, ob.data.vertices
        for i in range(0, len(vs), max(1, len(vs) // 200)):
            q = M @ vs[i].co
            d = (q - p).length
            if d < bd:
                best, bd = q, d
    return best


def label_for(g, o, offset):
    if o.get("label"):
        callout(o["label"], g.location + Vector(offset), 0.30, "white", g)


# ─────────────────────────────────────────────────────────────────────────────
# Primitive builders: each returns the group empty
# ─────────────────────────────────────────────────────────────────────────────

def build(o):
    t = o["type"]
    fn = BUILDERS.get(t)
    return fn(o)


def _solid(o, bm, lift):
    g = group(o["id"], o["pos"])
    ob = mesh_obj(o["id"] + "_m", bm, mat(o["color"], alpha=o.get("opacity", 1.0)), g)
    if "rot" in o:
        ob.rotation_euler = euler_deg(o["rot"])
    label_for(g, o, (0, 0, lift + 0.35))
    return g


def b_sphere(o):
    r = o.get("size", 0.5)
    c = Vector(o["pos"])
    inside = any(Vector(p).__sub__(c).length < r * 0.98 for x in CTX.spec["objects"] if x is not o
                 for k in ("pos", "from", "to", "at") if k in x for p in [x[k]])
    if inside and "opacity" not in o:
        o = dict(o, opacity=0.28)          # a planet / shell with things inside it: show the inside
    return _solid(o, bm_sphere(r, 32 if r > 1.5 else SEG), r)


def b_box(o):
    d = o.get("dims") or [o.get("size", 1)] * 3
    return _solid(o, bm_box(d), d[2] / 2)


def b_cylinder(o):
    r, h = o.get("size", 0.5), o.get("height", 1.0)
    return _solid(o, bm_cyl(r, r, h), h / 2)


def b_cone(o):
    r, h = o.get("size", 0.5), o.get("height", 1.0)
    return _solid(o, bm_cyl(r, 0.0, h), h / 2)


def b_ring(o):
    R = o.get("size", 1.5)
    g = group(o["id"], o["pos"])
    ob = mesh_obj(o["id"] + "_m", bm_torus(R, o.get("thickness", 0.06)), mat(o["color"], emission=0.3, metallic=0.3), g)
    ob.rotation_euler = euler_deg(o.get("rot"))
    label_for(g, o, (0, 0, R + 0.35))
    return g


def b_plane(o):
    s = o.get("size", 4)
    g = group(o["id"], o["pos"])
    ob = mesh_obj(o["id"] + "_m", bm_box((s, s, 0.04)), mat(o["color"], alpha=o.get("opacity", 1.0), rough=0.8), g, smooth=False)
    ob.rotation_euler = euler_deg(o.get("rot"))
    label_for(g, o, (0, 0, 0.35))
    return g


def b_incline(o):
    L, ang = o.get("size", 4.0), math.radians(o.get("angle", 30))
    h, w = L * math.tan(ang), 1.6
    g = group(o["id"], o["pos"])
    bm = bmesh.new()
    v = [bm.verts.new(p) for p in [(-L / 2, -w / 2, 0), (L / 2, -w / 2, 0), (L / 2, -w / 2, h),
                                   (-L / 2, w / 2, 0), (L / 2, w / 2, 0), (L / 2, w / 2, h)]]
    for f in [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (0, 2, 5, 3)]:
        bm.faces.new([v[i] for i in f])
    mesh_obj(o["id"] + "_m", bm, mat(o["color"], rough=0.7), g, smooth=False)
    # angle arc at the bottom-left corner
    arc = [(-L / 2 + 0.8 * math.cos(a), -w / 2 - 0.01, 0.8 * math.sin(a)) for a in [ang * i / 10 for i in range(11)]]
    poly_curve("arc", [Vector(p) + Vector(o["pos"]) for p in arc], 0.015, mat("yellow", emission=2), g, o["pos"])
    text_obj(f"{o.get('angle', 30):g}°", size=0.26, color="yellow", parent=g, loc=(-L / 2 + 1.15, -w / 2 - 0.05, 0.22))
    label_for(g, o, (0, 0, h + 0.4))
    return g


def b_rod(o):
    g = group(o["id"], o["from"])
    cyl_between(o["from"], o["to"], o.get("thickness", 0.05), mat(o["color"], metallic=0.4), g, o["from"])
    mid = (Vector(o["from"]) + Vector(o["to"])) / 2 - Vector(o["from"])
    label_for(g, o, mid + Vector((0, 0, 0.35)))
    return g


def b_spring(o):
    a, b = Vector(o["from"]), Vector(o["to"])
    d = b - a
    n, r = int(o.get("coils", 8)), o.get("thickness", 0.18)
    q = Vector((0, 0, 1)).rotation_difference(d.normalized()) if d.length > 1e-6 else None
    pts = []
    steps = n * 12
    for i in range(steps + 1):
        s = i / steps
        lead = 0.08 if s < 0.06 or s > 0.94 else 1.0
        p = Vector((r * lead * math.cos(2 * math.pi * n * s), r * lead * math.sin(2 * math.pi * n * s), d.length * s))
        pts.append(a + (q @ p if q else p))
    g = group(o["id"], o["from"])
    poly_curve(o["id"] + "_c", pts, 0.022, mat(o["color"], metallic=0.6, emission=0.3), g, o["from"])
    label_for(g, o, d / 2 + Vector((0, 0, r + 0.35)))
    return g


def b_string(o):
    g = group(o["id"], o["points"][0])
    c = poly_curve(o["id"] + "_c", o["points"], 0.014, mat(o["color"], emission=0.6), g, o["points"][0])
    CTX.curves[o["id"]] = [c]
    label_for(g, o, Vector(o["points"][len(o["points"]) // 2]) - Vector(o["points"][0]) + Vector((0, 0, 0.3)))
    return g


def b_pulley(o):
    r = o.get("size", 0.5)
    g = group(o["id"], o["pos"])
    wheel = mesh_obj(o["id"] + "_m", bm_cyl(r, r, 0.18, 24), mat(o["color"], metallic=0.5), g)
    hub = mesh_obj(o["id"] + "_h", bm_cyl(r * 0.18, r * 0.18, 0.26, 12), mat("black"), g)
    for ob in (wheel, hub):
        ob.rotation_euler = Euler((math.pi / 2, 0, 0))
    if "rot" in o:
        g.rotation_euler = euler_deg(o["rot"])
    label_for(g, o, (0, 0, r + 0.35))
    return g


def b_arrow(o):
    a, b = Vector(o["from"]), Vector(o["to"])
    g = group(o["id"], o["from"])
    inner = bpy.data.objects.new(o["id"] + "_dir", None)
    link(inner, g)
    inner.rotation_euler = rot_to(b - a)
    arrow_parts((b - a).length, o.get("thickness", 0.035), mat(o["color"], emission=1.5), inner)
    CTX.curves.setdefault("_grow_scale", {})[o["id"]] = inner        # grow = scale this along local z
    label_for(g, o, (b - a) + (b - a).normalized() * 0.5 + Vector((0, 0, 0.28)))
    return g


def b_axes(o):
    s = o.get("size", 3.0)
    g = group(o["id"], o["pos"])
    names = o.get("labels") or ["x", "y", "z"]
    for k, (d, c) in enumerate(((Vector((1, 0, 0)), "red"), (Vector((0, 1, 0)), "green"), (Vector((0, 0, 1)), "blue"))):
        inner = bpy.data.objects.new("ax", None)
        link(inner, g)
        inner.rotation_euler = rot_to(d)
        arrow_parts(s, 0.02, mat(c, emission=1.2), inner)
        if k < len(names) and names[k]:
            text_obj(names[k], size=0.3, color=c, parent=g, loc=d * (s + 0.3))
    return g


def b_point(o):
    g = group(o["id"], o["pos"])
    mesh_obj(o["id"] + "_m", bm_sphere(0.07, 12), mat(o["color"], emission=2), g)
    label_for(g, o, (0.0, 0, 0.3))
    return g


def b_line(o):
    g = group(o["id"], o["from"])
    c = poly_curve(o["id"] + "_c", [o["from"], o["to"]], 0.018, mat(o["color"], emission=1.2), g, o["from"],
                   dashed=bool(o.get("dashed")))
    CTX.curves[o["id"]] = [c]
    label_for(g, o, (Vector(o["to"]) - Vector(o["from"])) / 2 + Vector((0, 0, 0.3)))
    return g


def b_dimension(o):
    a, b = Vector(o["from"]), Vector(o["to"])
    g = group(o["id"], o["from"])
    m = mat("white", emission=1.5)
    d = b - a
    side = d.cross(Vector((0, 0, 1)))
    side = (side if side.length > 1e-6 else Vector((1, 0, 0))).normalized() * 0.15
    up = Vector((0, 0, 1)) if abs(d.normalized().z) < 0.9 else Vector((1, 0, 0))
    up = (up - up.project(d)).normalized() * 0.18
    poly_curve("dim", [a, b], 0.012, m, g, a)
    for p in (a, b):
        poly_curve("tick", [p - up, p + up], 0.012, m, g, a)
    arrowhead_at(a + d * 0.5, b, 0.012, m, g, a)
    arrowhead_at(b - d * 0.5, a, 0.012, m, g, a)
    if o.get("label"):
        callout(o["label"], a + d / 2 + up * 2.2, 0.3, "white", g)
    return g


def b_angle(o):
    at, p1, p2 = Vector(o["at"]), Vector(o["from"]), Vector(o["to"])
    u, v = (p1 - at), (p2 - at)
    g = group(o["id"], o["at"])
    if u.length < 1e-6 or v.length < 1e-6:
        return g
    r = 0.25 * min(u.length, v.length) + 0.25
    un, vn = u.normalized(), v.normalized()
    pts = [at + un.slerp(vn, i / 12) * r for i in range(13)] if hasattr(un, "slerp") else \
          [at + (un.lerp(vn, i / 12)).normalized() * r for i in range(13)]
    poly_curve("arc", pts, 0.014, mat(o["color"] if o["color"] != "grey" else "yellow", emission=2), g, at)
    if o.get("label"):
        mid = (un + vn).normalized() if (un + vn).length > 1e-6 else un
        callout(o["label"], at + mid * (r + 0.25), 0.28, "yellow", g)
    return g


def b_path(o):
    g = group(o["id"], o["points"][0])
    c = poly_curve(o["id"] + "_c", o["points"], 0.02, mat(o["color"], emission=1.2), g, o["points"][0],
                   dashed=bool(o.get("dashed")))
    CTX.curves[o["id"]] = [c]
    label_for(g, o, Vector(o["points"][-1]) - Vector(o["points"][0]) + Vector((0, 0, 0.3)))
    return g


def b_curve(o):
    lo, hi = (o.get("range") or [-3, 3])[:2]
    sc = o.get("scale", 1.0)
    plane = o.get("axis_plane", "xz")
    origin = Vector(o.get("pos", [0, 0, 0]))
    pts = []
    for i in range(61):
        x = lo + (hi - lo) * i / 60
        try:
            y = eval_fn(o["fn"], x)
        except Exception:
            continue
        if not math.isfinite(y) or abs(y) > 12:
            continue
        p = Vector((x * sc, 0, y * sc)) if plane == "xz" else Vector((x * sc, y * sc, 0))
        pts.append(origin + p)
    g = group(o["id"], origin)
    if len(pts) >= 2:
        c = poly_curve(o["id"] + "_c", pts, 0.025, mat(o["color"], emission=1.5), g, origin)
        CTX.curves[o["id"]] = [c]
        label_for(g, o, pts[-1] - origin + Vector((0.3, 0, 0.3)))
    return g


def b_plane3d(o):
    s = o.get("size", 4)
    g = group(o["id"], o["point"])
    ob = mesh_obj(o["id"] + "_m", bm_box((s, s, 0.01)), mat(o["color"], alpha=o.get("opacity", 0.45), emission=0.3), g, smooth=False)
    ob.rotation_euler = rot_to(o["normal"])
    label_for(g, o, Vector(o["normal"]).normalized() * 0.5 + Vector((s * 0.35, 0, 0)))
    return g


def b_label(o):
    g = group(o["id"], o["pos"])
    size = max(0.2, min(0.42, float(o.get("size", 0.34))))     # models like huge text: keep it readable, not dominant
    callout(o["text"], g.location, size, o["color"], g)
    return g


def b_charge(o):
    r = o.get("size", 0.28)
    g = group(o["id"], o["pos"])
    mesh_obj(o["id"] + "_m", bm_sphere(r, 16), mat(o["color"], emission=0.8), g)
    text_obj("+" if o.get("sign", "+") == "+" else "−", size=r * 1.6, color="white", parent=g, loc=(0, 0, 0))
    label_for(g, o, (0, 0, r + 0.32))
    return g


def b_field(o):
    kind, pos = o["kind"], Vector(o.get("pos", [0, 0, 0]))
    size, n = o.get("size", 2.5), int(o.get("count", 10))
    g = group(o["id"], pos)
    m = mat(o["color"], emission=1.2)
    curves = []
    if kind in ("radial_out", "radial_in"):
        for d in sphere_dirs(n):
            a, b = pos + d * (size * 0.25), pos + d * size
            if kind == "radial_in":
                a, b = b, a
            curves.append(poly_curve("fl", [a, b], 0.012, m, g, pos))
            arrowhead_at(a, a.lerp(b, 0.62), 0.012, m, g, pos)
    elif kind == "uniform":
        d = Vector(o.get("dir", [1, 0, 0])).normalized()
        side = d.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-6 else Vector((1, 0, 0))
        up = d.cross(side).normalized()
        k = max(2, int(math.sqrt(n)))
        for i in range(k):
            for j in range(k):
                off = side * size * (i / (k - 1) - 0.5) + up * size * (j / (k - 1) - 0.5)
                a, b = pos + off - d * size / 2, pos + off + d * size / 2
                curves.append(poly_curve("fl", [a, b], 0.011, m, g, pos))
                arrowhead_at(a, a.lerp(b, 0.6), 0.011, m, g, pos)
    else:     # loop: circles around an axis (B around a wire)
        d = Vector(o.get("dir", [0, 0, 1])).normalized()
        q = Vector((0, 0, 1)).rotation_difference(d)
        for k in range(1, max(2, n // 3) + 1):
            r = size * k / max(2, n // 3)
            pts = [pos + q @ Vector((r * math.cos(t), r * math.sin(t), 0)) for t in [2 * math.pi * i / 32 for i in range(33)]]
            curves.append(poly_curve("fl", pts, 0.011, m, g, pos))
            arrowhead_at(pts[6], pts[8], 0.011, m, g, pos)
    CTX.curves[o["id"]] = curves
    return g


def b_gauss(o):
    s, shape = o.get("size", 1.5), o.get("shape", "sphere")
    bm = bm_sphere(s, 32) if shape == "sphere" else bm_cyl(s, s, s * 2, 32) if shape == "cylinder" else bm_box((s * 2,) * 3)
    g = group(o["id"], o["pos"])
    mesh_obj(o["id"] + "_m", bm, mat("glass", alpha=0.18, emission=0.15), g)
    label_for(g, o, (0, 0, s + 0.35))
    return g


def b_plates(o):
    s, gap = o.get("size", 2.5), o.get("gap", 1.0)
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("pl", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    for z, c, sign in ((gap / 2, "red", "+"), (-gap / 2, "blue", "−")):
        p = mesh_obj("plate", bm_box((s, s, 0.06)), mat(c, metallic=0.5), inner, smooth=False)
        p.location = (0, 0, z)
        text_obj(sign, size=0.4, color=c, parent=inner, loc=(-s / 2 - 0.3, 0, z))
    label_for(g, o, (0, 0, gap / 2 + 0.5))
    return g


def b_wire(o):
    g = group(o["id"], o["points"][0])
    c = poly_curve(o["id"] + "_c", o["points"], 0.03, mat(o["color"], metallic=0.6, emission=0.4), g, o["points"][0])
    CTX.curves[o["id"]] = [c]
    if o.get("current"):
        P = [Vector(p) for p in o["points"]]
        k = max(0, len(P) // 2 - 1)
        mid = P[k].lerp(P[k + 1], 0.5)
        arrowhead_at(P[k], mid, 0.03, mat("yellow", emission=2), g, P[0])
        text_obj("I", size=0.3, color="yellow", parent=g, loc=mid - P[0] + Vector((0, 0, 0.3)))
    label_for(g, o, Vector(o["points"][-1]) - Vector(o["points"][0]) + Vector((0, 0, 0.3)))
    return g


def b_coil(o):
    r, n, L = o.get("size", 0.6), int(o.get("turns", 10)), o.get("length", 3.0)
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("coil", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    pts = [Vector((-L / 2 + L * s, r * math.cos(2 * math.pi * n * s), r * math.sin(2 * math.pi * n * s)))
           for s in [i / (n * 16) for i in range(n * 16 + 1)]]
    c = poly_curve("coil", pts, 0.03, mat("orange", metallic=0.7, emission=0.3), inner, (0, 0, 0))
    CTX.curves[o["id"]] = [c]
    label_for(g, o, (0, 0, r + 0.45))
    return g


def b_magnet(o):
    s = o.get("size", 2.0)
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("mag", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    for x, c, t in ((s / 4, "red", "N"), (-s / 4, "blue", "S")):
        b = mesh_obj("half", bm_box((s / 2, s * 0.25, s * 0.25)), mat(c), inner, smooth=False)
        b.location = (x, 0, 0)
        text_obj(t, size=s * 0.16, color="white", parent=inner, loc=(x, 0, s * 0.2))
    label_for(g, o, (0, 0, s * 0.4))
    return g


def b_battery(o):
    s = o.get("size", 1.0)
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("bat", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    body = mesh_obj("cell", bm_cyl(s * 0.3, s * 0.3, s, 20), mat("grey", metallic=0.4), inner)
    body.rotation_euler = Euler((0, math.pi / 2, 0))
    tip = mesh_obj("tip", bm_cyl(s * 0.1, s * 0.1, s * 0.12, 12), mat("gold", metallic=0.8), inner)
    tip.rotation_euler, tip.location = Euler((0, math.pi / 2, 0)), (s * 0.56, 0, 0)
    text_obj("+", size=0.3, color="red", parent=inner, loc=(s * 0.4, 0, s * 0.45))
    text_obj("−", size=0.3, color="cyan", parent=inner, loc=(-s * 0.4, 0, s * 0.45))
    label_for(g, o, (0, 0, s * 0.7))
    return g


def b_resistor(o):
    s = o.get("size", 1.0)
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("res", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    body = mesh_obj("res", bm_cyl(s * 0.18, s * 0.18, s, 16), mat("brown"), inner)
    body.rotation_euler = Euler((0, math.pi / 2, 0))
    for k, c in enumerate(("red", "black", "orange")):
        band = mesh_obj("band", bm_cyl(s * 0.19, s * 0.19, s * 0.06, 16), mat(c), inner)
        band.rotation_euler, band.location = Euler((0, math.pi / 2, 0)), (-s * 0.25 + k * s * 0.2, 0, 0)
    label_for(g, o, (0, 0, s * 0.5))
    return g


def b_lens(o):
    s = o.get("size", 1.5)
    convex = o.get("kind", "convex") == "convex"
    prof = [(0.0, -0.3), (s * 0.5, -0.22), (s * 0.85, -0.1), (s, 0.0), (s * 0.85, 0.1), (s * 0.5, 0.22), (0.0, 0.3)] if convex else \
           [(0.0, -0.06), (s * 0.5, -0.12), (s, -0.25), (s, 0.25), (s * 0.5, 0.12), (0.0, 0.06)]
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("lens", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    ob = mesh_obj("lens", bm_lathe(prof, 32), mat("glass", alpha=0.35, emission=0.25), inner)
    ob.rotation_euler = Euler((0, math.pi / 2, 0))           # optical axis along x
    poly_curve("axis", [Vector(o["pos"]) + Vector((-6, 0, 0)), Vector(o["pos"]) + Vector((6, 0, 0))], 0.008,
               mat("grey", emission=0.6), g, o["pos"], dashed=True)
    label_for(g, o, (0, 0, s + 0.35))
    return g


def b_mirror(o):
    s, kind = o.get("size", 1.5), o.get("kind", "plane")
    k = {"plane": 0.0, "concave": 0.18, "convex": -0.18}.get(kind, 0.0)
    bm = bmesh.new()
    n = 12
    grid = [[bm.verts.new((k * ((y / n * 2 - 1) ** 2 + (z / n * 2 - 1) ** 2) * s, (y / n * 2 - 1) * s * 0.4, (z / n * 2 - 1) * s))
             for z in range(n + 1)] for y in range(n + 1)]
    for y in range(n):
        for z in range(n):
            bm.faces.new((grid[y][z], grid[y + 1][z], grid[y + 1][z + 1], grid[y][z + 1]))
    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.05)
    g = group(o["id"], o["pos"])
    ob = mesh_obj("mirror", bm, mat("silver", metallic=0.9, rough=0.15, emission=0.2), g)
    ob.rotation_euler = euler_deg(o.get("rot"))
    label_for(g, o, (0, 0, s + 0.35))
    return g


def b_ray(o):
    g = group(o["id"], o["points"][0])
    m = mat(o["color"], emission=3)
    c = poly_curve(o["id"] + "_c", o["points"], 0.018, m, g, o["points"][0])
    for a, b in zip(o["points"], o["points"][1:]):
        arrowhead_at(a, Vector(a).lerp(Vector(b), 0.55), 0.018, m, g, o["points"][0])
    CTX.curves[o["id"]] = [c]
    label_for(g, o, Vector(o["points"][1]) - Vector(o["points"][0]) + Vector((0, 0, 0.3)))
    return g


def b_atom(o):
    el = o["element"]
    r = o.get("size", 0.24 if el == "H" else 0.38)
    g = group(o["id"], o["pos"])
    mesh_obj(o["id"] + "_m", bm_sphere(r, 18), mat(ELEMENTS.get(el, "grey"), rough=0.3, emission=0.15), g)
    text_obj(o.get("label") or el, size=0.26, color="white" if el != "H" else "black", parent=g, loc=(0, 0, 0))
    if o.get("charge"):
        text_obj(str(o["charge"]), size=0.22, color="yellow", parent=g, loc=(r, 0, r))
    return g


def b_bond(o, atoms):
    a, b = Vector(atoms[o["a"]]["pos"]), Vector(atoms[o["b"]]["pos"])
    g = group(o["id"], a)
    order = int(o.get("order", 1))
    d = b - a
    side = d.cross(Vector((0, 0, 1)))
    side = (side if side.length > 1e-6 else Vector((1, 0, 0))).normalized() * 0.09
    offs = [Vector()] if order == 1 else [side * -0.6, side * 0.6] if order == 2 else [-side, Vector(), side]
    for off in offs:
        cyl_between(a + off, b + off, 0.045, mat("grey", rough=0.4), g, a, seg=8)
    return g


def b_orbital(o):
    s, kind = o.get("size", 1.0), o.get("kind", "s")
    g = group(o["id"], o["pos"])
    inner = bpy.data.objects.new("orb", None)
    link(inner, g)
    inner.rotation_euler = euler_deg(o.get("rot"))
    m = mat(o["color"] if o["color"] != "grey" else "cyan", alpha=0.45, emission=0.4)
    m2 = mat("orange", alpha=0.45, emission=0.4)
    lobes = {"s": [((0, 0, 0), (1, 1, 1), m)],
             "p": [((s * 0.6, 0, 0), (1, 0.55, 0.55), m), ((-s * 0.6, 0, 0), (1, 0.55, 0.55), m2)],
             "d": [((s * 0.5, s * 0.5, 0), (0.8, 0.45, 0.45), m), ((-s * 0.5, -s * 0.5, 0), (0.8, 0.45, 0.45), m),
                   ((s * 0.5, -s * 0.5, 0), (0.8, 0.45, 0.45), m2), ((-s * 0.5, s * 0.5, 0), (0.8, 0.45, 0.45), m2)]}
    for loc, scl, mm in lobes.get(kind, lobes["s"]):
        ob = mesh_obj("lobe", bm_sphere(s * 0.6, 18), mm, inner)
        ob.location, ob.scale = loc, scl
        if kind == "d":
            ob.rotation_euler = Euler((0, 0, math.atan2(loc[1], loc[0])))
    return g


def _glass(o, prof):
    s, fill = o.get("size", 1.0), max(0.0, min(1.0, o.get("fill", 0.5)))
    g = group(o["id"], o["pos"])
    P = [(r * s, z * s) for r, z in prof]
    mesh_obj("glass", bm_lathe(P, 24), mat("glass", alpha=0.25, emission=0.1), g)
    top = P[-1][1] * fill
    liquid = [(0, 0.02 * s)] + [(r * 0.94, z) for r, z in P if z <= top] + [(0, top)]
    if top > 0.05:
        mesh_obj("liquid", bm_lathe(liquid, 24), mat(o["color"] if o["color"] != "grey" else "cyan", alpha=0.7, emission=0.3), g)
    label_for(g, o, (0, 0, P[-1][1] + 0.35))
    return g


def b_beaker(o):
    return _glass(o, [(0.0, 0.0), (0.6, 0.0), (0.6, 1.3), (0.65, 1.35)])


def b_flask(o):
    return _glass(o, [(0.0, 0.0), (0.7, 0.0), (0.68, 0.15), (0.22, 1.0), (0.18, 1.5), (0.2, 1.55)])


def b_electron(o):
    g = group(o["id"], o["pos"])
    mesh_obj(o["id"] + "_m", bm_sphere(0.1, 12), mat("cyan", emission=3), g)
    callout(o.get("label") or "e⁻", g.location + Vector((0, 0, 0.25)), 0.22, "cyan", g)
    return g


def b_arrow_curly(o):
    a, b = Vector(o["from"]), Vector(o["to"])
    mid = (a + b) / 2 + Vector((0, 0, 0.6 + (b - a).length * 0.25))
    pts = [(1 - t) ** 2 * a + 2 * (1 - t) * t * mid + t * t * b for t in [i / 16 for i in range(17)]]
    g = group(o["id"], a)
    m = mat(o["color"], emission=2)
    c = poly_curve("curly", pts, 0.02, m, g, a)
    arrowhead_at(pts[-2], pts[-1], 0.02, m, g, a)
    CTX.curves[o["id"]] = [c]
    label_for(g, o, mid - a + Vector((0, 0, 0.25)))
    return g


BUILDERS = {k[2:]: v for k, v in globals().items() if k.startswith("b_") and callable(v)}


# ─────────────────────────────────────────────────────────────────────────────
# Camera, lights, captions
# ─────────────────────────────────────────────────────────────────────────────

VIEW_DIRS = {"iso": Vector((0.75, -1.15, 0.7)), "front": Vector((0.0, -1.0, 0.18)),
             "side": Vector((1.0, -0.05, 0.18)), "top": Vector((0.0, -0.12, 1.0))}


def swept_points(spec, per_metre=12):
    """Where rotated rods/arrows will pass during the clip (their arc), so the camera frames the whole motion
    and labels are placed clear of it, not just clear of the starting pose."""
    from mathutils import Matrix
    objs = {o.get("id"): o for o in spec.get("objects") or []}
    out = []
    for b in spec.get("beats") or []:
        for a in b.get("do") or []:
            o = objs.get(a.get("id")) if isinstance(a, dict) else None
            if not o or a.get("act") != "rotate" or o.get("type") not in ("rod", "arrow") or "from" not in o or "to" not in o:
                continue
            p0, p1 = Vector(o["from"]), Vector(o["to"])
            L = (p1 - p0).length
            deg = float(a.get("deg", 90))
            ax = a.get("axis", "z") if a.get("axis") in ("x", "y", "z") else "z"
            n = max(6, int(abs(math.radians(deg)) * L * per_metre))
            for i in range(n + 1):
                R = Matrix.Rotation(math.radians(deg) * i / n, 4, ax.upper())
                end = p0 + (R @ (p1 - p0))
                for j in range(1, 5):
                    out.append(p0 + (end - p0) * (j / 4))
    return out


def scene_bounds(spec):
    pts = []
    pts += swept_points(spec)
    for o in spec["objects"]:
        for k in ("pos", "from", "to", "at", "point"):
            if k in o:
                pts.append(Vector(o[k]))
        for p in o.get("points") or []:
            pts.append(Vector(p))
        if o["type"] in ("ring", "plane", "incline", "lens", "mirror", "field", "axes", "gauss", "plane3d", "coil", "magnet"):
            c = Vector(o.get("pos") or o.get("point") or [0, 0, 0])
            s = o.get("size", 2.0) * (1.0 if o["type"] != "incline" else 0.5)
            pts += [c + Vector((s, s, s)), c - Vector((s, s, s))]
    if not pts:
        return Vector(), 3.0
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return (lo + hi) / 2, max(1.0, (hi - lo).length / 2)


def setup_camera(spec):
    center, radius = scene_bounds(spec)
    tgt = bpy.data.objects.new("cam_target", None)
    link(tgt)
    tgt.location = center
    cd = bpy.data.cameras.new("cam")
    cd.lens = 35
    cam = bpy.data.objects.new("cam", cd)
    link(cam)
    bpy.context.scene.camera = cam
    tr = cam.constraints.new("TRACK_TO")
    tr.target, tr.track_axis, tr.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    CTX.cam, CTX.cam_target = cam, tgt
    CTX.view = spec.get("view", "iso")
    CTX.center, CTX.dist = center, radius * 2.5 + 2.0          # tight on the objects, room for the caption bars
    CTX.ls = max(1.0, min(1.5, CTX.dist / 10.0))
    cam.location = center + VIEW_DIRS[spec.get("view", "iso")].normalized() * CTX.dist
    CTX.cam_home = cam.location.copy()
    # lights: key + rim, both soft
    for name, loc, energy in (("key", (6, -6, 9), 3.0), ("rim", (-7, 5, 4), 1.2)):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        ld.angle = math.radians(12)
        lo = bpy.data.objects.new(name, ld)
        link(lo)
        lo.location = loc
        lo.rotation_euler = rot_to(Vector((0, 0, 0)) - Vector(loc)).to_matrix().to_euler()
        lo.rotation_euler = (Vector((0, 0, 1)).rotation_difference(Vector(loc).normalized())).to_euler()


def wrap(text, width=58):
    out, line = [], ""
    for w in str(text).split():
        if len(line) + len(w) + 1 > width and line:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    out.append(line)
    return "\n".join(out[:3])


def hud_text(body, y, size, color, start, end, emission=2.5, backdrop=True):
    """Text fixed to the screen (child of the camera), visible from start to end seconds.
    y and size are fractions of the frame height (y=+0.5 top edge, -0.5 bottom edge)."""
    cd = CTX.cam.data
    w, h = bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y
    H = cd.sensor_width / cd.lens * 3.0 * h / w            # frame height at distance 3
    ob = text_obj(body, size=size * H, color=color, parent=CTX.cam, loc=(0, y * H, -3.0), face_camera=False,
                  emission=emission)
    ob.rotation_euler = (0, 0, 0)
    vis_keys(ob, start, end)
    if backdrop:
        lines = body.count("\n") + 1
        longest = max(len(x) for x in body.split("\n"))
        bw, bh = min(w / h * H * 0.96, longest * size * H * 0.55 + size * H), lines * size * H * 1.25 + size * H * 0.5
        bd = mesh_obj("hudbg", bm_box((bw, bh, 0.001)), mat("black", alpha=0.55), CTX.cam, smooth=False)
        bd.location = (0, y * H, -3.01)
        vis_keys(bd, start, end)
    return ob


def vis_keys(ob, start, end, fade=0.25):
    s = ob.scale.copy()
    for t, k in ((max(0, start - 0.01), 0.0), (start + fade, 1.0), (max(start + fade, end - fade), 1.0), (end, 0.0)):
        ob.scale = s * max(k, 1e-4)
        ob.keyframe_insert("scale", frame=CTX.f(t))
    ob.scale = s


# ─────────────────────────────────────────────────────────────────────────────
# Timeline
# ─────────────────────────────────────────────────────────────────────────────

def key_scale(g, t, s):
    g.scale = s
    g.keyframe_insert("scale", frame=CTX.f(t))


def riders(spec):
    """Objects sitting on a rod that a beat swings (a centre-of-mass dot, a force at its tip): {rider id: (rod id, point)}.
    The model writes them as separate objects at fixed positions, so without this they stay behind when the rod turns."""
    objs = {o.get("id"): o for o in spec.get("objects") or []}
    swung = {a.get("id") for b in spec.get("beats") or [] for a in b.get("do") or []
             if isinstance(a, dict) and a.get("act") in ("rotate", "spin")}
    moved = {a.get("id") for b in spec.get("beats") or [] for a in b.get("do") or []
             if isinstance(a, dict) and a.get("act") in ("move", "along", "oscillate", "rotate", "spin")}
    out = {}
    for rid in swung:
        r = objs.get(rid)
        if not r or r.get("type") != "rod" or "from" not in r or "to" not in r:
            continue
        a, b = Vector(r["from"]), Vector(r["to"])
        ab = b - a
        if ab.length < 1e-6:
            continue
        for o in objs.values():
            if o.get("id") in moved or o.get("id") in out or o.get("type") == "rod":
                continue
            p = o.get("pos") or o.get("from")
            if not (isinstance(p, (list, tuple)) and len(p) == 3):
                continue
            p = Vector(p)
            t = (p - a).dot(ab) / ab.length_squared
            if -0.02 <= t <= 1.02 and (a + ab * t - p).length < 0.08 * max(1.0, ab.length) and (p - a).length > 1e-3:
                out[o["id"]] = (rid, p)
    return out


def attach_riders(spec):
    for oid, (rid, p) in riders(spec).items():
        g, rod = CTX.groups.get(oid), CTX.groups.get(rid)
        if g is None or rod is None:
            continue
        anchor = bpy.data.objects.new(oid + "_on_" + rid, None)
        link(anchor, rod)
        anchor.location = p - rod.location            # rod is unrotated at build time, so this is its local frame
        c = g.constraints.new("COPY_LOCATION")       # rides the arc but keeps its own direction (gravity stays down)
        c.target = anchor


def animate(spec, timings):
    attach_riders(spec)
    CTX.moving = set(riders(spec)) | {a.get("id") for b in spec.get("beats") or [] for a in b.get("do") or []
                                      if isinstance(a, dict) and a.get("act") in ("rotate", "spin")}
    first_seen = {}
    for j, b in enumerate(spec["beats"]):
        for sid in b.get("show") or []:
            first_seen.setdefault(sid, j)
        for a in b.get("do") or []:
            if a["act"] in ("appear", "grow", "pulse", "move", "along", "rotate", "spin", "oscillate", "flow", "color"):
                first_seen.setdefault(a["id"], j)
    # bonds appear with their atoms
    for o in spec["objects"]:
        if o["type"] == "bond" and o["id"] not in first_seen:
            first_seen[o["id"]] = max(first_seen.get(o["a"], 0), first_seen.get(o["b"], 0))
    grows = {(j, a["id"]) for j, b in enumerate(spec["beats"]) for a in b.get("do") or [] if a["act"] == "grow"}

    for oid, g in CTX.groups.items():
        j = first_seen.get(oid, 0)
        t0 = timings[j][0]
        f0 = CTX.f(t0)
        g.scale = Vector((1e-4,) * 3)
        g.keyframe_insert("scale", frame=1)
        if f0 > 2:
            g.keyframe_insert("scale", frame=f0 - 1)            # hidden right up to its beat
        g.scale = Vector((1, 1, 1))
        g.keyframe_insert("scale", frame=max(f0 + 1, CTX.f(t0 + (0.05 if (j, oid) in grows else 0.4))))

    for j, b in enumerate(spec["beats"]):
        t0, t1 = timings[j]
        dur = max(0.5, t1 - t0)
        for a in b.get("do") or []:
            g = CTX.groups.get(a.get("id"))
            if g is None:
                continue
            act = a["act"]
            if act == "move":
                g.keyframe_insert("location", frame=CTX.f(t0 + 0.2))
                g.location = Vector(a["to"])
                g.keyframe_insert("location", frame=CTX.f(t1 - 0.1))
            elif act == "along":
                P = [Vector(p) for p in a["points"]]
                for i, p in enumerate(P):
                    g.location = p
                    g.keyframe_insert("location", frame=CTX.f(t0 + 0.2 + (dur - 0.4) * i / (len(P) - 1)))
            elif act in ("rotate", "spin"):
                ax = "xyz".index(a.get("axis", "z"))
                deg = a.get("deg", 360 * a.get("turns", 1)) if act == "rotate" else 360 * a.get("turns", 1)
                g.keyframe_insert("rotation_euler", index=ax, frame=CTX.f(t0))
                r = g.rotation_euler.copy()
                r[ax] += math.radians(deg)
                g.rotation_euler = r
                g.keyframe_insert("rotation_euler", index=ax, frame=CTX.f(t1))
            elif act == "oscillate":
                ax = "xyz".index(a.get("axis", "x"))
                amp, cyc = a.get("amp", 0.6), a.get("cycles", 2)
                base = g.location.copy()
                n = int(cyc * 10)
                for i in range(n + 1):
                    loc = base.copy()
                    loc[ax] += amp * math.sin(2 * math.pi * cyc * i / n)
                    g.location = loc
                    g.keyframe_insert("location", frame=CTX.f(t0 + dur * i / n))
                g.location = base
            elif act == "grow":
                inner = CTX.curves.get("_grow_scale", {}).get(a["id"])
                if inner is not None:
                    for t, z in ((t0, 1e-3), (t0 + min(1.2, dur * 0.6), 1.0)):
                        inner.scale = (1, 1, z)
                        inner.keyframe_insert("scale", frame=CTX.f(t))
                for c in CTX.curves.get(a["id"], []):
                    for t, v in ((t0, 0.0), (t0 + min(1.6, dur * 0.7), 1.0)):
                        c.data.bevel_factor_end = v
                        c.data.keyframe_insert("bevel_factor_end", frame=CTX.f(t))
            elif act == "pulse":
                for t, s in ((t0 + 0.3, 1.0), (t0 + 0.65, 1.35), (t0 + 1.0, 1.0), (t0 + 1.35, 1.25), (t0 + 1.7, 1.0)):
                    key_scale(g, min(t, t1), Vector((s,) * 3))
            elif act == "hide":
                key_scale(g, t1 - 0.35, Vector((1, 1, 1)))
                key_scale(g, t1, Vector((1e-4,) * 3))
            elif act == "color":
                for ob in g.children_recursive:
                    if ob.type in ("MESH", "CURVE") and ob.data.materials:
                        m = ob.data.materials[0].copy()
                        ob.data.materials[0] = m
                        p = m.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
                        p.keyframe_insert("default_value", frame=CTX.f(t0))
                        p.default_value = (*COLORS[a["color"]], 1)
                        p.keyframe_insert("default_value", frame=CTX.f(t0 + 0.6))
            elif act == "flow":
                flow_dots(a["id"], t0, t1)
        camera_beat(b, t0, t1)
        cap = b.get("caption") or b.get("say")
        hud_text(wrap(cap), -0.40, 0.045, "white", t0, t1 + 0.05)
    # goal card on the last beat
    t0, t1 = timings[-1]
    hud_text("FIND: " + wrap(spec["goal"], 46), 0.40, 0.052, "yellow", t0, t1 + 0.8, emission=3.0)
    hud_text(wrap(spec["title"], 50), 0.40, 0.05, "white", 0.0, min(timings[0][1], 3.5))


def flow_dots(oid, t0, t1):
    for c in CTX.curves.get(oid, [])[:4]:
        c.data.use_path = True
        for k in range(3):
            dot = mesh_obj("dot", bm_sphere(0.06, 8), mat("yellow", emission=4), None)
            fp = dot.constraints.new("FOLLOW_PATH")
            fp.target, fp.use_fixed_location = c, True
            for t, v in ((t0, k / 3), (t1, k / 3 + 1.0)):
                fp.offset_factor = v % 1.0001 if t == t0 else min(v, 1.0)
                fp.keyframe_insert("offset_factor", frame=CTX.f(t))
            vis_keys(dot, t0, t1)


def camera_beat(b, t0, t1):
    cam, tgt = CTX.cam, CTX.cam_target
    mode = b.get("camera", "hold")
    if any(isinstance(a, dict) and a.get("act") in ("rotate", "spin") for a in b.get("do") or []):
        mode = "wide"
    elif mode == "zoom" and b.get("target") in CTX.moving:
        mode = "wide"                                  # it has swung away from where it was built; a zoom would aim at empty space                                  # a swing needs the whole arc on screen, not a zoomed or held close-up
    cam.keyframe_insert("location", frame=CTX.f(t0))
    tgt.keyframe_insert("location", frame=CTX.f(t0))
    if mode == "orbit":
        rel = cam.location - tgt.location
        cam.location = tgt.location + Matrix.Rotation(math.radians(25), 4, "Z") @ rel
    elif mode == "wide":
        tgt.location = CTX.center
        cam.location = CTX.cam_home.copy()
    elif mode == "zoom" and b.get("target") in CTX.groups:
        p = CTX.groups[b["target"]].location
        tgt.location = p
        # move straight in along the opening direction: aiming from a new angle rolls the picture (a top view spins 90°)
        cam.location = p + (CTX.cam_home - CTX.center).normalized() * max(CTX.dist * 0.85, 4.0)   # gentle: labels were laid out for the wide shot
    elif mode in VIEW_DIRS:
        # Labels are laid out for the opening view; a hard cut to another side would push them onto the
        # diagram or off screen. Turn a requested view change into a gentle swing toward it (max 30°).
        tgt.location = CTX.center
        rel = cam.location - CTX.center
        want = VIEW_DIRS[mode].normalized() * rel.length
        ang = rel.angle(want) if rel.length and want.length else 0.0
        k = min(1.0, math.radians(30) / ang) if ang > 1e-3 else 0.0
        cam.location = CTX.center + rel.normalized().slerp(want.normalized(), k) * rel.length \
            if hasattr(Vector, "slerp") else CTX.center + rel.lerp(want, k).normalized() * rel.length
    if mode != "hold":
        cam.keyframe_insert("location", frame=CTX.f(t1))
        tgt.keyframe_insert("location", frame=CTX.f(t1))


# ─────────────────────────────────────────────────────────────────────────────
# Render
# ─────────────────────────────────────────────────────────────────────────────

def configure_render(job, end_s):
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, CTX.f(end_s)
    eng = str(job.get("engine", "EEVEE")).upper()
    if eng in ("EEVEE", "WORKBENCH"):
        try:
            import gpu as _gpu
            print("ANIMATOR_DEVICE", _gpu.platform.renderer(), flush=True)   # 'llvmpipe' = software (slow)
        except Exception:
            pass
    if eng == "EEVEE":
        for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            try:
                sc.render.engine = name
                break
            except TypeError:
                continue
        try:
            sc.eevee.taa_render_samples = int(job.get("samples", 16))
            sc.eevee.use_raytracing = False
        except Exception:
            pass
    elif eng == "CYCLES":
        sc.render.engine = "CYCLES"
        sc.cycles.samples = int(job.get("samples", 16))
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = 0.05
        sc.cycles.use_denoising = True
        sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 4, 2, 2
        sc.cycles.transmission_bounces, sc.cycles.transparent_max_bounces = 4, 8
        sc.render.use_persistent_data = True          # keep the scene on the GPU between frames
        try:
            # OpenImageDenoise runs on the GPU too and needs no extra files (Colab lacks OptiX's nvoptix.bin)
            sc.cycles.denoiser = "OPENIMAGEDENOISE"
            sc.cycles.denoising_use_gpu = True
        except Exception:
            pass
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for dev in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
                try:
                    prefs.compute_device_type = dev
                    prefs.get_devices()
                    if any(d.type == dev for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = d.type == dev          # GPU only: mixing in the CPU slows small frames down
                        sc.cycles.device = "GPU"
                        print("ANIMATOR_DEVICE", dev, ", ".join(d.name for d in prefs.devices if d.use), flush=True)
                        break
                except Exception:
                    continue
        except Exception:
            pass
        if sc.cycles.device != "GPU":
            print("ANIMATOR_DEVICE CPU (no GPU found for Cycles)", flush=True)
    else:
        sc.render.engine = "BLENDER_WORKBENCH"
        sh = sc.display.shading
        sh.light, sh.color_type = "STUDIO", "MATERIAL"
        try:
            sh.background_type = "WORLD"
        except Exception:
            pass
        try:
            sh.show_specular_highlight = True
        except Exception:
            pass
    out = job["out"]
    if job.get("still") is not None or job.get("dry"):
        return
    if out.lower().endswith((".mp4", ".mkv", ".mov")):
        ims = sc.render.image_settings
        try:
            ims.media_type = "VIDEO"           # Blender 5.x
        except Exception:
            pass
        ims.file_format = "FFMPEG"
        sc.render.ffmpeg.format = "MPEG4"
        sc.render.ffmpeg.codec = "H264"
        sc.render.ffmpeg.constant_rate_factor = "MEDIUM"
        sc.render.ffmpeg.ffmpeg_preset = "REALTIME"
        sc.render.filepath = out
    else:
        sc.render.image_settings.file_format = "PNG"
        os.makedirs(out, exist_ok=True)
        sc.render.filepath = os.path.join(out, "f_")


def main(job):
    global CTX
    CTX = Ctx(job)
    _mats.clear()
    reset_scene(CTX)
    spec = job["spec"]
    CTX.spec = spec
    timings = job.get("timings")
    setup_camera(spec)
    atoms = {o["id"]: o for o in spec["objects"] if o["type"] == "atom"}
    for o in spec["objects"]:
        if o["type"] == "bond":
            b_bond(o, atoms)
        else:
            build(o)
    place_callouts()
    animate(spec, timings)
    end_s = timings[-1][1] + 0.9
    configure_render(job, end_s)
    if job.get("blend"):
        bpy.ops.wm.save_as_mainfile(filepath=job["blend"])
    if job.get("dry"):
        print(json.dumps({"ok": True, "objects": len(bpy.data.objects), "frames": bpy.context.scene.frame_end}))
        return
    if job.get("still") is not None:
        sc = bpy.context.scene
        sc.frame_set(CTX.f(float(job["still"])))
        sc.render.image_settings.file_format = "PNG"
        try:
            sc.render.image_settings.media_type = "IMAGE"
            sc.render.image_settings.file_format = "PNG"
        except Exception:
            pass
        sc.render.filepath = job["out"]
        bpy.ops.render.render(write_still=True)
        return
    if job.get("frames"):
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end = job["frames"]
    bpy.ops.render.render(animation=True)


CTX = None

if __name__ == "__main__":
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    with open(args[0], encoding="utf-8") as fh:
        main(json.load(fh))
