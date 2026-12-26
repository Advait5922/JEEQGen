"""
JSON Schema for SceneSpec v1, built from the catalogue in spec.py.

Used for grammar-constrained decoding: the model can only emit tokens that keep the output valid JSON with the
right top-level shape, known primitive types, known actions and known camera moves. That removes most
"not JSON / unknown type / unknown action" failures without any extra training data, which is why a small
fine-tuned model (and a cheaper teacher) is enough.

    from animator.schema import scene_schema, response_format
    client.chat.completions.create(..., response_format=response_format())   # LM Studio, vLLM, llama.cpp server

Geometry, ids, timing and "no answer leak" are still checked by spec.validate() afterwards.
"""
from animator.spec import ACTIONS, CAMERAS, COLORS, MAX_BEATS, MAX_OBJECTS, PRIMITIVES, SUBJECTS, VIEWS

_NUM = {"type": "number"}
_VEC = {"type": "array", "items": _NUM, "minItems": 3, "maxItems": 3}
_ID = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,23}$"}

# fields that have one clear JSON type (everything else is left open so the validator can explain mistakes)
_FIELD_TYPES = {
    "pos": _VEC, "from": _VEC, "to": _VEC, "at": _VEC, "point": _VEC, "normal": _VEC, "rot": _VEC, "dims": _VEC,
    "points": {"type": "array", "items": _VEC, "minItems": 2, "maxItems": 24},
    "size": _NUM, "height": _NUM, "thickness": _NUM, "angle": _NUM, "opacity": _NUM, "gap": _NUM, "fill": _NUM,
    "length": _NUM, "scale": _NUM, "coils": _NUM, "turns": _NUM, "count": _NUM, "order": _NUM,
    "color": {"type": "string", "enum": sorted(COLORS)},
    "label": {"type": "string", "maxLength": 22}, "text": {"type": "string", "maxLength": 22},
    "fn": {"type": "string", "maxLength": 80}, "a": _ID, "b": _ID, "element": {"type": "string", "maxLength": 3},
    "dashed": {"type": "boolean"}, "current": {"type": "boolean"},
}


def _object_schema():
    props = {"id": _ID, "type": {"type": "string", "enum": sorted(PRIMITIVES)}}
    for req, opt, _ in PRIMITIVES.values():
        for f in req + opt:
            props.setdefault(f, _FIELD_TYPES.get(f, {}))
    return {"type": "object", "properties": props, "required": ["id", "type"]}


def _action_schema():
    props = {"act": {"type": "string", "enum": sorted(ACTIONS)}, "id": _ID,
             "to": _VEC, "points": _FIELD_TYPES["points"], "axis": {"type": "string", "enum": ["x", "y", "z"]},
             "deg": _NUM, "turns": _NUM, "amp": _NUM, "cycles": _NUM, "color": _FIELD_TYPES["color"]}
    return {"type": "object", "properties": props, "required": ["act", "id"]}


def scene_schema_lite() -> dict:
    """Same shape, no per-field property lists. llama.cpp (LM Studio) turns a schema into a grammar, and long
    lists of optional properties make that grammar very slow on CPU; this keeps the shape, the known primitive
    types, actions and camera moves, which is where small models actually slip."""
    obj = {"type": "object", "properties": {"id": _ID, "type": {"type": "string", "enum": sorted(PRIMITIVES)}},
           "required": ["id", "type"]}
    act = {"type": "object", "properties": {"act": {"type": "string", "enum": sorted(ACTIONS)}, "id": _ID},
           "required": ["act", "id"]}
    beat = {"type": "object", "properties": {"say": {"type": "string"}, "do": {"type": "array", "items": act},
            "camera": {"type": "string", "enum": list(CAMERAS)}}, "required": ["say"]}
    return {"type": "object", "properties": {"title": {"type": "string"}, "objects": {"type": "array", "items": obj},
            "beats": {"type": "array", "items": beat}, "goal": {"type": "string"}},
            "required": ["title", "objects", "beats", "goal"]}


def scene_schema() -> dict:
    beat = {"type": "object", "properties": {
        "say": {"type": "string", "minLength": 3, "maxLength": 240},
        "show": {"type": "array", "items": _ID},
        "do": {"type": "array", "items": _action_schema(), "maxItems": 6},
        "camera": {"type": "string", "enum": list(CAMERAS)},
        "target": _ID,
        "caption": {"type": "string", "maxLength": 60},
    }, "required": ["say"]}
    return {"type": "object", "properties": {
        "title": {"type": "string", "maxLength": 90},
        "subject": {"type": "string", "enum": list(SUBJECTS)},
        "view": {"type": "string", "enum": list(VIEWS)},
        "objects": {"type": "array", "items": _object_schema(), "minItems": 1, "maxItems": MAX_OBJECTS},
        "beats": {"type": "array", "items": beat, "minItems": 2, "maxItems": MAX_BEATS},
        "goal": {"type": "string", "maxLength": 160},
    }, "required": ["title", "objects", "beats", "goal"]}


def response_format(name: str = "scenespec", lite: bool = False) -> dict:
    """OpenAI-style response_format understood by LM Studio, vLLM and the llama.cpp server."""
    sch = scene_schema_lite() if lite else scene_schema()
    return {"type": "json_schema", "json_schema": {"name": name, "schema": sch, "strict": False}}
