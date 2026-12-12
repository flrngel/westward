"""A reversible road observation for the native D1 tokenizer, retaining every image and field."""

import json


def pack(value):
    if isinstance(value, dict):
        return {k: pack(v) for k, v in value.items()}
    if not isinstance(value, list):
        return value
    if (
        len(value) < 2
        or not isinstance(value[0], dict)
        or not all(isinstance(v, dict) and v.keys() == value[0].keys() for v in value)
    ):
        return [pack(x) for x in value]
    # A single column header keeps the units and the original actor order.
    # Expand the repeated evidence subrecord only when every object has it.
    fields = list(value[0])
    if all(
        isinstance(row.get("evidence"), dict) and row["evidence"].keys() == value[0]["evidence"].keys()
        for row in value
    ):
        fields.remove("evidence")
        headings = fields + ["evidence." + k for k in value[0]["evidence"]]
        rows = [
            [pack(row[k]) for k in fields] + [pack(row["evidence"][k]) for k in value[0]["evidence"]]
            for row in value
        ]
    else:
        headings = fields
        rows = [[pack(row[k]) for k in fields] for row in value]
    return {"columns": headings, "rows": rows}


def prompt(state):
    return json.dumps(pack(state), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def unpack(value):
    """Verify the packed road state against its uncompressed source at collection time."""
    if isinstance(value, list):
        return [unpack(x) for x in value]
    if not isinstance(value, dict):
        return value
    if set(value) != {"columns", "rows"}:
        return {k: unpack(v) for k, v in value.items()}
    result = []
    for row in value["rows"]:
        item = {}
        for key, field in zip(value["columns"], row, strict=True):
            if key.startswith("evidence."):
                item.setdefault("evidence", {})[key.split(".", 1)[1]] = unpack(field)
            else:
                item[key] = unpack(field)
        result.append(item)
    return result


def action(state):
    """Use the full original query for merging, protected turns and special maneuvers."""
    menu = set(state["feasiblePaths"])
    primary = menu & {"proceed", "approach_stop", "slow_for_traffic"}
    road = state["road"]
    if (
        len(primary) == 1
        and "yield" in menu
        and not menu - primary - {"yield", "keep_right", "creep"}
        and not road.get("merging")
        and not road.get("occludedSides")
        and not road["continueOnAmber"]
        and road["signalForOurApproach"] != "amber"
        and state["vehicle"]["gear"] == "D"
    ):
        return next(iter(primary))
