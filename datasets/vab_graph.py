"""Recover only explicit result dependencies from the pinned VoiceAgentBench gold."""
from collections import defaultdict
import re
from urllib.parse import quote

from resources import ROOT, acquire, load


def project_calls(calls, menu):
    """Nodes are call occurrences. Edges point from result producer to consumer."""
    nodes, edges = {}, []
    earlier = defaultdict(list)

    def visit(call, path):
        if not isinstance(call, dict) or len(call) != 1:
            raise ValueError(f"Malformed call at {path}")
        tool, args = next(iter(call.items()))
        if tool not in menu or not isinstance(args, dict):
            raise ValueError(f"Unknown tool or invalid arguments at {path}")
        nodes[path] = tool

        def argument(value, slot):
            if isinstance(value, dict):
                if len(value) == 1 and next(iter(value)) in menu:
                    producer = f"{path}/{slot}"
                    visit(value, producer)
                    edges.append(dict(source=producer, target=path, argument=slot, kind="nested"))
                else:
                    if len(value) == 1 and "." in next(iter(value)):
                        raise ValueError(f"Unregistered nested call at {path}/{slot}")
                    for key, sub in value.items():
                        argument(sub, f"{slot}.{key}")
            elif isinstance(value, list):
                for i, sub in enumerate(value):
                    argument(sub, f"{slot}[{i}]")
            elif isinstance(value, str) and ("{" in value or "}" in value):
                match = re.fullmatch(r"\{([\w.]+)\.result((?:\.\w+|\[\d+\])*)\}", value)
                if not match or len(earlier[match[1]]) != 1:
                    raise ValueError(f"Unresolved or ambiguous upstream result at {path}/{slot}")
                edges.append(dict(source=earlier[match[1]][0], target=path, argument=slot,
                                  kind="reference", field=match[2]))
        for key, value in args.items():
            argument(value, key)
        return tool

    for i, call in enumerate(calls):
        path = str(i)
        tool = visit(call, path)
        earlier[tool].append(path)
    return nodes, edges


def extract(cache):
    lock = load(ROOT / "locks/voiceagentbench-en.json")
    base = f"https://huggingface.co/datasets/{lock['repository']}/resolve/{lock['revision']}/"
    local = acquire(base + lock["metadata_path"], cache / "vab-seqdep-en.json", lock["metadata_sha256"])
    rows = load(local)
    if len({r["id"] for r in rows}) != len(rows) or {r["path"] for r in rows} != set(lock["audio"]):
        raise ValueError("VoiceAgentBench row or audio roster changed")
    for i, row in enumerate(rows):
        menu = {f["name"]: f for f in row["functions"]}
        if len(menu) != len(row["functions"]):
            raise ValueError("Ambiguous official schema")
        nodes, edges = project_calls(row["expected_tool_call"], menu)
        yield dict(id=row["id"], source_row=i, language="en", domain=row["agent"],
                   audio=dict(url=base + quote(row["path"]), sha256=lock["audio"][row["path"]]),
                   criteria=menu,
                   native_label=row["expected_tool_call"], nodes=nodes, edges=edges)
