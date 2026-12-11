"""Export one reference harness decision graph from a frozen evaluation view."""
import argparse
import json
from pathlib import Path

from evaluate import EXTERNAL, VIEWS, read_view, unique
from harness import REFERENCE_THRESHOLD, choose, evidence_for_menu
from resources import load


def profile(widths):
    depth = len(widths)
    width = max(widths)
    if depth == 1:
        schedule = "single" if width == 1 else "parallel"
    else:
        schedule = "serial" if width == 1 else "mixed"
    return dict(schedule=schedule, depth=depth, stage_widths=widths, decisions=sum(widths))


def decision_graph(view, menu, *, branches=None, retained=None, predicted_parent=None):
    """Menu IDs and policy tables are public. No transcript, gold or speaker is used."""
    if predicted_parent is not None and (view != "stop-branch" or predicted_parent not in menu):
        raise ValueError("Expected an available STOP parent")
    nodes, edges, exits = {}, [], []

    def node(op, **metadata):
        ident = f"n{len(nodes)}"
        nodes[ident] = dict(op=op, **metadata)
        return ident

    def edge(source, target, **condition):
        edges.append(dict(source=source, target=target, **condition))

    if view == "stop-branch":
        if branches is None:
            raise ValueError("Missing STOP branch menus")
        shape = "exclusive_parent_tree"
        root = node("choice", candidates=list(menu))
        parents = menu if predicted_parent is None else [predicted_parent]
        for parent in parents:
            children = branches.get(parent, {})
            result = node("return_parent_and_set", parent=parent)
            edge(root, result, when_choice=parent)
            for candidate in children:
                bit = node("member", candidate=candidate, threshold=REFERENCE_THRESHOLD)
                edge(root, bit, when_choice=parent)
                edge(bit, result)
            widths = [1, len(children)] if children else [1]
            exits.append(dict(outputs=[result], parent=parent, **profile(widths)))
    elif view in EXTERNAL or view in ("slurp-choice", "stop-choice"):
        shape = "single_choice"
        root = node("choice", candidates=list(menu))
        exits.append(dict(outputs=[root], **profile([1])))
    elif view in ("slurp-menu", "entity-select", "a2t-select", "speechfc-select"):
        replay = view == "slurp-menu"
        shape = "shared_menu_replay" if replay else "parallel_members"
        full = node("collect_set", scope="full")
        outputs = [full]
        if replay:
            if retained is None:
                raise ValueError("Missing restricted SLURP menu")
            reduced = node("collect_set", scope="restricted")
            outputs.append(reduced)
        for candidate in menu:
            bit = node("member", candidate=candidate, threshold=REFERENCE_THRESHOLD)
            edge(bit, full)
            if replay and candidate in retained:
                edge(bit, reduced)
        exits.append(dict(outputs=outputs, **profile([len(menu)])))
    else:
        raise ValueError(f"No decision graph for {view}")
    return dict(schema="spoken-jev/decision-graph/v1", view=view, shape=shape,
                scope="activated" if predicted_parent is not None else "policy",
                nodes=nodes, edges=edges, exits=exits)


def root_from_submission(path, ident, menu, kind):
    match = None
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line, object_pairs_hook=unique)
            if record["id"] == ident:
                if match is not None:
                    raise ValueError(f"Repeated prediction for {ident}")
                match = record
    if match is None:
        raise ValueError(f"Missing prediction for {ident}")
    parent = choose(evidence_for_menu(menu, match["probabilities"], kind))
    if "branch_root" in match and match["branch_root"] != parent:
        raise ValueError("Submitted branch does not match predicted parent")
    return parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--view", required=True, choices=VIEWS)
    parser.add_argument("--id", required=True)
    parser.add_argument("--predictions", type=Path, help="STOP root probability JSONL")
    parser.add_argument("--evidence", choices=["membership", "menu"], default="membership")
    args = parser.parse_args()
    if args.predictions and args.view != "stop-branch":
        parser.error("--predictions resolves the STOP exclusive parent")
    for row, menu, _, _ in read_view(args.data, args.view):
        if row["id"] != args.id:
            continue
        kwargs = {}
        if args.view == "stop-branch":
            kwargs["branches"] = load(args.data / "branches.json")
            if args.predictions:
                kwargs["predicted_parent"] = root_from_submission(args.predictions, args.id, menu, args.evidence)
        elif args.view == "slurp-menu":
            kwargs["retained"] = set(load(args.data / "restricted.json"))
        graph = decision_graph(args.view, menu, **kwargs)
        print(json.dumps(dict(id=args.id, **graph), ensure_ascii=False, indent=2))
        return
    parser.error(f"Unknown ID for {args.view}: {args.id}")


if __name__ == "__main__":
    main()
