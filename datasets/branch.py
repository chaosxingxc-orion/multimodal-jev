"""One semantic branch from the official STOP tree, independent of model implementation."""
from collections import defaultdict
import re

from resources import records


def intents(tree):
    """Return the root and its direct intent children; slots may intervene."""
    stack = []
    root = None
    children = set()
    depth = 0
    for node in re.finditer(r"\[(IN|SL):([^\s\]]+)|\]", tree):
        kind, name = node.groups()
        if kind:
            stack.append(kind)
            if kind == "IN":
                if depth == 0:
                    root = name
                if depth == 1:
                    children.add(name)
                depth += 1
        elif stack.pop() == "IN":
            depth -= 1
    if stack or root is None:
        raise ValueError("Invalid STOP tree")
    return root, sorted(children)


def menus_from_train(train):
    seen = defaultdict(set)
    for r in records(train):
        if r["task"] == "stop":
            root, children = intents(r["native_label"])
            seen[root].update(children)
    return {root:{c:"The request contains the immediate subordinate intent "+c.lower().replace("_"," ")+
                    " within the "+root.lower().replace("_"," ")+" task." for c in sorted(children)}
            for root,children in sorted(seen.items()) if len(children)>=2}


def branch_projection(row, branches):
    root, children = intents(row["native_label"])
    if root not in branches:
        return "parent_without_two_train_options", children
    if not set(children) <= branches[root].keys():
        return "child_outside_train_menu", children
    return "eligible", children
