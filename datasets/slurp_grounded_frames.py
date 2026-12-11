"""SLURP frames with auditable, utterance-local contrasts and variable menu size."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import re
import tempfile

from continuous import content_hash
from resources import ROOT, compact, load, records, writer
from slurp_decision_chain import frame, fingerprint
from slurp_parallel_frames import CONDITIONS, INTENTS, SPLITS, blind, controlled_inputs, supports_condition
import slurp_parallel as source


VERSION = "slurp-grounded-frames-v3"
LOCK = ROOT / "locks" / (VERSION + ".json")
LIMIT = 10
HOUR = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
MINUTE = r"(?:ten|fifteen|twenty|thirty|forty|forty five|fifty)"
CLOCK = rf"{HOUR}(?: {MINUTE})?(?: (?:am|pm|a m|p m|o'clock))?"
DAY = r"(?:today|tomorrow|yesterday|(?:(?:next|this) )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
PART = r"(?:morning|afternoon|evening)"
TIME_TYPES = {"date": DAY, "time": CLOCK, "timeofday": PART}
# For a lone slot, count omission only for a separately specified constraint.
SINGLE_OMISSION = {"date", "time", "timeofday", "general_frequency", "house_place", "color_type",
                   "change_amount", "person", "business_name", "place_name", "transport_agency",
                   "event_name", "food_type", "app_name"}
REDUNDANT = {"event", "events", "food", "person", "location", "time", "place", "room"}
MENTION = r"(?:remind me to|reminder to|reminder for me to) "
INTENT_CUES = (
    ("calendar/set", "email/sendemail", MENTION + r"(?:send (?:an? |that |the )?e-?mail|email)\b"),
    ("calendar/set", "transport/taxi", MENTION + r"(?:book|order|call) (?:a |an |the )?(?:taxi|cab|uber)\b"),
    ("calendar/set", "iot/hue_lightoff", MENTION + r"(?:switch|turn) off (?:the |my )?(?:lights?|lamps?)\b"),
    ("calendar/set", "iot/coffee", MENTION + r"(?:make|brew) (?:some |my )?coffee\b"),
    ("alarm/remove", "alarm/set",
     r"(?:remove|delete|cancel|disable) (?:the |all |my )?alarms? (?:that (?:is |was )?|which i )?set for\b"),
    ("calendar/remove", "calendar/set",
     r"(?:remove|delete|cancel) (?:the |my )?(?:appointment|meeting|event) (?:that (?:is |was )?)?scheduled for\b"),
)


def evidence(tokens, span, role):
    return dict(role=role, token_indices=list(span), quote=" ".join(tokens[i] for i in span))


def mentions(tokens, entities):
    spans = {}
    for entity in entities:
        ids = entity["span"]
        quote = evidence(tokens, ids, entity["type"])
        spans.setdefault((entity["type"], source.norm(quote["quote"])), quote)
    return spans


def intent_contrast(intent, tokens, cues=INTENT_CUES):
    pieces = [source.norm(t) for t in tokens]
    text = " ".join(pieces)
    offsets, start = [], 0
    for token in pieces:
        offsets.append((start, start + len(token)))
        start += len(token) + 1
    for parent, alternative, pattern in cues:
        if intent != parent:
            continue
        match = re.search(r"\b" + pattern, text)
        if match:
            ids = [i for i, (a, b) in enumerate(offsets) if a < match.end() and b > match.start()]
            return alternative, evidence(tokens, ids, "action_in_context")
    return None


def make_row(row, *, cues=INTENT_CUES, single_omission=SINGLE_OMISSION, linked_roles=()):
    tokens = row["native"]["tokens"]
    spans = mentions(tokens, row["native"]["entities"])
    pairs = set(spans)
    if pairs != {tuple(p) for p in row["bindings"]}:
        raise ValueError("Source binding and token span disagree: " + row["id"])
    intent = row["intent"]
    truth = frame(intent, pairs)
    candidates = {}

    def add(i, slots, kind, rule, anchors):
        f = frame(i, slots)
        key = compact(f)
        if f != truth and key not in candidates:
            candidates[key] = dict(id=fingerprint(row["id"], f)[:24], frame=f, kind=kind, label=0,
                                   proof=dict(rule=rule, anchors=anchors))

    cue = intent_contrast(intent, tokens, cues)
    if cue:
        add(cue[0], pairs, "intent", "mentioned_action_is_not_primary", [cue[1]])
    for p in sorted(pairs):
        t, value = p
        if len(pairs) > 1 or (t in single_omission and value not in REDUNDANT):
            add(intent, pairs - {p}, "missing_slot", "omits_annotated_constraint", [spans[p]])
        # Hour-only interpretation changes a time with explicitly nonzero minutes.
        if t == "time" and re.fullmatch(rf"{HOUR} {MINUTE}(?: (?:am|pm|a m|p m))?", value):
            ids = spans[p]["token_indices"]
            hour = source.norm(tokens[ids[0]])
            short = (t, hour)
            if re.fullmatch(HOUR, hour) and short not in pairs:
                anchors = [spans[p], evidence(tokens, ids[:1], "hour_only")]
                add(intent, pairs - {p} | {short}, "misbound_slot", "discarded_explicit_minutes", anchors)
                add(intent, pairs | {short}, "extra_slot", "counted_hour_inside_time_twice", anchors)
    # Restrict cross-binding to unambiguous, explicitly present temporal roles.
    temporal = [p for p in sorted(pairs) if p[0] in TIME_TYPES and re.fullmatch(TIME_TYPES[p[0]], p[1])]
    for left, right in combinations(temporal, 2):
        if left[0] == right[0] or left[1] == right[1]:
            continue
        for a, b in ((left, right), (right, left)):
            wrong = (b[0], a[1])
            if wrong in pairs:
                continue
            anchors = [spans[a], spans[b]]
            add(intent, pairs - {a} | {wrong}, "misbound_slot", "assign_value_to_other_attested_temporal_role", anchors)
            add(intent, pairs | {wrong}, "extra_slot", "assign_attested_value_to_both_temporal_roles", anchors)
    # A literal connector between two publisher spans makes the two roles auditable.
    for left_type, connector, right_type in linked_roles:
        for a in sorted(p for p in pairs if p[0] == left_type):
            for b in sorted(p for p in pairs if p[0] == right_type):
                lhs, rhs = spans[a]["token_indices"], spans[b]["token_indices"]
                between = list(range(max(lhs) + 1, min(rhs)))
                if not between or source.norm(" ".join(tokens[i] for i in between)) != connector:
                    continue
                swapped = {(a[0], b[1]), (b[0], a[1])}
                if swapped & pairs:
                    continue
                anchors = [spans[a], evidence(tokens, between, "connector"), spans[b]]
                add(intent, (pairs - {a, b}) | swapped, "misbound_slot", "swap_explicitly_linked_roles", anchors)
    if cue:
        bindings = [x for x in candidates.values() if x["kind"] == "misbound_slot"]
        if bindings:
            base = bindings[0]
            add(cue[0], map(tuple, base["frame"]["slots"]), "intent_and_slot",
                "mentioned_secondary_action_and_proven_misbinding", [cue[1], *base["proof"]["anchors"]])

    # Keep the best-supported distinct operations first; within-kind ties use stable IDs.
    groups = {}
    for x in candidates.values():
        groups.setdefault(x["kind"], []).append(x)
    for xs in groups.values():
        xs.sort(key=lambda x: x["id"])
    negatives = []
    for index in range(max((len(xs) for xs in groups.values()), default=0)):
        negatives.extend(xs[index] for xs in groups.values() if index < len(xs))
    items = negatives[:LIMIT] + [dict(id=fingerprint(row["id"], truth)[:24], frame=truth,
                                      kind="correct", label=1)]
    items.sort(key=lambda x: x["id"])
    atoms = {"intent": sorted({x["frame"]["intent"] for x in items}),
             "slot": [list(p) for p in sorted({tuple(p) for x in items for p in x["frame"]["slots"]})]}
    branches = {k: [dict(id=fingerprint(row["id"], k, a)[:24], candidate=a,
                         label=int(a == intent if k == "intent" else tuple(a) in pairs)) for a in vs]
                for k, vs in atoms.items()}
    result = dict(id=row["id"], source="SLURP", source_id=row["source_id"], split=row["split"],
                language=row["language"], speaker=row["speaker"], audio=row["audio"], native=row["native"],
                reference=truth, branches=branches, frames=items)
    omissions = [x["id"] for x in items if x["kind"] == "missing_slot"]
    if omissions:
        result["paired_omission_id"] = min(omissions, key=lambda k: fingerprint("paired_omission", k))
    return result


def assign_cases(rows, version):
    assigned = Counter()
    for r in sorted(rows, key=lambda x: fingerprint(version, x["id"])):
        choices = [c for c in CONDITIONS[:-1] if supports_condition(r, c)]
        c = min(choices, key=lambda k: (assigned[k], fingerprint(r["id"], k)))
        assigned[c] += 1
        _, scores = controlled_inputs(r, c)
        r["upstream_case"] = dict(condition=c, branches=scores)
    return assigned


def write_panel(folder, panel, rows):
    files = {}
    for suffix in ("", "-blind", "-upstream"):
        path = folder / (panel + suffix + ".jsonl.gz")
        with writer(path) as emit:
            for r in rows:
                if suffix == "-upstream":
                    emit(dict(id=r["id"], branches=r["upstream_case"]["branches"]))
                else:
                    emit(blind(r) if suffix else r)
        files[path.name] = content_hash(path)
    return files


def derive(data, cache, folder):
    base = source.build(data, cache)
    counts, files = {}, {}
    for split in SPLITS:
        rows = [make_row(r) for r in records(base / (split + ".jsonl.gz")) if r["intent"] in INTENTS]
        assigned = assign_cases(rows, VERSION)
        lengths = Counter(len(r["frames"])-1 for r in rows)
        kinds = Counter(x["kind"] for r in rows for x in r["frames"] if not x["label"])
        counts[split] = dict(recordings=len(rows), positives=len(rows), negatives=sum(kinds.values()),
                             negative_histogram={str(k): v for k, v in sorted(lengths.items())},
                             kinds=dict(sorted(kinds.items())), assigned=dict(sorted(assigned.items())),
                             applicable={c: sum(supports_condition(r, c) for r in rows) for c in CONDITIONS},
                             intents=dict(sorted(Counter(r["reference"]["intent"] for r in rows).items())))
        files.update(write_panel(folder, split, rows))
    return dict(version=VERSION, source=source.VERSION, max_negatives=LIMIT, counts=counts, files=files)


def build(data, cache):
    data.mkdir(parents=True, exist_ok=True)
    dest = data / VERSION
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / VERSION
        staged.mkdir()
        if derive(data, cache, staged) != load(LOCK):
            raise ValueError("Derived grounded release differs from receipt")
        (staged / "receipt.json").write_bytes(LOCK.read_bytes())
        for name in ("SLURP-GROUNDED-FRAMES.md", "SLURP-NOTICE.md"):
            (staged / name).write_bytes((ROOT / name).read_bytes())
        if dest.exists():
            if any(content_hash(dest / k) != v for k, v in load(LOCK)["files"].items()):
                raise ValueError("Existing grounded release differs from receipt")
            for p in staged.iterdir():
                if p.suffix != ".gz":
                    p.replace(dest / p.name)
        else:
            staged.rename(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    print(build(args.data, args.cache))
