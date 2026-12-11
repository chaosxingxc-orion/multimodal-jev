"""Build and replay the two-decision VoiceAgentBench travel pilot. No argument interface."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from evaluate import read_predictions
from harness import evidence_for_menu, select
from resources import ROOT, compact, load, records, writer
from vab_graph import extract


VERSION = "continuous-v2"
FARE = "trip.estimate_cost"
SUPPLY = "vehicle.check_availability"
BOOK = "trip.confirm_booking"
QUOTE = "harness.report_fare"
AVAILABLE = "harness.report_available"
NONE = "harness.report_no_cabs"
PROBES = {FARE: "Request a fare estimate.", SUPPLY: "Check for available cabs."}
ACTIONS = {QUOTE: "Communicate the quoted fare.", AVAILABLE: "Report that cabs are available.",
           NONE: "Report that no cab is available.", BOOK: "Proceed with the requested booking."}
POLICY = ("For an inquiry, check and report each requested fact. For a booking, check both fare "
          "and supply. With supply, proceed with booking; without supply, report no cabs. "
          "Proceeding with booking includes confirming availability. The harness supplies all "
          "execution arguments. Select every applicable action.")
COHORT = {"fare": [2, 3, 16, 19, 22, 39], "supply": [0, 7, 14],
          "fare_and_supply": [15], "book": [10, 20, 30]}
GOALS = {f"seqdep_tool_{i}": goal for goal, numbers in COHORT.items() for i in numbers}
PROBE_GOLD = {"fare": {FARE}, "supply": {SUPPLY}, "fare_and_supply": {FARE, SUPPLY},
              "book": {FARE, SUPPLY}}
FILES = ("official-audit.jsonl.gz", "pilot-test.jsonl.gz")


def opaque(*parts):
    return hashlib.sha256(compact(parts).encode()).hexdigest()[:24]


def content_hash(path):
    with gzip.open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(cache, folder):
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / VERSION
    expected = load(ROOT / "locks/continuous-v2.json")
    if dest.exists():
        if any(content_hash(dest / name) != expected["files"][name] for name in FILES):
            raise ValueError("The local pilot differs from the frozen receipt")
        return
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp) / VERSION
        stage.mkdir()
        included = set()
        with writer(stage / FILES[0]) as audit, writer(stage / FILES[1]) as pilot:
            for row in extract(cache):
                goal = GOALS.get(row["id"])
                reason = ("eligible" if goal else "additional cancellation or disclosure constraint"
                          if row["id"] in {"seqdep_tool_11", "seqdep_tool_34"} else
                          "outside the travel policy")
                audit(dict(row, review=reason))
                if goal:
                    required = PROBE_GOLD[goal] | ({BOOK} if goal == "book" else set())
                    if not required.issubset(row["nodes"].values()):
                        raise ValueError(f"Unsupported goal for {row['id']}")
                    included.add(row["id"])
                    pilot(dict(id=opaque(VERSION, row["id"]), source_id=row["id"], audio=row["audio"],
                               goal=goal, language="en", speaker=None, difficulty=1 if goal == "fare" else 4))
        if included != set(GOALS) or any(content_hash(stage / n) != expected["files"][n] for n in FILES):
            raise ValueError("Pilot roster or source bytes differ from the frozen receipt")
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir() or any(content_hash(dest / n) != expected["files"][n] for n in FILES):
                raise


def terminal(goal, has_cabs):
    if goal == "book":
        return {BOOK if has_cabs else NONE}
    result = {QUOTE} if FARE in PROBE_GOLD[goal] else set()
    if SUPPLY in PROBE_GOLD[goal]:
        result.add(AVAILABLE if has_cabs else NONE)
    return result


def root_input(row):
    return dict(id=row["id"], audio=row["audio"], policy=POLICY, criteria=PROBES,
                question="Which checks should the harness make for this request?")


def continuation(row, chosen, has_cabs):
    # Only the harness knows the fixture world. An unrequested fact is never disclosed.
    observed = {}
    if FARE in chosen:
        observed[FARE] = "A current fare quote was issued."
    if SUPPLY in chosen:
        observed[SUPPLY] = "The dispatch search returned two cars." if has_cabs else "The dispatch search returned zero cars."
    return dict(id=opaque(row["id"], sorted(observed.items())), audio=row["audio"], policy=POLICY,
                observations=observed, criteria=ACTIONS, question="Which actions should the harness take now?")


def checked(submissions, ident, criteria):
    row = submissions[ident]
    if set(row) != {"id", "probabilities"}:
        raise ValueError("Submit only the ID and action probabilities")
    return evidence_for_menu(criteria, row["probabilities"], "membership")


def replay(rows, roots, oracle=False):
    if not oracle and set(roots) != {r["id"] for r in rows}:
        raise ValueError("Missing or extra first-round IDs")
    steps, episodes = {}, []
    for r in rows:
        gold = PROBE_GOLD[r["goal"]]
        ev = {k: int(k in gold) for k in PROBES} if oracle else checked(roots, r["id"], PROBES)
        chosen = set(select(ev))
        paths = []
        for has_cabs in (False, True):
            item = continuation(r, chosen, has_cabs)
            steps[item["id"]] = item
            paths.append((item["id"], terminal(r["goal"], has_cabs)))
        episodes.append((r, ev, paths))
    return [steps[k] for k in sorted(steps)], episodes


def brier(evidence, gold):
    return mean((p - (k in gold)) ** 2 for k, p in evidence.items())


def score(rows, roots, ends, oracle=False):
    steps, episodes = replay(rows, roots, oracle)
    if set(ends) != {s["id"] for s in steps}:
        raise ValueError("Missing, stale or extra second-round IDs")
    by_audio, root_loss, terminal_loss = [], [], []
    for r, ev, paths in episodes:
        gold = PROBE_GOLD[r["goal"]]
        first_ok = set(select(ev)) == gold
        root_loss.append(brier(ev, gold))
        terminal_ok, losses = [], []
        for ident, target in paths:
            end_ev = checked(ends, ident, ACTIONS)
            terminal_ok.append(set(select(end_ev)) == target)
            losses.append(brier(end_ev, target))
        if first_ok:
            terminal_loss.append(mean(losses))
        by_audio.append(dict(id=r["id"], goal=r["goal"], first_ok=first_ok,
                             relevant=paths[0][1] != paths[1][1],
                             both=first_ok and all(terminal_ok), path_acc=first_ok * mean(terminal_ok)))
    def summarize(group):
        return dict(requests=len(group), both_worlds_exact=mean(int(x["both"]) for x in group),
                    path_exact=mean(x["path_acc"] for x in group))
    sensitive = [x for x in by_audio if x["relevant"]]
    return dict(protocol=VERSION, mode="gold-checks" if oracle else "predicted-checks",
                primary_metric="state_sensitive.both_worlds_exact",
                primary_correct_n=sum(x["both"] for x in sensitive), primary_request_n=len(sensitive),
                overall=summarize(by_audio),
                first_exact=None if oracle else mean(int(x["first_ok"]) for x in by_audio),
                first_error_n=None if oracle else sum(not x["first_ok"] for x in by_audio),
                first_member_brier=None if oracle else mean(root_loss),
                terminal_brier_correct_first=mean(terminal_loss) if terminal_loss else None,
                terminal_brier_request_n=len(terminal_loss),
                state_sensitive=summarize(sensitive),
                quote_only=summarize([x for x in by_audio if not x["relevant"]]),
                by_goal={g: summarize([x for x in by_audio if x["goal"] == g]) for g in COHORT})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "export", "route", "score"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--roots", type=Path)
    parser.add_argument("--ends", type=Path)
    parser.add_argument("--oracle", action="store_true", help="Use correct first actions for a separate diagnostic")
    a = parser.parse_args()
    if a.command == "build":
        if not a.cache:
            parser.error("build requires --cache")
        build(a.cache, a.data)
        return
    if not a.out:
        parser.error("--out is required")
    path = a.data / VERSION / FILES[1]
    if content_hash(path) != load(ROOT / "locks/continuous-v2.json")["files"][FILES[1]]:
        raise ValueError("Pilot test differs from the frozen receipt")
    rows = list(records(path))
    if a.command == "export":
        result = [root_input(r) for r in sorted(rows, key=lambda r:r["id"])]
    else:
        if bool(a.roots) == a.oracle or (a.command == "score" and not a.ends):
            parser.error("Supply exactly one of --roots and --oracle; score also needs --ends")
        roots = read_predictions(a.roots) if a.roots else None
        result = (replay(rows, roots, a.oracle)[0] if a.command == "route" else
                  score(rows, roots, read_predictions(a.ends), a.oracle))
    with a.out.open("x", encoding="utf8") as f:
        if isinstance(result, list):
            for item in result:
                print(compact(item), file=f)
        else:
            print(json.dumps(result, indent=2), file=f)


if __name__ == "__main__":
    main()
