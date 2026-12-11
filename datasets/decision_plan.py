"""Replay a one-pass contingent SpokenFC plan with the frozen sequential harness."""
from resources import compact
from serial_execution_train import STOP
from spokenfc_chain import evaluate


def history_key(history):
    return compact([[h["action"], h["receipt"]] for h in history])


def path_targets(row):
    """Conditional trajectory judgements for supervised TRAIN construction.

    The hypothetical receipt condition qualifies the proposition; it is never
    an observation supplied to a live policy before an action is executed.
    """
    if row["split"] != "train":
        raise ValueError("Path supervision requires TRAIN")
    actions = row["actions"]
    for reject in (None, *range(len(actions))):
        right = tuple(actions if reject is None else [*actions[:reject + 1], STOP])
        variants = {right, right[:-1], tuple(reversed(right)), right + (right[-1],)}
        variants.update(right[:i] + (wrong,) + right[i + 1:]
                        for i in range(len(right)) for wrong in row["candidates"] if wrong != right[i])
        for path in sorted(variants):
            yield dict(rejected_write=reject, proposed_actions=list(path), label=int(path == right))


def evaluate_once(rows, propose):
    """propose(initial_packet) returns {history_key: {candidate_id: probability}}.

    A plan supplies a policy for hypothetical receipt histories. Only the replay
    engine observes which receipts actually occurred. An unspecified reached
    history is an invalid plan, not a reason to call the model a second time.
    """
    plans = {}

    def score(packet):
        key = packet["audio"]["sha256"]
        if key not in plans:
            if packet["history"]:
                raise ValueError("Expected initial state before any hypothetical receipt")
            plans[key] = propose(packet)
        history = history_key(packet["history"])
        if history not in plans[key]:
            raise ValueError("One-pass plan omitted a reached history: " + history)
        return plans[key][history]

    return evaluate(rows, score)
