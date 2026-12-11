"""Rule-extracted STOP evaluation from the frozen original TEST roster and labels."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
import unicodedata

from resources import ROOT, acquire, load, records


STEMS = tuple(f"low_resource_splits/{subset}_test" for subset in
              ("held_in", "held_out_reminder", "held_out_weather"))
ARCHIVE_BYTES = 51032752216
TREE_TAG = re.compile(r"\[(IN|SL):([A-Z0-9_]+)|\]")
NUMBER = (r"(?:\d+(?:[.:]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
          r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|half|quarter)")
DURATION = re.compile(rf"\b{NUMBER}(?:[ -]+\w+){{0,5}}[ -]+(?:seconds?|minutes?|hours?)\b")
CLOCK = re.compile(rf"\b(?:noon|midnight|{NUMBER}(?:[ -]+\w+){{0,3}}[ -]+(?:am|pm|o[' ]?clock)|at {NUMBER})\b")
MULTIPLE_OR_RANKED = re.compile(
    r"\b(?:all|every|both|several|multiple|each)\s+(?:(?:of|my|the|our)\s+){0,4}(?:alarms?|reminders?|timers?|stopwatches)\b|"
    r"\b(?:next|last|latest|first|upcoming)\s+(?:alarm|reminder|timer)\b|\b(?:alarms|reminders|timers|stopwatches)\b"
)
DUPLICATE_REQUEST = re.compile(r"\b(?:another|additional|duplicate|copy|same)\b.*\b(?:alarm|reminder|timer)\b|"
                               r"\b(?:alarm|reminder|timer)\b.*\b(?:again|duplicate)\b")
DEFERRED_TIMER = re.compile(r"\b(?:before|until|after (?:noon|midnight|lunch|dinner|breakfast|work|school)|"
                            r"tomorrow|tonight|at \w+|am|pm)\b")
REFERENCE = re.compile(r"^(?:this|that|these|those|it|them|anything|something|whatever|unknown)(?:\s|$)")
SELF = {"", "me", "my", "i", "us", "our", "myself", "mine"}
CREATE = {
    "CREATE_ALARM": "scale_create_alarm",
    "CREATE_REMINDER": "scale_create_reminder",
    "CREATE_TIMER": "scale_create_timer",
}
DELETE = {
    "DELETE_ALARM": ("scale_delete_alarm", "ALARM_NAME", "alarm"),
    "DELETE_REMINDER": ("scale_delete_reminder", "TODO", "reminder"),
    "DELETE_TIMER": ("scale_delete_timer", "TIMER_NAME", "timer"),
}
REVIEWED_ROOTS = set(CREATE) | set(DELETE) | {"SEND_MESSAGE", "GET_DIRECTIONS", "PAUSE_TIMER", "RESUME_TIMER", "PLAY_MUSIC"}


def top_slots(native):
    """Index complete top-level spans without flattening nested contacts or time expressions."""
    stack, root, slots = [], None, defaultdict(list)
    for token in TREE_TAG.finditer(native):
        kind, name = token.groups()
        if kind:
            if not stack:
                if kind != "IN" or root is not None:
                    raise ValueError(f"Invalid STOP root: {native}")
                root = name
            stack.append((kind, name, token.end()))
        else:
            if not stack:
                raise ValueError(f"Unbalanced STOP tree: {native}")
            kind, name, start = stack.pop()
            if len(stack) == 1 and kind == "SL":
                slots[name].append(native[start:token.start()].strip())
    if stack or root is None:
        raise ValueError(f"Unbalanced STOP tree: {native}")
    return root, slots


def literal(span):
    return "".join(span.split()).replace("_", " ").casefold().strip()


def words(span):
    return literal(TREE_TAG.sub("", span))


def unambiguous(span):
    text = words(span)
    return bool(text) and not REFERENCE.search(text) and text not in {"here", "there", "home", "work"}


def action_body(text, slots, keys):
    entities = {words(span) for key in keys for span in slots.get(key, ())}
    for value in sorted(entities - {""}, key=lambda s: (-len(s), s)):
        text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", "_", text)
    return text


def creation(root, text, slots):
    if "ORDINAL" in slots or "AMOUNT" in slots:
        return None
    dates = [words(item) for item in slots.get("DATE_TIME", ())]
    repeated = [words(item) for key in ("RECURRING_DATE_TIME", "DATE_TIME_RECURRING") for item in slots.get(key, ())]
    if len(repeated) > 1 or len(dates) > 2:
        return None
    if root == "CREATE_ALARM":
        body = action_body(text, slots, ("ALARM_NAME",))
        explicit = re.search(r"\b(?:set|create|schedule|put|add|wake me up|alarm)\b", body)
        timed = sum(bool(CLOCK.search(item) or DURATION.search(item)) for item in dates + repeated) == 1
        if explicit and timed and not MULTIPLE_OR_RANKED.search(body) and not DUPLICATE_REQUEST.search(body):
            return CREATE[root]
    elif root == "CREATE_REMINDER":
        todo = slots.get("TODO", ())
        recipient = [words(item) for item in slots.get("PERSON_REMINDED", ())]
        body = action_body(text, slots, ("TODO",))
        if (len(todo) == 1 and unambiguous(todo[0]) and len(recipient) <= 1 and all(r in SELF for r in recipient)
                and (dates or repeated) and re.search(r"\b(?:remind|reminder|alert|notify)\b", body)
                and not MULTIPLE_OR_RANKED.search(body) and not DUPLICATE_REQUEST.search(body)):
            return CREATE[root]
    else:
        body = action_body(text, slots, ("TIMER_NAME",))
        if (len(dates) == 1 and DURATION.search(dates[0]) and not repeated and not DEFERRED_TIMER.search(dates[0])
                and not MULTIPLE_OR_RANKED.search(body) and not DUPLICATE_REQUEST.search(body)
                and re.search(r"\b(?:timer|countdown|count down)\b", body)
                and not re.search(r"\b(?:stopwatch|resume|restart|pause|modify|change)\b", body)):
            return CREATE[root]
    return None


def deletion(root, text, slots):
    policy, name, noun = DELETE[root]
    target = slots.get(name, ())
    selectors = target or slots.get("DATE_TIME", ())
    body = action_body(text, slots, (name,))
    verb = re.search(r"\b(?:delete|cancel|remove|clear|get rid of|drop|discard)\b", body)
    item = re.search(rf"\b{noun}\b", body)
    if (len(target) <= 1 and len(selectors) == 1 and unambiguous(selectors[0])
            and "AMOUNT" not in slots and "ORDINAL" not in slots
            and not MULTIPLE_OR_RANKED.search(body) and item and verb
            and not re.search(r"\b(?:in|from)\b", body[verb.end():item.start()])):
        return policy
    return None


def send_message(text, slots):
    if len(slots.get("RECIPIENT", ())) != 1 or len(slots.get("CONTENT_EXACT", ())) != 1:
        return None
    if "GROUP" in slots or "TYPE_CONTENT" in slots:
        return None
    recipient = slots["RECIPIENT"][0]
    if "[IN:" in recipient:
        match = re.search(r"\[SL:CONTACT ([^\[\]]+)\]", recipient)
        if not match:
            return None
        recipient = match[1]
    name = literal(recipient)
    if (not re.fullmatch(r"[a-z][a-z']*(?:[ -][a-z][a-z']*){0,4}", name)
            or re.search(r"\b(?:and|or|all|everyone|somebody|anybody|him|her|them|me|mom|dad|mother|father|husband|wife|sister|brother|family|team|group)\b", name)
            or not unambiguous(recipient) or not words(slots["CONTENT_EXACT"][0])):
        return None
    body = action_body(text, slots, ("CONTENT_EXACT", "RECIPIENT"))
    if re.search(r"\b(?:text|message|send|tell|ask|let\b.+\bknow)\b", body) and not re.search(r"\b(?:reply|forward)\b", body):
        return "scale_send_message"
    return None


def project(root, text, slots):
    text = re.sub(r"\s+", " ", text.casefold()).strip()
    if root in CREATE:
        return creation(root, text, slots)
    if root in DELETE:
        return deletion(root, text, slots)
    if root == "SEND_MESSAGE":
        return send_message(text, slots)
    if root in {"PAUSE_TIMER", "RESUME_TIMER"}:
        body = action_body(text, slots, ("TIMER_NAME",))
        verb = "pause|suspend|put on hold" if root == "PAUSE_TIMER" else "resume|continue|unpause"
        if (not {"AMOUNT", "ORDINAL", "DATE_TIME"}.intersection(slots) and not MULTIPLE_OR_RANKED.search(body)
                and re.search(r"\b(?:timer|stopwatch|countdown)\b", body) and re.search(rf"\b(?:{verb})\b", body)
                and not re.search(r"\b(?:then|after|later|before|add|subtract|restart|reset)\b", body)):
            return {"PAUSE_TIMER": "timer_pause", "RESUME_TIMER": "timer_resume"}[root]
    if root == "GET_DIRECTIONS":
        destinations = slots.get("DESTINATION", ())
        if (len(destinations) == 1 and not re.search(r"\b(?:how|what|where|which|when|nearest)\b", text)
                and re.search(r"\b(?:navigate|(?:start|begin|turn on|activate) (?:the )?(?:navigation|route guidance))\b", text)):
            destination = destinations[0]
            if ("[IN:" not in destination and unambiguous(destination)
                    or re.search(r"\[IN:GET_LOCATION_(?:HOME|WORK)\b|\[SL:(?:POINT_ON_MAP|LOCATION)\s+[^\[\]]+", destination)):
                return "route"
    if root == "PLAY_MUSIC":
        titles = slots.get("MUSIC_TRACK_TITLE", ())
        body = action_body(text, slots, ("MUSIC_TRACK_TITLE", "MUSIC_ARTIST_NAME"))
        if (len(titles) == 1 and unambiguous(titles[0]) and not {"MUSIC_RADIO_ID", "MUSIC_PLAYLIST_TITLE"}.intersection(slots)
                and re.search(r"\b(?:play|listen to|put on)\b", body)
                and not re.search(r"\b(?:preview|excerpt|clip|station|playlist|shuffle|skip)\b", body)):
            return "media.catalog_playback"
    return None


def text_key(text):
    canonical = json.dumps(text, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(canonical).hexdigest()


def test_rows(data: Path, cache: Path):
    """Replay source indexing and gold checks without opening any training rows."""
    yield from source_rows(data,cache,"test")


def source_rows(data,cache,split):
    if split not in {"test","train"}:
        raise ValueError("Unknown STOP split")
    path = data / (split+".jsonl.gz")
    receipt = load(ROOT / "locks/receipt.json")
    with gzip.open(path, "rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != receipt["content_sha256"][split]:
            raise ValueError("Original manifest does not match the frozen receipt")
    spec = load(ROOT / "locks/sources.json")["stop"]
    source = acquire(spec["url"], cache / "stop", spec["sha256"])
    pairings = {}
    with tarfile.open(source) as archive:
        for stem in (s.removesuffix("_test")+"_"+split for s in STEMS):
            def lines(suffix):
                return archive.extractfile(stem + suffix).read().decode("utf8").splitlines()
            pairings[stem] = list(zip(lines(".ltr"), lines(".parse"), strict=True))

    seen = set()
    for row in records(path):
        if row["task"] != "stop":
            continue
        stem, index = row["source_key"]
        key = (stem, index)
        if key in seen or stem not in pairings or not isinstance(index, int) or not 0 <= index < len(pairings[stem]):
            raise ValueError(f"Invalid or repeated STOP {split} key: {key}")
        seen.add(key)
        letters, native = pairings[stem][index]
        if native != row["native_label"]:
            raise ValueError(f"Official STOP parse differs at {key}")
        text = letters.replace(" ", "").replace("|", " ").strip()
        normalized = " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))
        if row["text_key"] != (text_key(normalized) if normalized else None) or row["family"] != text_key(["stop", normalized]):
            raise ValueError(f"Official STOP transcript identity differs at {key}")
        if row["positive"][0] not in REVIEWED_ROOTS:
            continue
        root, slots = top_slots(native)
        if [root] != row["positive"]:
            raise ValueError(f"Official STOP root differs at {key}")
        policy = project(root, text, slots)
        if policy:
            yield dict(id=row["id"], source="STOP", source_id=f"{stem}#{index}", split=split,
                       language="en", family=row["family"], speaker=row["speaker"], text=text,
                       native=native, policy=policy, audio=dict(row["audio"], archive_bytes=ARCHIVE_BYTES))
    if len(seen) != receipt["counts"][split+"/stop"]:
        raise ValueError(f"Unexpected STOP {split} coverage: {len(seen)}")
