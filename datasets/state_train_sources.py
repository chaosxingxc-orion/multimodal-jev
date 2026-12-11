"""Sample only source TRAIN. The sealed test identities are exclusion keys."""
from collections import Counter, defaultdict, deque
import hashlib
import re

from resources import locator, records
from slu_continuous import slurp_rows, stop_rows
from state_data import norm, template, tokens


def slurp_goal(r):
    label=r["native"]["intent"]
    text=r["text"].lower()
    annotation=r["native"]["sentence_annotation"]
    if re.search(r"\b(if|otherwise|instead|unless|except|then|but|don't|dont|not|already)\b",text):
        return None
    if label in {"iot_wemo_on","iot_wemo_off","iot_hue_lighton","iot_hue_lightoff"}:
        if not re.search(r"\b(lights?|lamps?|plugs?|sockets?|wemo)\b",text) or re.search(r"\b(at|until|when|every|all|tomorrow|dim|setting)\b",text):
            return None
        direction="off" if label.endswith("off") else "on"
        if re.search(r"\b(turn|switch|shut|power|put)\b",text) and re.search(r"\b"+direction+r"\b",text):
            return "power_"+direction
    if label=="calendar_remove" and re.search(r"\b(cancel|remove|delete|erase)\b",text):
        if re.search(r"\b(all|every|next|first|last|everything|events|appointments|meetings|reminders|it|that|them)\b",text):
            return None
        if ("[event_name" in annotation or re.search(r"\b(meeting|appointment|event)\b",text)
                and re.search(r"\b(at|on|with|for|tomorrow)\b",text)):
            return "cancel_event"
    if (label=="calendar_set" and re.search(r"\bremind me\b",text) and len(text.split())>=6
            and re.search(r"\b(to [a-z]+|about [a-z]+|that i)\b",text)
            and not re.search(r"\b(this event|what time|what day|the date of)\b",text)):
        return "create_reminder"
    if label=="transport_taxi" and re.search(r"\b(book|hail|call|reserve)\b",text) and re.search(r"\b(taxi|uber|cab|lyft)\b",text) and "cheapest" not in text:
        return "cab_book"
    if label=="takeaway_order" and "when" not in text and re.search(r"\border\b",text) and re.search(r"\b(pizza|sushi|burger|chinese|wings|thai|chicken|noodles|sandwich|salad|curry)\b",text):
        return "meal_order"
    if label=="play_music" and re.search(r"\bplay\b",text) and "[song_name" in annotation and not re.search(r"\b(album|playlist|next|last|favorite|repeat|some|mix|genre|anything|whatever|random|any)\b",text):
        return "media.catalog_playback"
    return None


def stop_goal(r):
    text=r["text"].lower()
    tree=r["native"]
    if tree.startswith(("[IN:PAUSE_TIMER ", "[IN:RESUME_TIMER ")) and re.search(r"\b(and|in|at|running|stopped|paused|already|starting at)\b",text):
        return None
    if re.search(r"\b(all|both|again|already|after|until|if|unless|then|instead|restart|except|ignore|paused|stopped)\b|\band (?:start|add|set|play|cancel|make)\b",text):
        return None
    if re.search(r"\b(in \d+|in (five|ten|fifteen)|at the|tomorrow|later|when|additional|extra|another|longer|add|extend|plus)\b",text):
        return None
    if tree.startswith("[IN:PAUSE_TIMER ") and "timer" in text and re.search(r"\b(pause|suspend|halt)\b",text):
        return "timer_pause"
    if tree.startswith("[IN:RESUME_TIMER ") and "timer" in text and re.search(r"\b(resume|continue)\b",text):
        return "timer_resume"
    if tree.startswith("[IN:GET_DIRECTIONS ") and "[SL:DESTINATION " in tree and re.search(r"\b(navigate|take me to|guide me to)\b",text):
        return "route"
    if (tree.startswith("[IN:PLAY_MUSIC ") and "[SL:MUSIC_TRACK_TITLE " in tree and re.match(r"^(please )?play ",text)
            and not re.search(r"\b(album|playlist|other|next|again|repeat|some|mix|genre|anything|whatever|random|any)\b",text)):
        return "media.catalog_playback"
    return None


def train_candidates(data,cache,test):
    from state_contact_train import train_rows as contacts
    from state_cats_train import train_rows as cats
    blocked={token for r in test for token in tokens(r)}
    base_split_families=set()
    for split in ("dev","test"):
        for r in records(data/(split+".jsonl.gz")):
            if r["task"] in {"stop","slurp"}:
                base_split_families.add(r["family"])
    def pool():
        for fetch, classify in ((slurp_rows,slurp_goal),(stop_rows,stop_goal)):
            for r in fetch(data,cache,"train"):
                if r["family"] not in base_split_families:
                    goal=classify(r)
                    if goal:
                        yield dict(r,policy=goal)
        yield from cats(data,cache)
        yield from contacts(data,cache)

    groups=defaultdict(lambda: defaultdict(list))
    for r in pool():
        if r["split"]!="train":
            raise ValueError("Only publisher TRAIN can supply supervision")
        if not blocked.intersection(tokens(r)):
            groups[r["language"],r["policy"],r["source"]][r["speaker"] or "unknown"].append(r)
    seen=set()
    templates=Counter()
    for group, speakers in sorted(groups.items()):
        # One item per available speaker before returning to the same speaker.
        queues=deque(deque(sorted(v,key=lambda r:hashlib.sha256(r["id"].encode()).digest()))
                     for _,v in sorted(speakers.items()))
        accepted=0
        while queues and accepted<72:
            q=queues.popleft()
            r=q.popleft()
            if q:
                queues.append(q)
            keys={("text",norm(r["text"])),("family",r["source"],r["family"]),("audio",locator(r["audio"]))}
            if r["audio"].get("sha256"):
                keys.add(("sha",r["audio"]["sha256"]))
            tpl=(group,template(r))
            if seen & keys or templates[tpl]>=3:
                continue
            seen.update(keys)
            templates[tpl]+=1
            accepted+=1
            yield r
