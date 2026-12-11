"""Collect compatible official TRAIN recordings only after the scale test is sealed."""
from collections import defaultdict
import re

from resources import locator
import decision_rules_scale as rules
from scale_data import ALIASES, text_id
from scale_stop import source_rows
from scale_timers_train import train_rows as timers
from slu_continuous import slurp_rows
from state_cats_train import train_rows as cats
from state_data import tokens, verified_rows
from state_train_sources import slurp_goal


def source_pool(data,cache):
    yield from verified_rows(data,"train")
    yield from source_rows(data,cache,"train")
    yield from cats(data,cache)
    yield from timers(data,cache)
    for r in slurp_rows(data,cache,"train"):
        goal=slurp_goal(r)
        if not goal and r["native"]["intent"]=="alarm_set":
            t=r["text"].casefold()
            if (re.search(r"\b(set|create|add) (?:up )?(?:an?|one) alarm\b",t)
                    and re.search(r"\b(am|pm|o'clock|noon|midnight)\b",t)
                    and not re.search(r"\b(another|change|instead|if|after|existing|except)\b",t)):
                goal="scale_create_alarm"
        if goal:
            yield dict(r,policy=goal)


def train_samples(data,cache,test):
    blocked={t for r in test for t in tokens(r)}
    by_audio={}
    by_text=defaultdict(set)
    for row in source_pool(data,cache):
        if row["split"]!="train":
            raise ValueError("Unapproved partition")
        if blocked.intersection(tokens(row)):
            continue
        policy=ALIASES.get(row["policy"],row["policy"])
        if policy not in rules.RULES or not (row["native"] and row["text"] and row["language"] in {"zh","en"}):
            raise ValueError("Invalid TRAIN decision or missing source evidence")
        ref=locator(row["audio"])
        if ref in by_audio:
            if policy!=by_audio[ref]["policy"]:
                raise ValueError("Different TRAIN goals on same recording")
            continue
        by_audio[ref]=dict(row,policy=policy,evidence=row.get("evidence","published-service-rule"),difficulty=4)
        by_text[text_id(row)].add(policy)
    rows=sorted((r for r in by_audio.values() if len(by_text[text_id(r)])==1),key=lambda r:r["id"])
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Repeated TRAIN ID")
    return rows
