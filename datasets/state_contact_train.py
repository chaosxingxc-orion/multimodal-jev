"""Project publisher Contact-Attendant TRAIN dialogs onto the directory transfer policy."""

from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import re

from continuous_zh_source import LOCK, POLICY, request_key
from resources import ROOT, acquire, load, records
from state_data import tokens, verified_rows


# The publisher's generate_requests.py fixes these explicit request bodies.
# The four Chinese and two English bare transfer templates in B TEST are absent.
FORMS = (
    ("zh_connect_extension", "zh", "幫我接{full_chinese}的分機"),
    ("en_request_to_speak", "en", "i'd like to speak to {display_en} please."),
    ("zh_mix_transfer", "mix", "幫我轉 {display_en}"),
    ("zh_mix_connect_surname", "mix", "請接 {english_first}，{surname_hanzi}{honorific}"),
    ("zh_mix_connect_name", "mix", "麻煩接一下 {display_en}"),
)
FILLERS = {
    "zh": ("", "喂你好，", "那個，", "嗯，", "請問一下，", "麻煩一下，", "你好，", "欸，"),
    "en": ("", "um, ", "uh, ", "hi, ", "hello, ", "sorry, ", "yeah, ", "ok so, "),
}
ZH_CALLERS = "王李張林周趙"
EN_CALLERS = ("John", "Mike", "Sarah", "David", "Linda", "Paul", "Mary", "Tom")
ORGANIZATIONS = ("ABC Company", "the bank", "DHL", "head office", "Acme", "the supplier")
SPEAKERS = {
    "zhtw_hsiaochen": "zh-TW-HsiaoChenNeural",
    "zhtw_yunjhe": "zh-TW-YunJheNeural",
    "zhcn_xiaoxiao": "zh-CN-XiaoxiaoNeural",
    "zhcn_yunxi": "zh-CN-YunxiNeural",
    "enus_emma": "en-US-EmmaNeural",
    "enus_guy": "en-US-GuyNeural",
    "zhtw_hsiaoyu": "zh-TW-HsiaoYuNeural",
    "enus_aria": "en-US-AriaNeural",
}


def introductions(language):
    if language == "zh":
        return [form.format(c=caller) for caller in ZH_CALLERS for form in (
            "你好我是{c}，", "喂您好，我這邊是{c}，", "我是{c}，", "您好敝姓{c}，")]
    return [prefix for caller in EN_CALLERS for prefix in (
        f"hello, {caller} here, ", f"yeah this is {caller}, ", f"good morning, {caller} speaking, ",
        *(f"hi, this is {caller} from {org}, " for org in ORGANIZATIONS))]


def transfer_prompts(directory):
    """Match publisher audio IDs by recomputing their documented text MD5 prefix."""
    prompts = defaultdict(list)
    for contact in directory:
        for template, language, form in FORMS:
            body_forms = {form.format(**contact, honorific=honorific) for honorific in ("先生", "小姐")}
            carrier = "zh" if language == "zh" else "en"
            prefixes = [(prefix, "request", template) for prefix in FILLERS[carrier]]
            prefixes.extend((prefix, "distractor", template + "_caller_introduction")
                            for prefix in introductions(carrier))
            for body in sorted(body_forms):
                for prefix, style, template_key in prefixes:
                    text = prefix + body
                    key = "e" + hashlib.md5(text.encode("utf8"), usedforsecurity=False).hexdigest()[:10]
                    prompts[key].append((text, language, style, template_key, contact))
    return prompts


def observed_native(dialog, contact, native_language):
    """Require the publisher's search, matching result and first assistant response."""
    user, assistant, tool, reply, *later = dialog["turns"]
    call = assistant.get("tool_call")
    action = dialog["gold_action"]
    expected_query = contact["full_chinese"] if action == "resolve" and native_language == "zh" else contact["display_en"]
    if (user["role"] != "user" or assistant["role"] != "assistant" or reply["role"] != "assistant"
            or call != {"name": "search_contacts", "arguments": {"query": expected_query}}
            or tool["role"] != "tool" or tool.get("name") != "search_contacts"):
        return None
    matches = tool["content"]
    name = contact["display_en"]
    text = reply.get("text", "")
    if not matches or any(
        match["name"] != name or match["score"] != 100 or not re.fullmatch(r"[0-9]{4}", match["ext"])
        for match in matches
    ):
        return None
    if action == "resolve":
        if (later or len(matches) != 1
                or matches[0]["ext"] != contact["ext"] or matches[0]["dept"] != contact["department"]
                or text != f"Connecting you to {name}, extension {contact['ext']}."):
            return None
        world, terminal = 0, "phone.transfer"
    else:
        if (len(matches) < 2 or len({m["ext"] for m in matches}) != len(matches)
                or len({m["dept"] for m in matches}) != len(matches)
                or not text.startswith(f"I found several people named {name} ")
                or not text.endswith("Which department?")):
            return None
        world, terminal = 1, "contact.ask"
    return dict(label=dict(action=action, name=name), tool_call=call, directory_matches=matches,
                reply=text, observed_world=world, observed_action=terminal,
                projected_goal="transfer", language=native_language, speech="synthetic")


def train_rows(data: Path, cache: Path):
    blocked = {key for row in verified_rows(data, "test") for key in tokens(row)}
    lock = load(LOCK)
    source = lock["source"]
    source_id = source["id"]
    base_url = f"{source['url']}/resolve/{source['revision']}/"

    def source_file(key):
        spec = source[key]
        return acquire(base_url + spec["path"], cache / source_id / spec["path"], spec["sha256"])

    official_test = list(records(source_file("test")))
    official_families = {request_key(row["audio"]) for row in official_test}
    official_speakers = {row["voice"] for row in official_test}
    held_out_contacts = {official_test[pick["row"]]["name"] for pick in lock["rows"]}
    with source_file("directory").open(encoding="utf8", newline="") as f:
        prompts = transfer_prompts(list(csv.DictReader(f)))

    buckets = defaultdict(list)
    for index, dialog in enumerate(records(source_file("train_pointer"))):
        if dialog["gold_action"] not in {"resolve", "disambiguate"}:
            continue
        path = dialog["turns"][0]["audio"]
        family = request_key(path)
        if not path.endswith("_a0.wav") or family in official_families or len(prompts.get(family, ())) != 1:
            continue
        short_voice = Path(path).stem.removeprefix(family + "_").removesuffix("_a0")
        speaker = SPEAKERS[short_voice]
        if speaker in official_speakers:
            continue
        text, native_language, style, template_key, contact = prompts[family][0]
        if (contact["display_en"] in held_out_contacts or dialog["lang"] != native_language
                or dialog.get("style", style) != style):
            continue
        native = observed_native(dialog, contact, native_language)
        if native is None:
            continue
        native["style"] = style
        ident = f"{source_id}:{family}"
        row = dict(id=ident, policy=POLICY, language="en" if native_language == "en" else "zh",
                   source=source_id, source_id=f"{source['train_pointer']['path']}#{index}",
                   family=ident, request_key=family, template=template_key, speaker=speaker, text=text,
                   audio=dict(url=base_url + path), split="train", native=native,
                   evidence="native-train-one-world")
        if blocked.isdisjoint(tokens(row)):
            buckets[template_key, native["observed_world"]].append(row)

    # Alternate observed worlds and templates. Count each mock contact once.
    used_contacts = set()
    audio_hashes = load(ROOT / "locks/contact-train-audio-v3.json")
    groups = {key: iter(sorted(rows, key=lambda row: (row["request_key"], row["source_id"])))
              for key, rows in buckets.items()}
    templates = sorted({template for template, _ in groups})
    for wanted in (1, 0, 1):
        for template in templates:
            for world in (wanted, 1 - wanted):
                for row in groups.get((template, world), ()):
                    name = row["native"]["label"]["name"]
                    if name not in used_contacts:
                        used_contacts.add(name)
                        row["audio"]["sha256"] = audio_hashes[row["id"]]
                        yield row
                        break
                else:
                    continue
                break
