"""Project independent navigation and media requests from official CATSLU TRAIN."""

import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import unicodedata
import wave

from resources import ROOT, acquire, load


DOMAINS = {"map", "music", "video", "weather"}
TRAIN_ROOT = "catslu_traindev/data"
TEST_ROOT = "catslu_test/data"
TEST_ARCHIVE_SHA256 = "f04f3cf86d1c6759da348feb6ccf01e570f6968e419de0087dfc4d1da8e470b1"
PLAY_OPERATIONS = {"music": {"播放", "放", "听", "来", "点", "播"}, "video": {"播放", "看"}}
TITLE_SLOTS = {"music": ("歌曲名", "歌名"), "video": ("片名",)}
ENTITY_SLOTS = {
    "歌曲名", "歌名", "片名", "终点名称", "起点名称", "途经点名称", "poi名称",
    "歌手名", "电影人", "角色名", "主题",
}
NOISY = re.compile(r"[(（](?:unknown|noise|side|robot|music|silence)[)）]", re.I)
OTHER_GOAL = re.compile(
    r"怎么走|怎么去|如何走|如何去|哪条路|哪边有|有没有|哪里|在哪里|在哪儿|去哪儿|"
    r"多远|多久|多少|什么路线|路况|听过|看过|谁唱|谁演|什么时候|好听吗|好看吗|"
    r"简介|评分|片长|歌词|试听|预告片|片段|推荐|找一下|搜索|查找|上[一首集]|下[一首集]|"
    r"然后|接着|继续|暂停|取消|关闭|(?:别|不要)(?:播|导|开|放|看)"
)
UNRESOLVED_DESTINATION = re.compile(
    r"^(?:[这那哪](?:个|里|儿|边|地方)|附近|最近|随便)|"
    r"^(?:我(?:的)?|你(?:的)?|咱们(?:的)?)?(?:家|家里|公司|单位|办公室|学校|医院|银行|"
    r"农业银行|加油站|酒店|停车场|火车站|车站|机场|县政府|工业园区|饭店|超市|小区)$"
)
UNRESOLVED_TITLE = re.compile(r"^(?:[这那哪](?:首|个|部|集)|刚才|刚刚|上一|下一)|^.{0,2}(?:歌曲|音乐|电影|电视剧|动画片)$")


def normalized(text):
    return "".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def action_text(text, facts):
    """Keep lexical action cues separate from the titles and addresses containing them."""
    values = sorted({normalized(value) for _, slot, value in facts if slot in ENTITY_SLOTS},
                    key=lambda value: (-len(value), value))
    for value in values:
        if value:
            text = text.replace(value, "_")
    return text


def project(domain, utterance):
    text = utterance["manual_transcript"].strip()
    native = utterance["semantic"]
    if not text or NOISY.search(text) or not native or any(len(f) != 3 or f[0] != "inform" for f in native):
        return None
    facts = {(slot, normalized(value)) for _, slot, value in native}
    operations = {value for slot, value in facts if slot == "操作"}
    if len(operations) != 1:
        return None
    operation = next(iter(operations))
    spoken = normalized(text)
    body = action_text(spoken, native)
    if operation not in body or OTHER_GOAL.search(body):
        return None

    if domain == "map":
        destinations = {value for slot, value in facts if slot == "终点名称"}
        if len(destinations) != 1 or any(slot in {"请求类型", "poi名称", "poi目标"} for slot, _ in facts):
            return None
        destination = next(iter(destinations))
        named_place = destination and destination in spoken and not UNRESOLVED_DESTINATION.search(destination)
        navigation = operation in {"导航", "导"} or (
            operation in {"开", "打开", "设置"} and ("对象", "导航") in facts and "导航" in body
        )
        if named_place and navigation and not re.search("附近|最近|随便", body):
            return "route"
        return None

    titles = {value for slot, value in facts if slot in TITLE_SLOTS[domain]}
    if len(titles) != 1 or operation not in PLAY_OPERATIONS[domain]:
        return None
    title = next(iter(titles))
    if len(title) < 2 or title not in spoken or UNRESOLVED_TITLE.search(title):
        return None
    if domain == "video" and (title in {"刷牙", "手指运动"} or re.search("全集|负[一二三四五六七八九0-9]", body)):
        return None
    if operation in {"来", "点"} and not re.search("(?:来|点)(?:一?[首曲个]|一[个曲首])", body):
        return None
    if any(value not in {"一首", "一曲", "一个", "一部"} for slot, value in facts
           if slot in {"歌曲数量", "影视数量"}):
        return None
    return "media.catalog_playback"


def holdout_keys(dialogs, blocked):
    for dialog in dialogs:
        blocked.add(("family", dialog["dlg_id"]))
        for utterance in dialog["utterances"]:
            blocked.add(("wav", utterance["wav_id"]))
            text = normalized(utterance.get("manual_transcript") or utterance.get("asr_1best", ""))
            if text:
                blocked.add(("text", text))


def read_metadata(train, test):
    """Holdout annotations contribute only exclusion identities and audio hashes."""
    blocked, training = set(), {}
    expected = {f"{TEST_ROOT}/{domain}/test.json" for domain in DOMAINS}
    with tarfile.open(test, "r|*") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./")
            if name in expected:
                holdout_keys(json.load(archive.extractfile(entry)), blocked)
                expected.remove(name)
            elif entry.isfile() and name.endswith(".wav"):
                blocked.add(("sha", hashlib.sha256(archive.extractfile(entry).read()).hexdigest()))
    if expected:
        raise ValueError(f"Missing official CATSLU TEST metadata: {sorted(expected)}")

    domains = {"map", *PLAY_OPERATIONS}
    expected_dev = {f"{TRAIN_ROOT}/{domain}/development.json" for domain in DOMAINS}
    expected_train = {f"{TRAIN_ROOT}/{domain}/train.json" for domain in domains}
    published_examples = {f"{TRAIN_ROOT}/{domain}/test_unlabelled.json" for domain in DOMAINS}
    with tarfile.open(train, "r|*") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./")
            if name in expected_dev or name in published_examples:
                holdout_keys(json.load(archive.extractfile(entry)), blocked)
                expected_dev.discard(name)
            elif name in expected_train:
                training[name.rsplit("/", 1)[0]] = json.load(archive.extractfile(entry))
                expected_train.remove(name)
    if expected_train or expected_dev:
        raise ValueError(f"Missing official CATSLU TRAIN/DEV metadata: {sorted(expected_train | expected_dev)}")
    return training, blocked


def wav_hashes(train, candidates, blocked):
    needed = set(candidates)
    hashes = {}
    with tarfile.open(train, "r|*") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./")
            if not entry.isfile() or not name.endswith(".wav"):
                continue
            reserved = ("wav", Path(name).stem) in blocked
            if name not in needed and not reserved:
                continue
            audio = archive.extractfile(entry).read()
            sha = hashlib.sha256(audio).hexdigest()
            if reserved:
                blocked.add(("sha", sha))
                continue
            with wave.open(io.BytesIO(audio), "rb") as clip:
                frames = clip.getnframes()
                if frames < 1 or clip.getframerate() < 1 or len(clip.readframes(frames)) != (
                    frames * clip.getsampwidth() * clip.getnchannels()
                ):
                    raise ValueError(f"Invalid CATSLU TRAIN PCM payload: {name}")
            hashes[name] = sha
            needed.remove(name)
    if needed:
        raise ValueError(f"Missing CATSLU TRAIN WAV: {sorted(needed)[:3]}")
    return hashes


def train_rows(data: Path, cache: Path):
    """Yield verified TRAIN candidates for the outer sealed-TEST filter and quota."""
    spec = load(ROOT / "locks/sources.json")["cats"]
    test_url = load(ROOT / "locks/cats-test-v3.json")["url"]
    train = acquire(spec["url"], cache / "cats", spec["sha256"])
    test = acquire(test_url, cache / "cats-test-v3", TEST_ARCHIVE_SHA256)
    training, blocked = read_metadata(train, test)
    candidates = {}
    for folder, dialogs in sorted(training.items()):
        domain = folder.rsplit("/", 1)[1]
        for dialog in dialogs:
            utterance = dialog["utterances"][0]
            ident, family = utterance["wav_id"], dialog["dlg_id"]
            text = utterance["manual_transcript"].strip()
            keys = {("wav", ident), ("family", family), ("text", normalized(text))}
            if keys & blocked:
                continue
            policy = project(domain, utterance)
            if policy:
                member = f"{folder}/audios/{ident}.wav"
                if member in candidates:
                    raise ValueError(f"Duplicate CATSLU TRAIN member: {member}")
                candidates[member] = (keys, dict(
                    id=f"CATSLU:train:{ident}", source="CATSLU", source_id=ident, family=family,
                    split="train", language="zh", speaker=utterance.get("speaker_id", dialog.get("speaker_id")),
                    text=text, native=utterance["semantic"], policy=policy,
                    audio=dict(archive=spec["url"], archive_sha256=spec["sha256"], member=member),
                ))

    hashes = wav_hashes(train, candidates, blocked)
    for member, (keys, row) in sorted(candidates.items()):
        keys.add(("sha", hashes[member]))
        if not keys & blocked:
            row["audio"]["sha256"] = hashes[member]
            # state_data.template applies one slot projection to both CATSLU splits.
            blocked.update(keys)
            yield row
