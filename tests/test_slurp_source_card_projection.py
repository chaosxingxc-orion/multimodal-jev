import hashlib
import json
from pathlib import Path

import pytest

from tools.reports.prepare_paired_card_evaluation import source_card_projection
from tools.reports.tpo_evaluation_blocks import card_input_identity, verify_card_inputs


def pin(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_slurp_projection_keeps_68_train_cards_but_exposes_only_native_60():
    root = Path(__file__).resolve().parents[1]
    bank = root / "configs/tasks/slurp/train-derived-68-cards-v1.json"
    menu = root / "configs/tasks/slurp/native-clean-60-menu.json"
    criteria = root / "configs/tasks/slurp/train-semantic-criteria-v1.json"
    bank_data = json.loads(bank.read_bytes())
    menu_data = json.loads(menu.read_bytes())

    assert len(bank_data["label_order"]) == 68
    assert len(menu_data) == 60
    projection = source_card_projection(
        {
            "bank": pin(bank),
            "menu": pin(menu),
            "criteria": pin(criteria),
        },
        bank_data["label_order"],
    )

    assert list(projection) == menu_data
    assert len(projection) == 60
    for label, text in projection.items():
        assert text.startswith("Membership: ")
        excluded_peers = set(bank_data["cards"][label]["active_peers"]) - set(menu_data)
        assert all("Distinguish from " + peer.replace("_", " ") + ":" not in text
                   for peer in excluded_peers)
        assert all("Distinguish from " + peer.replace("_", " ") + ":" in text
                   for peer in bank_data["cards"][label]["active_peers"] if peer in menu_data)


def test_withheld_peer_removed_even_from_text_and_wrong_cache_rejected(tmp_path):
    def bind(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return pin(path)

    criteria = bind("criteria.json", {"a": {}, "b": {}, "c": {}})
    bank = bind("bank.json", {
        "schema": "jev-slurp-membership-boundaries-v1", "label_order": ["a", "b", "c"],
        "criteria_sha256": criteria["sha256"], "cards": {
            "a": {"membership": "Alpha.", "active_peers": ["b", "c"]},
            "b": {"membership": "Beta.", "active_peers": []},
            "c": {"membership": "Gamma.", "active_peers": []},
        },
    })
    pins = {"bank": bank, "menu": bind("menu.json", ["c", "a"]), "criteria": criteria}
    cards = source_card_projection(pins, ["a","b","c"])
    assert list(cards) == ["c", "a"]
    assert cards["a"] == "Membership: Alpha. Distinguish from c: Gamma."
    spec = {"single_card": {"cards": bank}}
    endpoint = {"use_source_cards": True, "source_card_text": cards}
    cache = card_input_identity(spec, endpoint)
    verify_card_inputs(cache, spec, endpoint)
    for wrong in ({"use_source_cards": True}, dict(endpoint, source_card_text=dict(cards, a="Alpha."))):
        with pytest.raises(ValueError, match="binding"):
            verify_card_inputs(cache, spec, wrong)


def test_confusion_refresh_preserves_original_business_view_and_text_augmentation():
    from multimodal_jev.card_label_overlay import apply_labels, contrast_query, label_suffix
    import random
    original = 'Membership. Example: existing demonstration.'
    rule = dict(text='Membership.'+label_suffix(['b','c'],['d']),confusable_labels=['b','c'],excludes=['d'])
    assert apply_labels(original,rule,'Membership.',active={'a','c'}) == original+' Confusable intents: c.'
    with pytest.raises(ValueError,match='outside confusion labels'):
        apply_labels(original,dict(rule,text='Changed.'+label_suffix(['b','c'],['d'])),'Membership.')
    examples = [dict(id=str(i),group=str(i),text='query '+str(i)) for i in range(5)]
    view = contrast_query(original,examples,['b','c'],rng=random.Random(1),shots=2,peer_count=1,excluded_groups=['2'])
    assert view.splitlines().count(original)==1 and view.count('Example: query')==2 and 'query 2' not in view
