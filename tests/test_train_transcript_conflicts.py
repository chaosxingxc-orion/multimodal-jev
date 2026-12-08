from tools.reports.audit_train_transcript_conflicts import normalized_key


def test_normalized_key_ignores_case_punctuation_and_nfkc_width():
    assert normalized_key("ＳＴＯＰ!") == normalized_key("stop") == "stop"
    assert normalized_key("Shut-up…") == normalized_key("shut up") == "shut up"


def test_normalized_key_preserves_word_order_and_word_identity():
    assert normalized_key("cancel calendar") != normalized_key("calendar cancel")
    assert normalized_key("stop music") != normalized_key("stop")
