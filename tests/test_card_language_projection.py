from types import SimpleNamespace

import pytest
import torch
from multimodal_jev.card_language_projection import dense_language


def test_candidate_restores_reference_on_failure_and_does_not_touch_audio():
    layer = torch.nn.Linear(8, 6, dtype=torch.bfloat16)
    audio = torch.nn.Linear(8, 6, dtype=torch.bfloat16)
    original = layer.forward
    layer.forward = original
    model = SimpleNamespace(training=False, backbone=SimpleNamespace(language_model=layer, audio_tower=audio))
    with torch.inference_mode(), pytest.raises(RuntimeError):
        with dense_language(model):
            assert layer.forward is not original and 'forward' not in vars(audio)
            x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
            assert torch.equal(layer(x), (x @ layer.weight.T) + layer.bias)
            raise RuntimeError
    assert layer.forward is original
