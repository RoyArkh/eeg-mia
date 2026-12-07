"""Checks for Deep4Net and the pretrained models (CBraMod, LaBraM). Run with: uv run pytest

No download: the pretrained models are built with random weights (pretrained=False), or
the cached "pretrained" model is replaced by a random one. The test that really loads the
weights from the Hugging Face Hub only runs with EEG_MIA_NETWORK_TESTS=1.
"""

import os

import pytest
import torch
import torch.nn as nn

import config
import models
from datasets import dementia, motor_imagery
from models import cbramod, labram
from models import pretrained as fm

MI = motor_imagery.CHANNELS                                         # 16 channels
DEMENTIA = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
            "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]                # 19 channels
NEW = ["Deep4Net", "CBraMod", "LaBraM"]


def build(name, channels, n_times=800, sampling_rate=200, **options):
    if name in ("CBraMod", "LaBraM"):
        options.setdefault("pretrained", False)
    return models.build_model(name, len(channels), n_times, sampling_rate, 0.2,
                              channel_names=channels, **options)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("channels", [MI, DEMENTIA])
def test_new_models_give_one_logit_per_window(name, channels):
    model = build(name, channels).eval()
    x = torch.randn(3, len(channels), 800) * 20
    assert models.forward_logits(model, x).shape == (3,)


@pytest.mark.parametrize("name", ["CBraMod", "LaBraM"])
def test_pretrained_models_need_200_hz_and_whole_seconds(name):
    with pytest.raises(ValueError, match="200 Hz"):
        build(name, MI, n_times=275, sampling_rate=110)
    with pytest.raises(ValueError, match="whole seconds"):
        build(name, MI, n_times=900)


def test_labram_needs_channel_names():
    with pytest.raises(ValueError, match="channel names"):
        models.build_model("LaBraM", 16, 800, 200, 0.2, pretrained=False)


def test_input_is_divided_by_100():
    class Echo(nn.Module):
        def forward(self, x, ch_names=None):
            self.names = ch_names
            return x

    echo = Echo()
    wrapped = fm.ScaledInput(echo, channel_names=["C3", "C4"])
    assert torch.allclose(wrapped(torch.full((1, 2, 4), 50.0)), torch.full((1, 2, 4), 0.5))
    assert echo.names == ["C3", "C4"]


def test_training_settings():
    assert models.training_settings("EEGNet") == {
        "optimizer": "adam", "learning_rate": config.LEARNING_RATE, "weight_decay": config.WEIGHT_DECAY,
        "batch_size": config.BATCH_SIZE, "dropout": config.DROPOUT}
    for name in ["CBraMod", "LaBraM"]:
        settings = models.training_settings(name)
        assert settings["optimizer"] == "adamw" and settings["learning_rate"] == 1e-4
        assert settings["batch_size"] == 64
        assert models.input_units(name) == "microvolts"
    assert models.input_units("Deep4Net") == "normalized"


@pytest.mark.parametrize("module, name", [(cbramod, "CBraMod"), (labram, "LaBraM")])
def test_fine_tuning_copies_the_encoder_and_draws_a_new_head(monkeypatch, module, name):
    """Every build copies the (cached) pretrained weights, except the head, which is new."""
    torch.manual_seed(123)
    cached = build(name, MI).model           # stands in for the downloaded pretrained model
    monkeypatch.setattr(module, "load_pretrained", lambda *args: cached)
    torch.manual_seed(1)
    first = build(name, MI, pretrained=True).model
    torch.manual_seed(2)
    second = build(name, MI, pretrained=True).model
    for key, value in cached.state_dict().items():
        if key.startswith("final_layer"):
            assert not torch.equal(first.state_dict()[key], second.state_dict()[key]), key
        else:
            assert torch.equal(first.state_dict()[key], value), key
            assert torch.equal(second.state_dict()[key], value), key
    assert first is not cached


@pytest.mark.skipif(os.environ.get("EEG_MIA_NETWORK_TESTS") != "1",
                    reason="downloads weights; set EEG_MIA_NETWORK_TESTS=1 to run")
@pytest.mark.parametrize("name", ["CBraMod", "LaBraM"])
def test_pretrained_weights_load(name):
    model = build(name, MI, pretrained=True).eval()
    assert models.forward_logits(model, torch.randn(2, 16, 800) * 20).shape == (2,)
    assert dementia.SAMPLING_RATE == fm.SAMPLING_RATE == motor_imagery.SAMPLING_RATE
