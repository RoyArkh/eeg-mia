"""Target models. Each file in this folder builds one model.

Every model file has a function

    build(n_channels, n_times, sampling_rate, dropout) -> torch.nn.Module

that returns a network mapping [batch, channels, time] to one logit per window (binary
task, trained with binary cross-entropy). The settings of the first seven are those of
Cobilean et al. (2025) (github.com/CobV/MIA_BCI) that took effect in mia_bci/exp1_models.py.

A model file may also have (all optional):
- `channel_names=None` as a keyword of build(): it then gets the dataset's channel names;
- SAMPLING_RATE: the only rate it accepts (the pretrained models: 200 Hz);
- INPUT_UNITS: "microvolts" if it wants windows in microvolts instead of normalized units;
- TRAINING: training settings that replace config.py's for this model (optimizer,
  learning_rate, weight_decay, batch_size, dropout), e.g. for fine-tuning.

To add a model, write models/<name>.py with a build() function and add it to MODELS below.
"""

import inspect

import config
from models import (cbramod, conv1d, deep4net, eeg_inception, eegnet, eegnet2tl, labram, shallow_convnet,
                    test_network, tidnet)

MODELS = {
    # the six CNNs of Cobilean et al. Experiment 1 and the HEALTHINF paper
    "EEGNet": eegnet,
    "ShallowConvNet": shallow_convnet,
    "Conv1DModel": conv1d,
    "EEGNet2TL": eegnet2tl,
    "TIDNet": tidnet,
    "EEGInception": eeg_inception,
    # the size-controllable CNN of Cobilean et al. Experiment 4
    "TestNetwork": test_network,
    # added in December 2026: a deeper CNN and two pretrained foundation models (fine-tuned)
    "Deep4Net": deep4net,
    "CBraMod": cbramod,
    "LaBraM": labram,
}


def build_model(name, n_channels, n_times, sampling_rate, dropout, channel_names=None, **options):
    """Build model `name`. `options` go to its build() function (e.g. TestNetwork's size)."""
    module = get_module(name)
    if "channel_names" in inspect.signature(module.build).parameters:
        options["channel_names"] = channel_names
    return module.build(n_channels, n_times, sampling_rate, dropout, **options)


def get_module(name):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Available: {', '.join(MODELS)}")
    return MODELS[name]


def training_settings(name):
    """Optimizer, learning rate, weight decay, batch size and dropout for model `name`."""
    defaults = {"optimizer": config.OPTIMIZER, "learning_rate": config.LEARNING_RATE,
                "weight_decay": config.WEIGHT_DECAY, "batch_size": config.BATCH_SIZE,
                "dropout": config.DROPOUT}
    return {**defaults, **getattr(get_module(name), "TRAINING", {})}


def input_units(name):
    """"normalized" (the default) or "microvolts": the units of the windows the model takes."""
    return getattr(get_module(name), "INPUT_UNITS", "normalized")


def resolve_names(names):
    """Check model names from the command line. "all" means every model."""
    if "all" in names:
        return list(MODELS)
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Available: {', '.join(MODELS)}, all")
    return list(names)


def forward_logits(model, x):
    """One logit per window, shape [batch]. Fails if a model returns anything else."""
    return model(x).reshape(len(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
