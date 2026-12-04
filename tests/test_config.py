import copy
import pytest

from ppo.config import DEFAULT_CONFIG, validate_config


def test_default_config_is_valid():
    validate_config(copy.deepcopy(DEFAULT_CONFIG))


def test_config_accepts_evaluation_splits_but_rejects_bad_batch():
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["environment"]["split"] = "final"
    # A final split is technically evaluable by the factory; training CLI rejects it separately.
    validate_config(config)
    config["ppo"]["batch_size"] = 257
    with pytest.raises(ValueError): validate_config(config)
