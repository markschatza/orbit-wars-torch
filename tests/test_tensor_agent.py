import torch
import pytest

from orbit_wars_torch import FEATURES, TorchEngineConfig, TorchOrbitWarsEnv, build_tensor_candidate_batch


pytest.importorskip("kaggle_environments")


def test_tensor_candidate_batch_schema_cpu():
    engine = TorchOrbitWarsEnv(TorchEngineConfig(num_envs=2, device=torch.device("cpu")))
    engine.reset([101, 102])
    player = torch.zeros((2,), dtype=torch.long)
    batch = build_tensor_candidate_batch(engine, player, targets_per_source=4)
    assert batch.features.shape[1] == len(FEATURES)
    assert batch.rows_per_env.shape == (2,)
    assert batch.env_index.shape[0] == batch.features.shape[0]
    engine.close()
