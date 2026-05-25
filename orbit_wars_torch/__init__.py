"""GPU-native batched Orbit Wars environment for PyTorch.

Run B copies of the Kaggle Orbit Wars game in lockstep on a single CUDA
device. Plug in your own observation encoder and policy via the abstract
classes in `interfaces`; drive the whole thing with `GpuVectorEnv`.

Quick start:

    from orbit_wars_torch import (
        TorchEngineConfig,
        TorchOrbitWarsEnv,
        GpuVectorEnv,
    )
    from orbit_wars_torch.interfaces import (
        DecisionBatch,
        ObservationEncoder,
        Policy,
        PolicyOutput,
        Opponent,
    )

See `example/` for a reference MLP encoder + policy and a minimal PPO loop.
"""

from .engine import EMPTY_ID, EMPTY_OWNER, TorchEngineConfig, TorchOrbitWarsEnv
from .feature_schema import CURRENT_SCHEMA, FEATURES, TARGET, FeatureSchema
from .interfaces import (
    Move,
    Policy,
    Opponent,
    PolicyOutput,
    DecisionBatch,
    ObservationEncoder,
)
from .resnet_model import TabularResNet, TabularResNetPredictor, load_tabular_resnet_checkpoint
from .legacy_agent import LegacyResNetOpponent, build_legacy_candidate_batch
from .tensor_agent import (
    TensorActionBatch,
    TensorCandidateBatch,
    TensorFeatureCache,
    TensorResNetOpponent,
    build_tensor_candidate_batch,
    build_tensor_feature_cache,
    calibrate_noop_tensor_scores,
    select_tensor_action_rows,
    select_tensor_best_actions,
    select_tensor_best_rows,
)
from .vector_env import StepResult, GpuVectorEnv

__all__ = [
    "TorchEngineConfig",
    "TorchOrbitWarsEnv",
    "EMPTY_OWNER",
    "EMPTY_ID",
    "GpuVectorEnv",
    "StepResult",
    "DecisionBatch",
    "Move",
    "ObservationEncoder",
    "Opponent",
    "Policy",
    "PolicyOutput",
    "FEATURES",
    "TARGET",
    "CURRENT_SCHEMA",
    "FeatureSchema",
    "TabularResNet",
    "TabularResNetPredictor",
    "load_tabular_resnet_checkpoint",
    "LegacyResNetOpponent",
    "build_legacy_candidate_batch",
    "TensorActionBatch",
    "TensorCandidateBatch",
    "TensorFeatureCache",
    "TensorResNetOpponent",
    "build_tensor_candidate_batch",
    "build_tensor_feature_cache",
    "calibrate_noop_tensor_scores",
    "select_tensor_action_rows",
    "select_tensor_best_actions",
    "select_tensor_best_rows",
]
