"""Current Orbit Wars training feature schema.

This mirrors the active 59-feature model schema from `C:/git/orbit-wars`.
Keeping it in the Torch-engine repo gives the port a stable contract before
we move candidate generation and model scoring onto batched tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

FEATURES: tuple[str, ...] = (
    "source_ships",
    "target_ships",
    "target_production",
    "distance",
    "target_owner",
    "ships_sent",
    "ships_sent_ratio",
    "ships_sent_diff",
    "estimated_travel_time",
    "value_before_action",
    "incoming_enemy_ships_pre_target",
    "incoming_enemy_ships_post_target",
    "incoming_friendly_ships_pre_target",
    "incoming_friendly_ships_post_target",
    "incoming_enemy_ships_to_source",
    "incoming_friendly_ships_to_source",
    "source_production",
    "total_owned_planets",
    "total_enemy_planets",
    "total_neutral_planets",
    "player_ships_ratio",
    "player_production_ratio",
    "dist_to_friendly_centroid",
    "dist_to_enemy_centroid",
    "dist_to_nearest_friendly_static",
    "dist_to_nearest_friendly_orbiting",
    "dist_to_nearest_enemy_static",
    "dist_to_nearest_enemy_orbiting",
    "enemy_ships_within_20",
    "friendly_ships_within_20",
    "enemy_ships_within_40",
    "friendly_ships_within_40",
    "target_dist_to_friendly_centroid",
    "target_dist_to_enemy_centroid",
    "target_dist_to_nearest_friendly_static",
    "target_dist_to_nearest_friendly_orbiting",
    "target_dist_to_nearest_enemy_static",
    "target_dist_to_nearest_enemy_orbiting",
    "target_enemy_ships_within_20",
    "target_friendly_ships_within_20",
    "target_enemy_ships_within_40",
    "target_friendly_ships_within_40",
    "remaining_neutral_static",
    "remaining_neutral_orbiting",
    "top_1_enemy_static_off",
    "top_2_enemy_static_off",
    "top_3_enemy_static_off",
    "top_1_enemy_orbit_off",
    "top_2_enemy_orbit_off",
    "top_3_enemy_orbit_off",
    "top_1_friend_static_def",
    "top_2_friend_static_def",
    "top_3_friend_static_def",
    "top_1_friend_orbit_def",
    "top_2_friend_orbit_def",
    "top_3_friend_orbit_def",
    "top_1_neutral_static_eff",
    "top_1_neutral_orbit_eff",
    "progress",
    "target_is_orbiting",
    "source_is_orbiting",
    "target_steps_until_closest_friendly_centroid",
    "target_closest_distance_to_friendly_centroid",
    "target_current_minus_closest_friendly_centroid_distance",
    "target_orbit_phase_to_friendly_centroid",
    "target_steps_until_closest_enemy_centroid",
    "target_closest_distance_to_enemy_centroid",
    "target_current_minus_closest_enemy_centroid_distance",
    "target_orbit_phase_to_enemy_centroid",
    "slate_active_candidate_count",
    "slate_positive_efficiency_count",
    "slate_candidate_efficiency",
    "slate_best_active_efficiency",
    "slate_efficiency_gap_to_best",
    "slate_efficiency_ratio_to_best",
    "slate_best_neutral_static_efficiency",
    "slate_best_neutral_orbit_efficiency",
    "slate_best_static_minus_orbit_efficiency",
    "slate_is_best_efficiency_candidate",
)

TARGET = "immediate_delta"


@dataclass(frozen=True)
class FeatureSchema:
    features: tuple[str, ...] = FEATURES
    target: str = TARGET

    @property
    def input_dim(self) -> int:
        return len(self.features)

    @property
    def index(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.features)}

    def validate_columns(self, columns: set[str]) -> None:
        missing = [name for name in self.features if name not in columns]
        if self.target not in columns:
            missing.append(self.target)
        if missing:
            raise ValueError(f"Missing schema column(s): {', '.join(missing)}")


CURRENT_SCHEMA = FeatureSchema()

__all__ = ["CURRENT_SCHEMA", "FEATURES", "TARGET", "FeatureSchema"]
