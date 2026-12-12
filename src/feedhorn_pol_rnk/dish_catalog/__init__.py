"""Radio array antenna catalog, window clipping, padding masking, and sharding."""

from .contracts import BatchPartitionPlan, FeedCandidate, FeedSlotAudit, ObservationTask, VALID_POL_MODES
from .service import (
    DishCatalogService,
    canonical_candidate_key,
    clip_candidates_to_window,
    mask_empty_and_padding_slots,
    partition_into_microbatches,
    partition_into_station_shards,
)

__all__ = [
    "BatchPartitionPlan", "DishCatalogService", "FeedCandidate", "FeedSlotAudit",
    "ObservationTask", "VALID_POL_MODES", "canonical_candidate_key",
    "clip_candidates_to_window", "mask_empty_and_padding_slots",
    "partition_into_microbatches", "partition_into_station_shards",
]
