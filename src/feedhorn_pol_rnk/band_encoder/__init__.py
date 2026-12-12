"""Versioned band-polarization feature encoding with sentinel isolation and scale stability."""

from .contracts import BandProfile, BandProfileRegistry, EncodedFeedVector, EncoderScaleState, FEATURE_NAMES
from .service import (
    BandEncoderService,
    compress_extreme_scalar,
    extract_raw_features,
    is_missing_or_sentinel,
    load_band_registry,
)

__all__ = [
    "BandEncoderService", "BandProfile", "BandProfileRegistry", "EncodedFeedVector",
    "EncoderScaleState", "FEATURE_NAMES", "compress_extreme_scalar",
    "extract_raw_features", "is_missing_or_sentinel", "load_band_registry",
]
