"""Offline research pipeline: analyze one MP4 interview with speech and vision research tools.

Every module that needs a heavy package imports it lazily, so the pure logic (smoothing, baselines,
fusion, replay edit lists) runs and is tested without them.
"""

UNCLEAR = "unclear"
