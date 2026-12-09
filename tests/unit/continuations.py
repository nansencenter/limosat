"""Test helper: the continuation composition would choose per identity over in-memory pair
fields (``sample_edge`` at the source positions, then ``_choose``)."""

from typing import Sequence

import numpy as np

from limosat.config import FieldConfig
from limosat.trajectory import _choose, _Continuation, sample_edge


def _supported_continuations(
    incoming: Sequence[tuple[int, int, object]],
    positions: Sequence[dict[str, np.ndarray]],
    identities: Sequence[str],
    field_config: FieldConfig,
    *,
    target_validity: object = None,
) -> dict[str, _Continuation]:
    """Best continuation per identity over in-memory incoming pair fields."""
    identity_set = set(identities)
    samples = []
    for source_step, _target_step, edge in incoming:
        eligible = tuple(sorted(identity_set.intersection(positions[source_step])))
        if not eligible:
            continue
        queries = np.vstack([positions[source_step][identity] for identity in eligible])
        samples.append((source_step, edge.field.source_time_utc,
                        sample_edge(edge, eligible, queries, field_config, target_validity), edge))
    return _choose(samples)
