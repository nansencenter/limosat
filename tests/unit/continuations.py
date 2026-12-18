"""Test helpers: composition over in-memory pair fields, through the production ``compose_batches``."""

from typing import Sequence

import numpy as np

from limosat.config import FieldConfig
from limosat.trajectory import (
    _SAME_VISIT_SECONDS, PairSpec, _choose, _Continuation, _Done, compose_batches, sample_edge,
)


def compose_in_memory(edges, images, field_config, trajectory_config, *, target_validity_factory=None,
                      seed_filter_factory=None, hold_seconds=None, carried=None, until=None):
    """Trajectory batches of ``compose_batches`` with each pair sampled in this process from its in-memory field;
    returns the carried state as ``compose_batches`` does. ``hold_seconds`` defaults to the longest pair (at least
    an hour)."""
    by_id = {edge.field.pair_id: edge for edge in edges}

    def submit(pair_id, identities, queries, target_step):
        return _Done(sample_edge(by_id[pair_id], identities, queries, field_config))

    def nodes(pair_id):
        field = by_id[pair_id].field
        return field.source_xy_m[field.available]

    specs = [PairSpec(edge.field.pair_id, edge.field.source_image_id, edge.field.target_image_id,
                      edge.field.source_time_utc) for edge in edges]
    if hold_seconds is None:
        times = {image.image_id: image.time_utc for image in images}
        hold_seconds = max([_SAME_VISIT_SECONDS] + [
            (times[spec.target_image_id] - times[spec.source_image_id]).total_seconds() for spec in specs])
    return (yield from compose_batches(specs, images, trajectory_config, nodes=nodes, submit=submit,
                                       hold_seconds=hold_seconds, carried=carried, until=until,
                                       target_validity_factory=target_validity_factory,
                                       seed_filter_factory=seed_filter_factory))


def _supported_continuations(
    incoming: Sequence[tuple[int, int, object]],
    positions: Sequence[dict[str, np.ndarray]],
    identities: Sequence[str],
    field_config: FieldConfig,
    *,
    target_validity: object = None,
) -> dict[str, _Continuation]:
    """Best continuation per identity over in-memory incoming pair fields (``sample_edge`` at the source positions,
    endpoints outside ``target_validity`` dropped, then ``_choose``)."""
    identity_set = set(identities)
    samples = []
    for source_step, _target_step, edge in incoming:
        eligible = tuple(sorted(identity_set.intersection(positions[source_step])))
        if not eligible:
            continue
        queries = np.vstack([positions[source_step][identity] for identity in eligible])
        values = sample_edge(edge, eligible, queries, field_config)
        if target_validity is not None and values.identities:
            start = np.vstack([positions[source_step][identity] for identity in values.identities])
            keep = np.flatnonzero(np.asarray(target_validity(start + values.displacement_m), dtype=bool))
            values = type(values)(values.pair_id, tuple(values.identities[i] for i in keep),
                                  values.displacement_m[keep], values.selected_matches[keep],
                                  values.support_radius_m[keep], values.maximum_residual_m[keep])
        samples.append((source_step, edge.field.source_time_utc, values))
    return _choose(samples)
