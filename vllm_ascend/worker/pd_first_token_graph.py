"""Identify graph-safe first decode rows backed by a completed Mooncake pull."""

import numpy as np


def pd_first_token_graph_rows(
    req_ids: list[str],
    query_lens: np.ndarray,
    computed: np.ndarray,
    prompt_lens: np.ndarray,
    ready_ids: set[str],
) -> np.ndarray | None:
    """Return a mask only when every row can use the one-token decode graph."""
    if not ready_ids or not np.all(query_lens == 1) or not np.all(computed > 0):
        return None
    ready = np.fromiter((rid in ready_ids for rid in req_ids), dtype=np.bool_, count=len(req_ids))
    first_token = ready & (computed == prompt_lens - 1)
    if not np.any(first_token) or not np.all((computed >= prompt_lens) | first_token):
        return None
    return first_token
