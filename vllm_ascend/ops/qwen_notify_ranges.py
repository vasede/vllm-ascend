def layer_ranges(index: int) -> tuple[str | None, str | None, str | None]:
    """Incoming projection, outgoing cross-layer block, and KV block for capture 71865."""

    def bridge(source):
        kind = "gate" if source % 4 == 3 else "out"
        return f"q35_l{source}_{kind}_to_l{source + 1}_in"

    incoming = None if index % 4 == 3 else (bridge(index - 1) if index else "q35_l0_norm_in")
    outgoing = bridge(index) if index < 63 and index % 4 != 2 else None
    cache = None
    if index % 4 == 3:
        cache = f"q35_l{index}_scatter" if index == 3 else f"q35_l{index}_scatter_flash"
    return incoming, outgoing, cache


def mark(name, *, begin):
    if name is not None:
        import torch

        if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
            if begin:
                torch.npu.super_kernel_scope_begin(name)
            else:
                torch.npu.super_kernel_scope_end(name)
