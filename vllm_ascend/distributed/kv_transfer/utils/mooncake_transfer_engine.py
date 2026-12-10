import os
import threading


def resolve_mooncake_protocol(ascend_config: object | None = None) -> str:
    env_proto = os.getenv("MOONCAKE_PROTOCOL")
    if env_proto is not None and env_proto.strip():
        return env_proto.strip().lower()
    if ascend_config is None:
        try:
            from vllm_ascend.ascend_config import get_ascend_config

            ascend_config = get_ascend_config()
        except Exception:
            ascend_config = None
    cfg_proto = (
        (getattr(ascend_config, "mooncake_protocol", "") or "").strip().lower()
        if ascend_config is not None
        else ""
    )
    return cfg_proto or "rdma"


class GlobalTE:
    def __init__(self):
        self.transfer_engine = None
        self.is_register_buffer: bool = False
        self.transfer_engine_lock = threading.Lock()
        self.register_buffer_lock = threading.Lock()

    def get_transfer_engine(self, hostname: str, device_name: str | None):
        if self.transfer_engine is None:
            with self.transfer_engine_lock:
                # Double-Checked Locking
                if self.transfer_engine is None:
                    try:
                        from mooncake.engine import TransferEngine  # type: ignore
                    except ImportError as e:
                        raise ImportError(
                            "Please install mooncake by following the instructions at "
                            "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                            "to run vLLM with MooncakeConnector."
                        ) from e
                    self.transfer_engine = TransferEngine()
                    cfg = None
                    try:
                        from vllm_ascend.ascend_config import get_ascend_config

                        cfg = get_ascend_config()
                    except Exception:
                        cfg = None

                    protocol = resolve_mooncake_protocol(cfg)

                    env_dev = os.getenv("MOONCAKE_DEVICE_NAME")
                    cfg_dev = (getattr(cfg, "mooncake_device_name", "") or "") if cfg is not None else ""
                    if env_dev is not None:
                        dev_filter = env_dev
                    elif cfg_dev:
                        dev_filter = cfg_dev
                    elif protocol in ("ascend", "tcp"):
                        dev_filter = device_name if device_name is not None else ""
                    else:
                        # Preserve parent RDMA NIC filter default ("mlx5_bond_0");
                        # PP>1 workers pass str(torch.npu.current_device()) as device_name.
                        dev_filter = "mlx5_bond_0"
                    if protocol == "ascend":
                        import torch

                        cur_dev = torch.npu.current_device()
                        torch.npu.set_device(cur_dev)
                        _ = torch.empty(1, device=f"npu:{cur_dev}")
                    ret_value = self.transfer_engine.initialize(hostname, "P2PHANDSHAKE", protocol, dev_filter)
                    if ret_value != 0:
                        raise RuntimeError(
                            f"TransferEngine initialization failed with ret_value: {ret_value} "
                            f"(protocol={protocol!r}, dev_filter={dev_filter!r})"
                        )
        return self.transfer_engine

    def register_buffer(self, ptrs: list[int], sizes: list[int]):
        with self.register_buffer_lock:
            assert self.transfer_engine is not None, "Transfer engine must be initialized"
            if self.is_register_buffer:
                return
            for ptr, size in zip(ptrs, sizes):
                ret_value = self.transfer_engine.register_memory(ptr, size)
                if ret_value != 0:
                    raise RuntimeError("Mooncake memory registration failed.")
            self.is_register_buffer = True


global_te = GlobalTE()
