import os
import threading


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
                    protocol = os.getenv("MOONCAKE_PROTOCOL", "").strip()
                    dev_filter = os.getenv("MOONCAKE_DEVICE_NAME")
                    if not protocol:
                        try:
                            from vllm_ascend.ascend_config import get_ascend_config
                            cfg = get_ascend_config()
                            protocol = (cfg.mooncake_protocol or "").strip()
                            if dev_filter is None and cfg.mooncake_device_name:
                                dev_filter = cfg.mooncake_device_name
                        except Exception:
                            pass
                    if not protocol:
                        protocol = "rdma"
                    if dev_filter is None:
                        dev_filter = "" if protocol in ("ascend", "tcp") else "mlx5_bond_0"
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
