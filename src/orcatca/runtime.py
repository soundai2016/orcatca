"""Explicit CPU, CUDA and Ascend execution with a recorded precision policy."""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import os
import random
import numpy as np
import torch
import torch.distributed as dist


def configure_cuda_precision(precision):
    """Set one PyTorch precision API family; never mix new and legacy flags."""
    if precision not in {'fp32', 'tf32', 'bf16'}:
        raise ValueError('Unsupported CUDA precision: ' + str(precision))
    mode = 'tf32' if precision == 'tf32' else 'ieee'
    if hasattr(torch.backends, 'fp32_precision'):
        torch.backends.fp32_precision = 'ieee'
        torch.backends.cuda.matmul.fp32_precision = mode
        torch.backends.cudnn.fp32_precision = 'ieee'
        torch.backends.cudnn.conv.fp32_precision = mode
        return dict(api='fp32_precision', matmul=mode, convolution=mode)
    torch.backends.cuda.matmul.allow_tf32 = mode == 'tf32'
    torch.backends.cudnn.allow_tf32 = mode == 'tf32'
    return dict(api='allow_tf32', matmul=mode, convolution=mode)


class Runtime:
    def __init__(self, cfg):
        from .devices import bind_runtime
        bind_runtime(cfg)
        self.cfg = cfg
        self.rank = int(os.getenv('RANK', '0'))
        self.world = int(os.getenv('WORLD_SIZE', '1'))
        self.local = int(os.getenv('LOCAL_RANK', '0'))
        self.kind = cfg['device']
        if self.kind not in {'cpu', 'cuda', 'npu'}:
            raise ValueError('Unsupported execution device: ' + str(self.kind))
        self.compute_precision = cfg['precision']
        self.cuda_precision = None
        self.backend = {'cpu': 'gloo', 'cuda': 'nccl', 'npu': 'hccl'}[self.kind]
        torch.set_num_threads(cfg['threads'])
        if self.kind in {'cpu', 'cuda'}:
            interop = cfg.get('interop_threads', 1)
            if torch.get_num_interop_threads() != interop:
                torch.set_num_interop_threads(interop)
        deterministic = cfg.get('deterministic', True)
        if self.kind == 'cuda':
            # cuBLAS reads this once when it creates its handle.
            if deterministic:
                os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
                if os.environ['CUBLAS_WORKSPACE_CONFIG'] not in {':4096:8', ':16:8'}:
                    raise ValueError('Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8')
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested but is unavailable; install a CUDA-enabled PyTorch build and check the host driver')
            if not 0 <= self.local < torch.cuda.device_count():
                raise RuntimeError('LOCAL_RANK exceeds the visible CUDA device count')
            torch.cuda.set_device(self.local)
            self.device = torch.device('cuda', self.local)
            if self.compute_precision == 'bf16' and not torch.cuda.is_bf16_supported():
                raise RuntimeError('The selected CUDA device does not support BF16')
            self.cuda_precision = configure_cuda_precision(self.compute_precision)
            torch.backends.cudnn.deterministic = deterministic
            torch.backends.cudnn.benchmark = cfg.get('cudnn_benchmark', False)
        elif self.kind == 'npu':
            from .ascend_policy import communication_policy, import_backend, configure_formats
            from .logging import event
            self.communication = communication_policy(cfg)
            event('hccl_timeout_policy', **self.communication)
            torch_npu, self.installation = import_backend()
            if not torch.npu.is_available():
                raise RuntimeError('Requested Ascend NPU is unavailable')
            if self.local >= torch.npu.device_count():
                raise RuntimeError('LOCAL_RANK exceeds visible NPU count')
            torch.npu.set_device(self.local)
            self.formats = configure_formats(torch, cfg)
            event('npu_format_policy', **self.formats)
            self.device = torch.device('npu', self.local)
            self.npu = torch_npu
        else:
            self.device = torch.device('cpu')
        torch.use_deterministic_algorithms(deterministic)
        if self.world > 1:
            dist.init_process_group(self.backend, timeout=timedelta(seconds=cfg['timeout_s']))

    def seed(self, seed):
        random.seed(seed)
        np.random.seed(seed % 2 ** 32)
        torch.manual_seed(seed)
        if self.kind == 'cuda':
            torch.cuda.manual_seed_all(seed)
        elif self.kind == 'npu':
            torch.npu.manual_seed_all(seed)

    def sync(self):
        if self.kind == 'cuda':
            torch.cuda.synchronize(self.device)
        elif self.kind == 'npu':
            torch.npu.synchronize()

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def autocast(self):
        if self.compute_precision in {'fp32', 'tf32'}:
            return nullcontext()
        return torch.autocast(device_type=self.kind, dtype=torch.bfloat16)

    @contextmanager
    def precision_mode(self, precision):
        """Temporarily compare a candidate against IEEE FP32 on the same device."""
        previous = self.compute_precision
        self.compute_precision = precision
        if self.kind == 'cuda':
            self.cuda_precision = configure_cuda_precision(precision)
        try:
            yield
        finally:
            self.compute_precision = previous
            if self.kind == 'cuda':
                self.cuda_precision = configure_cuda_precision(previous)

    def prepare_model(self, model):
        model = model.to(self.device)
        if self.kind in {'cpu', 'cuda'} and self.cfg.get('memory_format', 'contiguous') == 'channels_last':
            model = model.to(memory_format=torch.channels_last)
        return model

    def prepare_input(self, x):
        opts = dict(non_blocking=self.kind == 'cuda' and self.cfg.get('pin_memory', True))
        if self.kind in {'cpu', 'cuda'} and self.cfg.get('memory_format', 'contiguous') == 'channels_last':
            opts['memory_format'] = torch.channels_last
        return x.to(self.device, **opts)

    def sum(self, value):
        t = torch.tensor(value, device=self.device, dtype=torch.float32)
        if self.world > 1:
            dist.all_reduce(t)
        return t.cpu().tolist()

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def metadata(self):
        report = dict(torch=torch.__version__, torch_npu=getattr(getattr(self, 'npu', None), '__version__', None),
                      backend=self.backend, world=self.world, device=str(self.device), precision=self.cfg['precision'],
                      visible_npu=torch.npu.device_count() if self.kind == 'npu' else 0,
                      cann=os.getenv('ASCEND_HOME_PATH') if self.kind == 'npu' else None,
                      visible_setting=os.getenv('ASCEND_RT_VISIBLE_DEVICES') if self.kind == 'npu' else None,
                      communication={k: v for k, v in getattr(self, 'communication', {}).items() if k != 'overridden_environment'},
                      formats=getattr(self, 'formats', {}), threads=self.cfg['threads'],
                      interop_threads=self.cfg.get('interop_threads', 1),
                      memory_format=self.cfg.get('memory_format', 'contiguous'),
                      deterministic=self.cfg.get('deterministic', True))
        if self.kind == 'cuda':
            props = torch.cuda.get_device_properties(self.device)
            report['cuda'] = dict(version=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                                  device_name=props.name, capability=[props.major, props.minor],
                                  memory_bytes=props.total_memory, precision_policy=self.cuda_precision,
                                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                                  cublas_workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'))
        return report
