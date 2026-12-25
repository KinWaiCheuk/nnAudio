"""Check replica gradients and optimizer state against a full-batch reference."""

import copy
from contextlib import nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DataParallel, DistributedDataParallel

from nnAudio.features import CQT2010v2, MelSpectrogram, STFT, iSTFT


FFT = dict(n_fft=64, hop_length=15, sr=8000, verbose=False)
MODELS = [
    (STFT, dict(FFT, trainable=True)),
    (iSTFT, dict(FFT, trainable_kernels=True, trainable_window=True)),
    (MelSpectrogram, dict(FFT, n_mels=12, trainable_mel=True, trainable_STFT=True)),
    (CQT2010v2, dict(sr=8000, fmin=250, n_bins=24, hop_length=31, trainable=True, verbose=False)),
]


def _compare(actual, expected):
    assert actual.device == expected.device and actual.shape == expected.shape
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=1e-9, rtol=1e-6)


def _train(device, cls, options, ids=None):
    """Exercise two SGD updates, each accumulated over two uneven batches."""
    ddp = ids is None
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    reference = cls(**options).to(device).double()
    replica = copy.deepcopy(reference).to(device)
    if ddp:
        # Check that rank zero supplies the initial state even if ranks differ.
        if rank:
            with torch.no_grad():
                next(replica.parameters()).add_(0.25)
        model = DistributedDataParallel(replica, device_ids=[device.index] if device.type == "cuda" else None)
    else:
        model = DataParallel(replica, device_ids=ids, output_device=device.index)

    opts = [torch.optim.SGD(m.parameters(), lr=1e-4, momentum=0.9) for m in (reference, model)]
    pairs = list(zip(reference.parameters(), replica.parameters()))
    assert pairs
    for ref, param in pairs:
        _compare(param, ref)
    # Every rank builds the same complete input, then takes its own disjoint shard.
    generator = torch.Generator().manual_seed(171)
    kwargs = {"onesided": True} if cls is iSTFT else {}
    for step in range(2):
        for opt in opts:
            opt.zero_grad()
        for micro in range(2):
            batch = 5 if micro == 0 else 3
            length = 1024 + step * 31 + micro
            sample = torch.randn(batch, length, dtype=torch.double, generator=generator).to(device)
            if cls is iSTFT:
                sample = STFT(**FFT).to(device).double()(sample)
            full = sample.detach().requires_grad_()
            shard = slice(batch * rank // world, batch * (rank + 1) // world)
            local = sample[shard].detach().clone().requires_grad_()
            expected = reference(full, **kwargs)
            (expected.square().mean() / 2).backward()

            with model.no_sync() if ddp and micro == 0 else nullcontext():
                actual = model(local, **kwargs)
                _compare(actual, expected[shard])
                # DDP averages parameter gradients across ranks. Weight each
                # uneven shard by its actual number of elements.
                (actual.square().sum() * (world / (2 * expected.numel()))).backward()
            _compare(local.grad / world, full.grad[shard])
            if world > 1 and micro == 0:
                assert any(not torch.allclose(param.grad, ref.grad) for ref, param in pairs)

        for ref, param in pairs:
            _compare(param.grad, ref.grad)
            assert param.grad.abs().max() > 0
        for opt in opts:
            opt.step()
        for ref, param in pairs:
            _compare(param, ref)
            _compare(opts[1].state[param]["momentum_buffer"], opts[0].state[ref]["momentum_buffer"])


@pytest.mark.cuda_only
@pytest.mark.parametrize("cls,options", MODELS, ids=[cls.__name__ for cls, _ in MODELS])
def test_two_gpu_data_parallel_training(device, cls, options):
    if torch.cuda.device_count() < 2:
        pytest.skip("DataParallel scatter and gradient reduction need two GPUs")
    _train(device, cls, options, ids=[device.index, (device.index + 1) % torch.cuda.device_count()])


def _ddp_worker(rank, devices, rendezvous):
    # Spawn clean interpreters. Forking after the parent's CUDA setup is unsafe.
    device = devices[rank]
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo", init_method=rendezvous,
        rank=rank, world_size=len(devices), timeout=timedelta(seconds=90),
    )
    try:
        for cls, options in MODELS:
            try:
                _train(device, cls, options)
            except Exception as error:
                raise AssertionError(f"{cls.__name__} failed on DDP rank {rank} ({device})") from error
    finally:
        dist.destroy_process_group()


def _run_ddp(devices, tmp_path):
    if not dist.is_available():
        pytest.skip("torch.distributed is unavailable")
    if devices[0].type == "cuda" and not dist.is_nccl_available():
        pytest.skip("CUDA distributed training requires NCCL")
    if devices[0].type == "cpu" and not dist.is_gloo_available():
        pytest.skip("CPU distributed training requires Gloo")
    rendezvous = (tmp_path / "ddp-init").as_uri()
    torch.multiprocessing.spawn(_ddp_worker, args=(devices, rendezvous), nprocs=len(devices))


@pytest.mark.cuda_only
def test_single_gpu_ddp_training(device, tmp_path):
    _run_ddp([device], tmp_path)


def test_two_rank_ddp_gradient_reduction(device, tmp_path):
    # Gloo exercises the two-rank math even in CPU CI. NCCL always gets a
    # separate physical device per rank, never two ranks sharing one GPU.
    if device.type == "cuda":
        if torch.cuda.device_count() < 2:
            pytest.skip("Two-rank NCCL reduction needs two GPUs")
        peer = torch.device("cuda", (device.index + 1) % torch.cuda.device_count())
    else:
        peer = device
    _run_ddp([device, peer], tmp_path)
