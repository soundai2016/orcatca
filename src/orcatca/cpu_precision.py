"""A bounded numerical preflight for CPU layout and optional BF16 execution."""

import copy
import math
import torch
from .model import AcousticNet
from .numerics import relative_l2


def check_precision(rt, shape, width, seeds=(6741, 6742)):
    cases = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            ref = AcousticNet(width, 0.0).float().eval()
            model = rt.prepare_model(copy.deepcopy(ref))
            x = torch.randn(min(2, shape[0]), *shape[1:])
            y = torch.arange(len(x)) % 2
            expected = ref(x)
            ref_loss = torch.nn.functional.cross_entropy(expected[:, :2], y)
            ref_loss.backward()
            with rt.autocast():
                actual = model(rt.prepare_input(x))
            loss = torch.nn.functional.cross_entropy(actual[:, :2].float(), y)
            loss.backward()
            gref = torch.cat([p.grad.flatten() for p in ref.parameters()])
            got = torch.cat([p.grad.flatten() for p in model.parameters()])
            values = dict(
                logits_relative_l2=relative_l2(actual, expected),
                gradients_relative_l2=relative_l2(got, gref),
                loss_relative_error=abs(loss.item() - ref_loss.item()) / max(abs(ref_loss.item()), 1e-12),
                logits_max_abs=(actual.float() - expected).abs().max().item(),
            )
            limits = dict(
                logits_relative_l2=0.02,
                gradients_relative_l2=0.03,
                loss_relative_error=0.01,
                logits_max_abs=0.005 + 0.01 * expected.abs().max().item(),
            )
            cases.append(
                dict(
                    seed=seed,
                    measurements=values,
                    limits=limits,
                    passed=all(math.isfinite(v) and v <= limits[k] for k, v in values.items()),
                )
            )
    return dict(
        status='passed' if all(c['passed'] for c in cases) else 'failed',
        precision=rt.cfg['precision'],
        memory_format=rt.cfg.get('memory_format', 'contiguous'),
        reference='CPU FP32 contiguous',
        cases=cases,
        scope='Synthetic full-geometry forward/backward gate; not a guarantee of full-training accuracy or identical trajectories',
    )
