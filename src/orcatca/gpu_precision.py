"""Check CUDA precision across the four detector objectives."""
from __future__ import annotations
import copy
import math
import torch
from .config import METHODS
from .model import AcousticNet
from .numerics import relative_l2
from .objective import loss_per_sample, score_probability

OBJECTIVES = ('natural_mixstyle', 'natural_subtype_mixstyle',
              'natural_coarse_mixstyle', 'natural_threeclass_mixstyle')


def check_precision(rt, shape, width, seeds=(6741, 6742), experiment=None):
    """Compare paired outputs and gradients against FP32 on the same GPU."""
    if rt.kind != 'cuda':
        raise ValueError('The CUDA numerical gate requires a CUDA runtime')
    settings = dict(label_smoothing=.02, subtype_weight=.5,
                    consistency_weight=.5, consistency_warmup=5)
    if experiment is not None:
        settings.update(experiment)
    cases = []
    for seed in seeds:
        with torch.random.fork_rng(devices=[rt.local]):
            torch.manual_seed(seed)
            base = AcousticNet(width, 0.0).float().eval()
            ref = copy.deepcopy(base).to(rt.device, memory_format=torch.contiguous_format)
            model = rt.prepare_model(copy.deepcopy(base))
            n = min(4, shape[0])
            x = torch.randn(n, *shape[1:])
            paired = torch.cat((x, x.flip(-1) * .9 + .1))
            subtype = torch.arange(n, device=rt.device) % 3
            target = (subtype == 2).long()
            for name in OBJECTIVES:
                recipe = METHODS[name]
                ref.zero_grad(set_to_none=True)
                model.zero_grad(set_to_none=True)
                with rt.precision_mode('fp32'):
                    expected = ref(paired.to(rt.device))
                    ref_loss = loss_per_sample(expected[:n], expected[n:], target, subtype,
                                               settings, recipe, 7)[0].mean()
                    ref_loss.backward()
                    rt.sync()
                with rt.autocast():
                    actual = model(rt.prepare_input(paired))
                loss = loss_per_sample(actual[:n], actual[n:], target, subtype,
                                       settings, recipe, 7)[0].mean()
                loss.backward()
                rt.sync()
                gref = torch.cat([p.grad.detach().reshape(-1) for p in ref.parameters()])
                got = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
                values = dict(logits_relative_l2=relative_l2(actual, expected),
                              gradients_relative_l2=relative_l2(got, gref),
                              loss_relative_error=abs(loss.item() - ref_loss.item()) / max(abs(ref_loss.item()), 1e-12),
                              logits_max_abs=(actual.float() - expected).abs().max().item(),
                              probability_max_abs=(score_probability(actual, recipe) - score_probability(expected, recipe)).abs().max().item())
                limits = dict(logits_relative_l2=.02, gradients_relative_l2=.03,
                              loss_relative_error=.01, logits_max_abs=.005 + .01 * expected.abs().max().item(),
                              probability_max_abs=.01)
                cases.append(dict(seed=seed, objective=name, measurements=values, limits=limits,
                                  passed=all(math.isfinite(v) and v <= limits[k] for k, v in values.items())))
            del model, ref, base
    return dict(status='passed' if all(c['passed'] for c in cases) else 'failed',
                precision=rt.cfg['precision'], memory_format=rt.cfg.get('memory_format', 'contiguous'),
                input_shape=list(shape), reference='CUDA IEEE FP32 contiguous', cases=cases,
                scope='Two-seed synthetic paired-view forward/backward gate; not full-training convergence equivalence')
