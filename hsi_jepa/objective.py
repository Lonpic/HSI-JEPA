"""Explicit coefficients for the pointwise and source-GSD relation objectives."""
import math


def validate_sbgr_multiplier(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError("SBGR correction multiplier must be a finite nonnegative number")
    return float(value)


def resolve_sbgr(condition):
    """Make the effective correction strength explicit before saving a run."""
    key = 'sbgr_correction_multiplier'
    if condition['gradient_method'] == 'sbgr':
        condition[key] = validate_sbgr_multiplier(condition.get(key, 1.0))
    elif key in condition:
        raise ValueError(f"{key} is only valid for SBGR")


def combine_losses(mse, relation, mse_weight, relation_weight):
    assert mse_weight in (0.0, 1.0)
    assert math.isfinite(relation_weight) and relation_weight >= 0
    if mse_weight == 0:
        # MSE is a diagnostic only: no path from this objective to the MSE node.
        return relation_weight * relation
    return mse + relation_weight * relation


def self_test():
    import torch
    from gsd_fast_probe import make_torch_kernels, gsd_relation_loss
    mse = torch.tensor(2.0, requires_grad=True)
    relation = torch.tensor(3.0, requires_grad=True)
    pure = combine_losses(mse, relation, 0, 1)
    gm, gr = torch.autograd.grad(pure, (mse, relation), allow_unused=True)
    assert gm is None and gr.item() == 1 and pure.item() == 3
    mixed = combine_losses(mse, relation, 1, .5)
    gm, gr = torch.autograd.grad(mixed, (mse, relation))
    assert gm.item() == 1 and gr.item() == .5 and mixed.item() == 3.5
    # Actual relation value/gradient and its constant-residual nullspace.
    kernels, _ = make_torch_kernels([2.5], 'cpu')
    ids = torch.arange(65).reshape(1, 65)
    x = torch.linspace(-1, 1, 65 * 8).reshape(1, 65, 8).requires_grad_()
    target = torch.zeros_like(x)
    point = torch.nn.functional.mse_loss(x, target)
    rel = gsd_relation_loss(x, target, ids, kernels[0])
    expected = torch.autograd.grad(rel, x, retain_graph=True)[0]
    actual = torch.autograd.grad(combine_losses(point, rel, 0, 1), x)[0]
    assert torch.equal(actual, expected) and actual.norm() > 0
    constant = torch.ones_like(x, requires_grad=True)
    rel0 = gsd_relation_loss(constant, target, ids, kernels[0])
    assert rel0.item() == 0 and torch.nn.functional.mse_loss(constant, target).item() == 1
    print('PASS: mixed coefficients, no MSE gradient in pure GSD, actual relation gradient, constant-residual nullspace')


if __name__ == '__main__':
    self_test()
