"""One-step diagnostic optimizer only; full training is deferred to Week 2."""


def make_optimizer(model, config):
    import torch
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        (biases if name.endswith("bias") else weights).append(parameter)
    return torch.optim.SGD([
        {"params": weights, "weight_decay": config.optimizer["l2"]},
        {"params": biases, "weight_decay": 0.},
    ], lr=config.optimizer["learning_rate"], momentum=config.optimizer["momentum"])
