"""Persistent source iterators with checkpointable random permutations."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Sampler


class StatefulRandomSampler(Sampler):
    """Match RandomSampler(replacement=False), retaining its current position.

    Each permutation uses a local generator seeded from the global CPU RNG,
    just like PyTorch RandomSampler. Dataset reads do not need to be replayed
    when restoring a checkpoint. Used with deterministic, single-worker data.
    """

    def __init__(self, data_source):
        self.size = len(data_source)
        self.order = None
        self.position = 0

    def __len__(self):
        return self.size

    def __iter__(self):
        if self.order is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)
            self.order = torch.randperm(self.size, generator=generator)
            self.position = 0
        while self.position < self.size:
            index = int(self.order[self.position])
            self.position += 1
            yield index
        self.order = None
        self.position = 0

    def state_dict(self):
        return {"size": self.size, "position": self.position,
                "order": None if self.order is None else self.order.clone()}

    def load_state_dict(self, state):
        position = int(state["position"])
        order = state["order"]
        if state["size"] != self.size or not 0 <= position <= self.size:
            raise ValueError("Sampler dataset size or position differs")
        if order is None:
            if position != 0:
                raise ValueError("Uninitialized sampler must have position zero")
        else:
            order = torch.as_tensor(order, dtype=torch.long, device="cpu").clone()
            if order.shape != (self.size,) or not torch.equal(order.sort().values, torch.arange(self.size)):
                raise ValueError("Invalid saved sampler permutation")
        self.order, self.position = order, position


class MixedDatasetLoader:
    """Keep each source iterator across epochs; restart only on exhaustion.

    This follows the root pretraining script's MixedBatchMultiLoader. Loaders
    already use the per-source batch size, so no extra batch truncation is needed.
    """

    def __init__(self, loaders: dict[str, DataLoader], steps: int):
        if not loaders or steps <= 0 or any(len(loader) == 0 for loader in loaders.values()):
            raise ValueError("Mixed loader requires nonempty sources and positive steps")
        self.loaders = loaders
        self.steps = int(steps)
        self._iters = {name: iter(loader) for name, loader in loaders.items()}

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batches = {}
            for name, loader in self.loaders.items():
                try:
                    batches[name] = next(self._iters[name])
                except StopIteration:
                    self._iters[name] = iter(loader)
                    batches[name] = next(self._iters[name])
            yield batches

    def state_dict(self):
        return {"policy": "persistent_v1", "steps": self.steps,
                "sources": {name: loader.sampler.state_dict() for name, loader in self.loaders.items()}}

    def load_state_dict(self, state):
        if (state["policy"] != "persistent_v1" or state["steps"] != self.steps
                or list(state["sources"]) != list(self.loaders)):
            raise ValueError("Saved mixed-loader policy, steps or sources differ")
        rng = torch.get_rng_state()
        try:
            for name, loader in self.loaders.items():
                if loader.num_workers != 0:
                    raise ValueError("Sampler resume requires num_workers=0")
                loader.sampler.load_state_dict(state["sources"][name])
                self._iters[name] = iter(loader)
        finally:
            # Recreating iterator bookkeeping must not advance training's RNG.
            torch.set_rng_state(rng)
