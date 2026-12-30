"""Observe the first learning episode without changing rlkit's random draws or updates."""

from collections import defaultdict
from contextlib import ExitStack

import numpy as np


class TargetAudit:
    """Save the actual minibatches and target network calls for a paired prefix check."""

    def __init__(self):
        self.rows = defaultdict(list)

    def update(self, trainer, batch, *, observe_loss=False):
        def save(key, value):
            self.rows[key].append(value.detach().cpu().numpy().copy())

        def before(module, inputs):
            save("raw" if module is trainer.target_qf1 else "raw2", inputs[1])

        def after(module, inputs, result):
            name = "q1" if module is trainer.target_qf1 else "q2"
            save(name + "_action", inputs[1])
            save(name, result)

        def policy(module, inputs, result):
            save("policy", result)

        def online(module, inputs, result):
            # Q1 is called again during the Actor update. Capture the replay pass only.
            name = "online1" if module is trainer.qf1 else "online2"
            if name not in self.rows:
                save(name, result)
                result.register_hook(lambda grad: save(name + "_grad", grad))

        for key, value in batch.items():
            save(key, value)
        with ExitStack() as hooks:
            hooks.enter_context(trainer.target_policy.register_forward_hook(policy))
            for target in (trainer.target_qf1, trainer.target_qf2):
                hooks.enter_context(target.register_forward_pre_hook(before, prepend=True))
                hooks.enter_context(target.register_forward_hook(after))
            if observe_loss:
                for net in (trainer.qf1, trainer.qf2):
                    hooks.enter_context(net.register_forward_hook(online))
            trainer.train_from_torch(batch)

    def write(self, path):
        np.savez(path, **self.rows)
