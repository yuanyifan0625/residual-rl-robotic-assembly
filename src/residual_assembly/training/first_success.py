"""An episode-local payment on the first confirmed insertion, for replay only."""


class FirstSuccess:
    def __init__(self, bonus, hold_steps, *, terminate=False):
        self.terminate = terminate
        self.bonus = bonus
        self.hold_steps = hold_steps
        self.confirmed = None
        self.streak = 0

    def __call__(self, row):
        # The rollout has already checked all six conditions after env.step.
        if row["step"] == 1:
            self.confirmed = None
            self.streak = 0
        self.streak = 0 if row["failed"] else self.streak + 1
        pay = self.streak == self.hold_steps and self.confirmed is None
        if pay:
            self.confirmed = row["step"]
            if self.terminate:
                row.update(terminated=True, truncated=False)
        row["first_success_bonus"] = self.bonus if pay else 0.
        row["training_reward"] = row["reward"] + row["first_success_bonus"]
        return row["training_reward"]

    def summarize(self, rows, metrics):
        # The independent task scorer reports the start of the streak, in seconds.
        start = metrics["first_stable_s"]
        expected = None if start is None else round(start * 20) + self.hold_steps - 1
        paid = sum(r["first_success_bonus"] for r in rows)
        if self.confirmed != expected or paid != (self.bonus if expected else 0.):
            raise ValueError("First payment disagrees with the task scorer")
        metrics.update(confirmation_step=expected, first_success_bonus=paid,
                       training_return=sum(r["training_reward"] for r in rows))
