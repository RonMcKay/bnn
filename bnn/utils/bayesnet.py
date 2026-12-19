import logging

import torch
import torch.nn.functional as F
from torch import nn, optim

from bnn.layers.core import BModule

from .general import KLLoss


def entropy(input, dim=1, eps=1e-16):
    input = input + eps
    entropy = (
        (input * input.log())
        .sum(dim)
        .div(torch.log(torch.tensor(input.shape[dim], dtype=torch.float32)))
        .neg()
    )
    return entropy


class BayesNetWrapper(BModule):
    def __init__(self, net: nn.Module):
        super().__init__()

        self.net = net

    def forward(self, *args, **kwargs):
        return self.net.forward(*args, **kwargs)


class BayesNetTrainer:
    def __init__(
        self,
        net: BModule,
        learning_rate: float = 1e-4,
        scheduling: bool = False,
        crit: KLLoss = KLLoss(),
        weight_decay: float = 0.0,
        task: str = "classification",
    ):
        super().__init__()
        self.log = logging.getLogger(__name__ + ".BayesNetTrainer")
        self.net = net
        self.lr = learning_rate
        possible_tasks = ["classification", "regression"]
        if task not in possible_tasks:
            self.log.error(
                "Expected task to be one of ["
                + ",".join(possible_tasks)
                + "], but received "
                + task
            )
            raise ValueError(
                "Expected task to be one of ["
                + ",".join(possible_tasks)
                + "], but received "
                + task
            )
        self.task = task

        self.crit = crit
        self._init_optimizer(weight_decay=weight_decay, scheduling=scheduling)

    def fit(self, x, y, batch_idx, total_batches, samples=1):
        self.net.train()
        self.optimizer.zero_grad()
        self.net.zero_kl_div()

        outputs = []
        for _ in range(samples):
            out = self.net(x)
            outputs.append(out)

        outputs = torch.stack(outputs)
        # Every forward pass in training mode adds its KL estimate to the
        # layers, so average them like the likelihood is averaged over samples.
        kl_total = self.net.get_kl_div() / samples

        loss = self.crit(
            outputs=outputs,
            target=y,
            kld=kl_total,
            batch_idx=batch_idx,
            total_batches=total_batches,
        )
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def predict(self, x, samples=10, return_on_cpu=True):
        with torch.no_grad():
            self.net.eval()

            outputs = []
            for _ in range(samples):
                out = self.net(x)
                if return_on_cpu:
                    outputs.append(out.data.cpu())
                else:
                    outputs.append(out)
            outputs = torch.stack(outputs)

            if self.task == "classification":
                outputs = F.softmax(outputs, 2)
                aleatoric_uncertainty = entropy(outputs, dim=2).mean(0)
                outputs = outputs.mean(0)
                uncertainty = entropy(outputs)
                epistemic_uncertainty = uncertainty - aleatoric_uncertainty
                return (
                    outputs,
                    aleatoric_uncertainty,
                    epistemic_uncertainty,
                )
            elif self.task == "regression":
                pred = outputs.mean(0)
                uncertainty = outputs.std(0)
                return pred, uncertainty

    def _init_optimizer(self, weight_decay, scheduling):
        self.optimizer = optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=weight_decay
        )

        if scheduling:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=100, gamma=0.1
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=100, gamma=1.0
            )
