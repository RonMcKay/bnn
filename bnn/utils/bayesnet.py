import logging

import torch
from torch import nn, optim

from bnn.bayesian import kl_divergence

from .general import KLLoss


def entropy(input, dim=1, eps=1e-16):
    """Entropy of probabilities, normalized to [0, 1] by the entropy of the
    uniform distribution.

    Args:
        input (torch.Tensor): Probabilities that sum to 1 along `dim`.
        dim (int): The dimension of the classes. Defaults to 1.
        eps (float): Added to the probabilities to avoid `log(0)`.
    """
    input = input + eps
    entropy = (
        (input * input.log())
        .sum(dim)
        .div(torch.log(torch.tensor(input.shape[dim], dtype=torch.float32)))
        .neg()
    )
    return entropy


def classification_uncertainty(
    outputs: torch.Tensor, dim: int = -1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean prediction of several forward passes of a classifier, with its
    aleatoric and epistemic uncertainty.

    Args:
        outputs (torch.Tensor): The logits, with the forward passes stacked in the
            first dimension, for example of shape (samples, batch, classes).
        dim (int): The dimension of the classes in `outputs`. Defaults to -1, the
            last one.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The mean class
            probabilities, and their aleatoric and epistemic uncertainty without
            the dimension of the classes, each normalized to [0, 1]. The
            aleatoric uncertainty is the mean entropy of the passes, the
            epistemic one the entropy of the mean minus it.

    Raises:
        ValueError: If `dim` is the first dimension.
    """
    probabilities = outputs.softmax(dim)
    dim = dim % outputs.dim()
    if dim == 0:
        raise ValueError(
            "`dim` is the dimension of the classes, but the first dimension of "
            "`outputs` holds the forward passes."
        )
    aleatoric = entropy(probabilities, dim=dim).mean(0)
    probabilities = probabilities.mean(0)
    epistemic = entropy(probabilities, dim=dim - 1) - aleatoric
    return probabilities, aleatoric, epistemic


def regression_uncertainty(
    mean: torch.Tensor, variance: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean prediction of several forward passes of a regression model, with its
    aleatoric and epistemic uncertainty.

    Both uncertainties are variances, in squared units of the prediction. Their sum
    is the variance of the predictive distribution, so `(aleatoric +
    epistemic).sqrt()` is its standard deviation.

    Args:
        mean (torch.Tensor): The predicted means, with at least two forward passes
            stacked in the first dimension, for example of shape (samples, batch,
            1).
        variance (torch.Tensor | float): The variance of the noise in the data: the
            predicted variances, of the same shape as `mean`, or any shape that
            broadcasts to it, such as a single number for constant noise.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The mean of the predicted
            means, and its aleatoric and epistemic uncertainty. The aleatoric
            uncertainty is the mean of the variances, the epistemic one the
            variance of the means.
    """
    variance = torch.as_tensor(variance, dtype=mean.dtype, device=mean.device)
    aleatoric = variance.expand_as(mean).mean(0)
    return mean.mean(0), aleatoric, mean.var(0)


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Parameter groups for a `torch.optim` optimizer, without weight decay for the
    parameters of the posteriors.

    Weight decay would pull parameters such as the `rho` of `DiagonalNormal`
    towards zero, which widens the posteriors.

    Args:
        model (nn.Module): The model.
        weight_decay (float): Weight decay of all other parameters.

    Returns:
        list[dict]: The groups, for example for
            `torch.optim.AdamW(parameter_groups(model, 0.01), lr=1e-3)`.
    """
    decay, no_decay, seen = [], [], set()
    for module in model.modules():
        no_decay_names = getattr(module, "_no_weight_decay", ())
        for name, parameter in module.named_parameters(recurse=False):
            if parameter is None or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            if name in no_decay_names:
                no_decay.append(parameter)
            else:
                decay.append(parameter)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return [group for group in groups if group["params"]]


class BayesNetTrainer:
    """Trains a Bayesian model and predicts with its uncertainty.

    It is meant for models that take one tensor and return one tensor, with the
    classes in dimension 1 for classification. For other models, such as those of
    Hugging Face, use your own training loop with `bnn.kl_divergence`,
    `parameter_groups`, `classification_uncertainty` and
    `regression_uncertainty`.

    It minimizes the likelihood cost plus the KL-Divergence, weighted per batch,
    with Adam. The posterior parameters, such as the `rho` of `DiagonalNormal`,
    get no weight decay.

    Args:
        net (nn.Module): The model, with Bayesian tensors.
        learning_rate (float): Learning rate of Adam. Defaults to 1e-4.
        scheduling (bool): Whether `scheduler` divides the learning rate by 10
            every 100 steps. The caller steps it, for example once per epoch.
            Defaults to False.
        crit (KLLoss): The loss. Defaults to `KLLoss()`, with the cross-entropy
            as likelihood cost.
        weight_decay (float): Weight decay of all parameters except those of the
            posteriors. Defaults to 0.
        task (str): "classification" or "regression", which only sets what
            `predict` returns. For any other task, use `sample_outputs` instead of
            `predict`. Defaults to "classification".
    """

    def __init__(
        self,
        net: nn.Module,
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
        """Takes one optimization step on a batch in training mode.

        Args:
            x (torch.Tensor): The inputs.
            y (torch.Tensor): The targets.
            batch_idx (int): Index of the batch in the epoch, starting at 0.
            total_batches (int): Number of batches per epoch.
            samples (int): Number of forward passes whose likelihood costs are
                averaged. Defaults to 1.

        Returns:
            float: The loss.
        """
        self.net.train()
        self.optimizer.zero_grad()

        outputs = []
        for _ in range(samples):
            out = self.net(x)
            outputs.append(out)

        outputs = torch.stack(outputs)
        kl_total = kl_divergence(self.net)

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

    def sample_outputs(self, x, samples=10, return_on_cpu=True):
        """Outputs of several forward passes in eval mode, without gradients.

        This works for any task, for example with `classification_uncertainty` or
        with your own statistics over the first dimension.

        Args:
            x (torch.Tensor): The inputs.
            samples (int): Number of forward passes. Defaults to 10.
            return_on_cpu (bool): Whether to move the outputs to the CPU.
                Defaults to True.

        Returns:
            torch.Tensor: The outputs of the model, with the forward passes stacked
                in the first dimension.
        """
        self.net.eval()
        outputs = []
        with torch.no_grad():
            for _ in range(samples):
                output = self.net(x)
                outputs.append(output.cpu() if return_on_cpu else output)
        return torch.stack(outputs)

    def predict(self, x, samples=10, return_on_cpu=True):
        """Averages the outputs of `sample_outputs` as set by `task`.

        Args:
            x (torch.Tensor): The inputs.
            samples (int): Number of forward passes. Defaults to 10.
            return_on_cpu (bool): Whether to move the outputs to the CPU.
                Defaults to True.

        Returns:
            tuple[torch.Tensor, ...]: For classification, the mean class
                probabilities and their aleatoric and epistemic uncertainty, each
                normalized to [0, 1]. The aleatoric uncertainty is the mean
                entropy of the passes, the epistemic one the entropy of the mean
                minus it. For regression, the mean prediction and its standard
                deviation over the passes: the epistemic uncertainty, without the
                noise in the data. See `regression_uncertainty` for both.
        """
        outputs = self.sample_outputs(x, samples, return_on_cpu)
        if self.task == "classification":
            return classification_uncertainty(outputs, dim=2)
        return outputs.mean(0), outputs.std(0)

    def _init_optimizer(self, weight_decay, scheduling):
        self.optimizer = optim.Adam(
            parameter_groups(self.net, weight_decay=weight_decay), lr=self.lr
        )

        if scheduling:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=100, gamma=0.1
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=100, gamma=1.0
            )
