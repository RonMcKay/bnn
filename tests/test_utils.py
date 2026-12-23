import pytest
import torch
from torch import nn

import bnn
from bnn.distributions.priors import DiagonalNormal as PriorNormal
from bnn.layers import BLinear
from bnn.utils import (
    BayesNetTrainer,
    KLLoss,
    classification_uncertainty,
    entropy,
    parameter_groups,
    regression_uncertainty,
)


def test_batch_weighting_and_kl_loss():
    from bnn.utils.general import batch_weight

    assert batch_weight(0, 4) == 0.25
    assert batch_weight(0, 4, method="blundell") == pytest.approx(8 / 15)
    assert batch_weight(3, 4, method="blundell") == pytest.approx(1 / 15)
    with pytest.raises(ValueError):
        batch_weight(0, 4, method="unknown")
    assert sum(batch_weight(i, 4, method="blundell") for i in range(4)) == (
        pytest.approx(1.0)
    )
    for batch_idx in (-1, 4):
        with pytest.raises(ValueError, match="starts at 0"):
            batch_weight(batch_idx, 4, method="blundell")

    outputs = torch.tensor(
        [
            [[2.0, 0.0], [0.0, 2.0]],
            [[1.0, 1.0], [1.0, 1.0]],
        ]
    )
    target = torch.tensor([0, 1])
    loss = KLLoss()(outputs, target, torch.tensor(2.0), 0, 2)
    assert loss.shape == torch.Size([])
    assert torch.isfinite(loss)

    regression_loss = KLLoss(
        likelihood_cost=nn.MSELoss(reduction="sum"),
        batch_weight_method="blundell",
    )(
        outputs=torch.ones(2, 2, 1),
        target=torch.ones(2, 1),
        kld=torch.tensor(3.0),
        batch_idx=0,
        total_batches=2,
    )
    assert regression_loss.item() == pytest.approx(3.0 * (2 / 3))


def test_entropy():
    probabilities = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    values = entropy(probabilities, dim=1)
    assert values.shape == torch.Size([2])
    assert torch.all(values >= 0)


def test_classification_uncertainty_splits_noise_from_disagreement():
    sure, unsure = [100.0, 0.0], [0.0, 0.0]
    # Two forward passes for three inputs: both sure of the same class, both
    # unsure, and each sure of another class.
    outputs = torch.tensor([[sure, unsure, sure], [sure, unsure, sure[::-1]]])

    probabilities, aleatoric, epistemic = classification_uncertainty(outputs)

    expected = torch.tensor([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5]])
    torch.testing.assert_close(probabilities, expected)
    torch.testing.assert_close(aleatoric, torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(epistemic, torch.tensor([0.0, 0.0, 1.0]))


@pytest.mark.parametrize("dim", [1, 2, 3, -1, -2, -3])
def test_classification_uncertainty_with_classes_in_any_dimension(dim):
    outputs = torch.randn(4, 2, 5, 3)  # The classes are in the last dimension.
    expected = classification_uncertainty(outputs)

    probabilities, *uncertainties = classification_uncertainty(
        outputs.movedim(-1, dim), dim=dim
    )

    dim_of_mean = dim - 1 if dim > 0 else dim
    torch.testing.assert_close(probabilities.movedim(dim_of_mean, -1), expected[0])
    for uncertainty, expected_uncertainty in zip(uncertainties, expected[1:]):
        assert uncertainty.shape == (2, 5)
        torch.testing.assert_close(uncertainty, expected_uncertainty)


@pytest.mark.parametrize("dim", [0, -3])
def test_classification_uncertainty_rejects_the_dimension_of_the_samples(dim):
    with pytest.raises(ValueError, match="holds the forward passes"):
        classification_uncertainty(torch.randn(4, 2, 3), dim=dim)


def test_regression_uncertainty_splits_noise_from_disagreement():
    # Two forward passes for three inputs: both agree without noise, both agree on
    # noisy data, and both disagree.
    means = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 2.0]])
    variances = torch.tensor([[0.0, 3.0, 1.0], [0.0, 5.0, 1.0]])

    mean, aleatoric, epistemic = regression_uncertainty(means, variances)

    torch.testing.assert_close(mean, torch.tensor([1.0, 1.0, 1.0]))
    torch.testing.assert_close(aleatoric, torch.tensor([0.0, 4.0, 1.0]))
    torch.testing.assert_close(epistemic, torch.tensor([0.0, 0.0, 2.0]))


def test_regression_uncertainty_adds_up_to_the_variance_of_observations():
    torch.manual_seed(0)
    means = torch.randn(200_000, 1, dtype=torch.float64)
    variances = torch.rand_like(means)
    observations = means + variances.sqrt() * torch.randn_like(means)

    mean, aleatoric, epistemic = regression_uncertainty(means, variances)

    torch.testing.assert_close(mean, observations.mean(0), atol=0.01, rtol=0)
    torch.testing.assert_close(
        aleatoric + epistemic, observations.var(0), atol=0.02, rtol=0
    )


@pytest.mark.parametrize(
    "variance", [0.25, torch.tensor(0.25), torch.full((5, 1), 0.25)]
)
def test_regression_uncertainty_with_constant_noise(variance):
    means = torch.randn(4, 5, 1, dtype=torch.float64)

    mean, aleatoric, epistemic = regression_uncertainty(means, variance)

    torch.testing.assert_close(aleatoric, torch.full_like(mean, 0.25))
    torch.testing.assert_close(epistemic, means.std(0) ** 2)


def test_parameter_groups_of_a_partly_bayesian_model():
    model = bnn.convert(
        nn.Sequential(nn.Linear(2, 3), nn.LayerNorm(3), nn.Linear(3, 1)),
        include=lambda name, module: name == "2",
    )
    decay, no_decay = parameter_groups(model, weight_decay=0.1)

    rhos = {name for name, _ in model.named_parameters() if name.endswith("rho")}
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    assert (decay["weight_decay"], no_decay["weight_decay"]) == (0.1, 0.0)
    assert {names[id(parameter)] for parameter in no_decay["params"]} == rhos
    assert len(rhos) == 2
    assert {names[id(p)] for p in decay["params"]} == set(names.values()) - rhos


def test_trainer_rejects_unknown_task():
    with pytest.raises(ValueError, match="Expected task"):
        BayesNetTrainer(BLinear(2, 2), task="unknown")


def test_classification_trainer_fit_predict_and_scheduler():
    torch.manual_seed(2)
    trainer = BayesNetTrainer(
        BLinear(2, 2),
        learning_rate=1e-3,
        scheduling=True,
        task="classification",
    )
    assert trainer.scheduler.gamma == pytest.approx(0.1)
    x = torch.randn(4, 2)
    y = torch.tensor([0, 1, 0, 1])

    loss = trainer.fit(x, y, batch_idx=0, total_batches=1, samples=2)
    assert isinstance(loss, float)
    predictions = trainer.predict(x, samples=2)
    assert tuple(predictions[0].shape) == (4, 2)
    assert tuple(predictions[1].shape) == (4,)
    assert tuple(predictions[2].shape) == (4,)

    predictions_on_device = trainer.predict(x, samples=2, return_on_cpu=False)
    assert predictions_on_device[0].device == x.device


def test_regression_trainer_fit_predict_without_scheduling():
    trainer = BayesNetTrainer(
        BLinear(2, 1),
        scheduling=False,
        task="regression",
        crit=KLLoss(likelihood_cost=nn.MSELoss(reduction="sum")),
    )
    assert trainer.scheduler.gamma == pytest.approx(1.0)
    x = torch.randn(3, 2)
    y = torch.randn(3, 1)

    loss = trainer.fit(x, y, batch_idx=0, total_batches=1)
    prediction, uncertainty = trainer.predict(x, samples=2)
    assert isinstance(loss, float)
    assert prediction.shape == torch.Size([3, 1])
    assert uncertainty.shape == torch.Size([3, 1])


def test_trainer_sample_outputs_returns_every_forward_pass():
    trainer = BayesNetTrainer(BLinear(2, 3).train())
    x = torch.randn(4, 2)

    torch.manual_seed(0)
    outputs = trainer.sample_outputs(x, samples=5)
    torch.manual_seed(0)
    predictions = trainer.predict(x, samples=5)

    assert outputs.shape == (5, 4, 3)
    assert not outputs.requires_grad
    assert not trainer.net.training
    assert not torch.equal(outputs[0], outputs[1])
    expected = classification_uncertainty(outputs)
    assert all(torch.equal(a, b) for a, b in zip(predictions, expected))


class _RecordingCriterion:
    def __init__(self):
        self.klds = []

    def __call__(self, outputs, target, kld, batch_idx, total_batches):
        self.klds.append(kld.detach().clone())
        return outputs.sum() * 0 + kld


@pytest.mark.parametrize("samples", [1, 4])
def test_trainer_fit_kl_does_not_scale_with_samples(samples):
    layer = BLinear(3, 2, prior=lambda name, value: PriorNormal(0.0, 1.0))
    # Closed form KL, so it is the same for every sample.
    expected = bnn.kl_divergence(layer).detach()
    criterion = _RecordingCriterion()
    trainer = BayesNetTrainer(layer, crit=criterion, task="regression")

    trainer.fit(
        torch.randn(5, 3), torch.randn(5, 2), 0, total_batches=1, samples=samples
    )

    assert torch.allclose(criterion.klds[0], expected)


@pytest.mark.parametrize("samples", [1, 4])
def test_trainer_fit_averages_the_monte_carlo_kl_over_the_samples(samples):
    layer = BLinear(3, 2)
    criterion = _RecordingCriterion()
    trainer = BayesNetTrainer(layer, crit=criterion, task="regression")
    estimates = []
    for bayesian in layer.parametrizations.weight, layer.parametrizations.bias:
        bayesian[0].register_forward_hook(
            lambda module, args, sample: estimates.append(
                module.posterior.log_prob(args[0], sample).sum()
                - module.prior.log_prob(sample).sum()
            )
        )

    trainer.fit(
        torch.randn(5, 3), torch.randn(5, 2), 0, total_batches=1, samples=samples
    )

    torch.testing.assert_close(criterion.klds[0], sum(estimates).detach() / samples)


@pytest.mark.parametrize(
    ("likelihood_cost", "outputs", "target"),
    [
        (nn.MSELoss(reduction="sum"), torch.zeros(4, 1), torch.zeros(4, 1)),
        (nn.MSELoss(reduction="sum"), torch.zeros(4), torch.zeros(4)),
        (
            nn.CrossEntropyLoss(reduction="sum"),
            torch.zeros(4, 3),
            torch.zeros(4, dtype=torch.long),
        ),
    ],
)
def test_kl_loss_rejects_outputs_without_sample_dimension(
    likelihood_cost, outputs, target
):
    criterion = KLLoss(likelihood_cost=likelihood_cost)

    with pytest.raises(ValueError, match="samples, batch"):
        criterion(outputs, target, torch.tensor(0.0), 0, 1)


def test_kl_loss_accepts_single_sample_regression():
    outputs = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    loss = KLLoss(likelihood_cost=nn.MSELoss(reduction="sum"))(
        outputs.unsqueeze(0), outputs, torch.tensor(0.0), 0, 1
    )

    assert loss.item() == 0.0


def test_trainer_weight_decay_skips_posterior_rho():
    layer = BLinear(2, 1)
    trainer = BayesNetTrainer(layer, weight_decay=0.5, task="regression")
    weight, bias = layer.parametrizations.weight, layer.parametrizations.bias

    decay_by_parameter = {
        id(parameter): group["weight_decay"]
        for group in trainer.optimizer.param_groups
        for parameter in group["params"]
    }

    assert decay_by_parameter == {
        id(weight.original): 0.5,
        id(bias.original): 0.5,
        id(weight[0].posterior.rho): 0.0,
        id(bias[0].posterior.rho): 0.0,
    }


def test_trainer_weight_decay_does_not_widen_posterior():
    layer = BLinear(2, 1, bias=False)
    posterior = layer.parametrizations.weight[0].posterior
    std_before = posterior.std().detach().clone()
    trainer = BayesNetTrainer(
        layer, learning_rate=0.1, weight_decay=1.0, task="regression"
    )
    # Only weight decay moves the parameters: the loss has zero gradient.
    trainer.crit = lambda outputs, **kwargs: outputs.sum() * 0.0

    for _ in range(20):
        trainer.fit(torch.randn(3, 2), torch.randn(3, 1), 0, 1)

    assert torch.allclose(posterior.std(), std_before)
