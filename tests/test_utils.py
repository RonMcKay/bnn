import pytest
import torch
from torch import nn

from bnn.distributions.posteriors import DiagonalNormal, Uniform
from bnn.distributions.priors import (
    DiagonalNormal as PriorNormal,
)
from bnn.distributions.priors import (
    GaussianMixture,
    PriorDistribution,
)
from bnn.layers.linear_layers import BLinear
from bnn.utils import (
    BayesNetTrainer,
    BayesNetWrapper,
    KLLoss,
    Sequential,
    entropy,
    kldivergence,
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


def test_kldivergence_closed_form_and_generic_path():
    prior = PriorNormal(mean=0.0, std=1.0)
    posterior = DiagonalNormal(
        mean=torch.tensor([0.0, 0.5]),
        rho=torch.tensor([0.0, -1.0]),
    )
    sample = posterior.sample()
    closed_form = kldivergence(prior, posterior, sample)
    assert closed_form.shape == torch.Size([])
    assert torch.isfinite(closed_form)

    generic_prior = GaussianMixture(sigma1=0.1, sigma2=0.5, pi=0.75)
    generic = kldivergence(generic_prior, posterior, sample)
    assert generic.shape == torch.Size([])
    assert torch.isfinite(generic)


def test_kldivergence_uses_the_closed_form_of_torch_where_it_exists():
    posterior = DiagonalNormal(
        mean=torch.tensor([0.0, 0.5]),
        rho=torch.tensor([0.0, -1.0]),
    )
    prior = PriorNormal(mean=0.1, std=0.7)
    sample = posterior.sample()

    # Normal-Normal, by hand.
    sigma = posterior.get_std()
    expected = (
        torch.log(0.7 / sigma) + (sigma**2 + (posterior.mean - 0.1) ** 2) / 0.98 - 0.5
    ).sum()
    torch.testing.assert_close(kldivergence(prior, posterior, sample), expected)

    # Uniform-Normal has a closed form too, so the sample is not used.
    uniform = Uniform(lower_bound=torch.tensor([-0.5]), upper_bound=torch.tensor([0.5]))
    expected = torch.distributions.kl_divergence(
        torch.distributions.Uniform(-0.5, 0.5), torch.distributions.Normal(0.1, 0.7)
    ).sum()
    torch.testing.assert_close(
        kldivergence(prior, uniform, uniform.sample()), expected.reshape(())
    )


def test_kldivergence_falls_back_to_monte_carlo_without_closed_form():
    posterior = DiagonalNormal(mean=torch.zeros(3), rho=torch.zeros(3))
    sample = posterior.sample()

    mixture = GaussianMixture(sigma1=0.1, sigma2=0.5, pi=0.75)
    torch.testing.assert_close(
        kldivergence(mixture, posterior, sample),
        posterior.log_prob(sample).sum() - mixture.log_prob(sample).sum(),
    )

    # A user prior that only implements `log_prob` keeps working.
    class FlatPrior(PriorDistribution):
        def log_prob(self, sample):
            return torch.zeros_like(sample)

    torch.testing.assert_close(
        kldivergence(FlatPrior(), posterior, sample), posterior.log_prob(sample).sum()
    )


def test_entropy_sequential_and_wrapper():
    probabilities = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    values = entropy(probabilities, dim=1)
    assert values.shape == torch.Size([2])
    assert torch.all(values >= 0)

    model = Sequential(BLinear(2, 2))
    output = model(torch.ones(3, 2))
    assert output.shape == torch.Size([3, 2])
    assert torch.isfinite(model.get_kl_div())

    wrapped = BayesNetWrapper(nn.Linear(2, 1))
    assert wrapped(torch.ones(3, 2)).shape == torch.Size([3, 1])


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


class _RecordingCriterion:
    def __init__(self):
        self.klds = []

    def __call__(self, outputs, target, kld, batch_idx, total_batches):
        self.klds.append(kld.detach().clone())
        return outputs.sum() * 0 + kld


@pytest.mark.parametrize("samples", [1, 4])
def test_trainer_fit_kl_does_not_scale_with_samples(samples):
    layer = BLinear(
        3,
        2,
        weight_prior=PriorNormal(0.0, 1.0),
        bias_prior=PriorNormal(0.0, 1.0),
    )
    # Closed form KL, so it is the same for every sample.
    expected = (
        kldivergence(layer.weight_prior, layer.weight_posterior, None)
        + kldivergence(layer.bias_prior, layer.bias_posterior, None)
    ).detach()
    criterion = _RecordingCriterion()
    trainer = BayesNetTrainer(layer, crit=criterion, task="regression")

    trainer.fit(
        torch.randn(5, 3), torch.randn(5, 2), 0, total_batches=1, samples=samples
    )

    assert torch.allclose(criterion.klds[0], expected)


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

    decay_by_parameter = {
        id(parameter): group["weight_decay"]
        for group in trainer.optimizer.param_groups
        for parameter in group["params"]
    }

    assert decay_by_parameter == {
        id(layer.weight_posterior.mean): 0.5,
        id(layer.bias_posterior.mean): 0.5,
        id(layer.weight_posterior.rho): 0.0,
        id(layer.bias_posterior.rho): 0.0,
    }


def test_trainer_weight_decay_does_not_widen_posterior():
    layer = BLinear(2, 1, bias=False)
    std_before = layer.weight_posterior.get_std().detach().clone()
    trainer = BayesNetTrainer(
        layer, learning_rate=0.1, weight_decay=1.0, task="regression"
    )
    # Only weight decay moves the parameters: the loss has zero gradient.
    trainer.crit = lambda outputs, **kwargs: outputs.sum() * 0.0

    for _ in range(20):
        trainer.fit(torch.randn(3, 2), torch.randn(3, 1), 0, 1)

    assert torch.allclose(layer.weight_posterior.get_std(), std_before)
