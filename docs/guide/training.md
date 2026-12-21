# Training

The loss of a Bayesian neural network is the likelihood cost plus the KL-Divergence of the posteriors from the priors. `BayesNetTrainer` minimizes it and weights the KL-Divergence per batch.

## Training a model

`BayesNetTrainer` takes one optimization step per call of `fit`. `batch_idx` starts at 0 and, together with `total_batches`, sets the weight of the KL-Divergence for the batch, so that the weights of an epoch sum to 1.

```python
from bnn.utils import BayesNetTrainer

trainer = BayesNetTrainer(model, learning_rate=1e-3, task="classification")

for epoch in range(10):
    for batch_idx, (x, y) in enumerate(train_loader):
        trainer.fit(x, y, batch_idx=batch_idx, total_batches=len(train_loader))
```

For regression, pass `task="regression"` and a `KLLoss` with a likelihood cost such as `nn.MSELoss(reduction="sum")` as `crit`. The parameters of the posteriors get no weight decay, since it would pull their standard deviations towards much larger values.

## Prediction

`predict` averages several forward passes in eval mode. For classification, it returns the mean class probabilities together with the aleatoric and epistemic uncertainty, both normalized to [0, 1]; for regression, the mean prediction and its standard deviation.

```python
probabilities, aleatoric, epistemic = trainer.predict(x, samples=10)
```

The aleatoric uncertainty is the mean entropy of the passes: the noise that the model sees in the data. The epistemic uncertainty is the entropy of the mean prediction minus the aleatoric one: how much the passes disagree, which is high for inputs unlike the training data.

## The KL-Divergence

`bnn.kl_divergence(model)` returns the KL-Divergence of all Bayesian parameters of a model. Where `torch.distributions` has a closed form, it is computed from the parameters, without a forward pass.

Otherwise, for example with the default mixture prior, it is a Monte Carlo estimate from the samples of the forward passes in training mode, averaged over these passes. Several forward passes before computing the KL-Divergence, for example for gradient accumulation, all count. The estimate can be computed as often as needed and stays the same until the next forward pass in training mode starts a new one. Forward passes in eval mode do not count.

A forward pass in training mode that should not count, for example of a batch that is skipped, can be discarded with `bnn.reset_kl_divergence(model)`.
