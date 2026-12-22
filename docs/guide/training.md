# Training

The loss of a Bayesian neural network is the likelihood cost plus the KL-Divergence of the posteriors from the priors. `BayesNetTrainer` minimizes it with a few lines of code. A Bayesian model is a normal PyTorch model, so it also trains in your own loop, with PyTorch Lightning or with the Hugging Face `Trainer`.

## BayesNetTrainer

`BayesNetTrainer` is made for models that take one tensor and return one tensor, with the classes in dimension 1 for classification. For other models, use one of the ways below.

It takes one optimization step per call of `fit`. `batch_idx` starts at 0 and, together with `total_batches`, sets the weight of the KL-Divergence for the batch, so that the weights of an epoch sum to 1.

```python
from bnn.utils import BayesNetTrainer

trainer = BayesNetTrainer(model, learning_rate=1e-3, task="classification")

for epoch in range(10):
    for batch_idx, (x, y) in enumerate(train_loader):
        trainer.fit(x, y, batch_idx=batch_idx, total_batches=len(train_loader))
```

For regression, pass `task="regression"` and a `KLLoss` with a likelihood cost such as `nn.MSELoss(reduction="sum")` as `crit`. The parameters of the posteriors get no weight decay, since it would pull their standard deviations towards much larger values.

`predict` averages several forward passes in eval mode. For classification, it returns the mean class probabilities together with the aleatoric and epistemic uncertainty, both normalized to [0, 1]; for regression, the mean prediction and its standard deviation.

```python
probabilities, aleatoric, epistemic = trainer.predict(x, samples=10)
```

The aleatoric uncertainty is the mean entropy of the passes: the noise that the model sees in the data. The epistemic uncertainty is the entropy of the mean prediction minus the aleatoric one: how much the passes disagree, which is high for inputs unlike the training data.

`task` only sets what `predict` returns. For any other task, or to calculate something else, `sample_outputs` returns the outputs of all forward passes, stacked in the first dimension:

```python
outputs = trainer.sample_outputs(x, samples=100)
lower, upper = outputs.quantile(0.05, dim=0), outputs.quantile(0.95, dim=0)
```

## Your own training loop

Add `bnn.kl_divergence(model)` to the loss, after the forward pass. It belongs to the whole training set, not to a single example. If the likelihood cost is the mean over the examples of a batch, as by default in PyTorch, divide the KL-Divergence by the number of training examples:

```python
import torch
import torch.nn.functional as F

import bnn
from bnn.utils import parameter_groups

optimizer = torch.optim.AdamW(parameter_groups(model, weight_decay=0.01), lr=1e-3)

model.train()
for x, y in train_loader:
    optimizer.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss = loss + bnn.kl_divergence(model) / len(train_loader.dataset)
    loss.backward()
    optimizer.step()
```

`parameter_groups` excludes the parameters of the posteriors from weight decay, which would widen the posteriors. Without it, use an optimizer without weight decay: `torch.optim.AdamW` applies it by default. The prior already regularizes the weights, so weight decay is often not needed at all.

For the uncertainty of a classifier, stack the logits of several forward passes. `classification_uncertainty` returns the same as `predict`:

```python
from bnn.utils import classification_uncertainty

model.eval()
with torch.no_grad():
    outputs = torch.stack([model(x) for _ in range(10)])
probabilities, aleatoric, epistemic = classification_uncertainty(outputs)
```

The classes are in the last dimension by default. `dim` sets another one, for example `dim=2` for the outputs of a segmentation model, of shape (samples, batch, classes, height, width).

## PyTorch Lightning

Convert the network inside the `LightningModule`, and add the KL-Divergence in `training_step`:

```python
import lightning as L


class BayesianClassifier(L.LightningModule):
    def __init__(self, net, train_size):
        super().__init__()
        self.net = bnn.convert(net)
        self.train_size = train_size

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = F.cross_entropy(self.net(x), y)
        return loss + bnn.kl_divergence(self.net) / self.train_size

    def predict_step(self, batch, batch_idx):
        x, _ = batch
        outputs = torch.stack([self.net(x) for _ in range(10)])
        return classification_uncertainty(outputs)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)
```

In distributed training, processes with the same seed, as set by `L.seed_everything`, draw the same weights. With different seeds, each step averages over several samples of the weights. To get them, add this method:

```python
    def on_fit_start(self):
        torch.manual_seed(torch.initial_seed() + self.global_rank)
```

## Hugging Face

The models of Hugging Face take several inputs and return an object, which is no problem in your own loop: use `model(**batch).loss` as the likelihood cost. For their `Trainer`, override `compute_loss`:

```python
from transformers import Trainer


class BayesianTrainer(Trainer):
    # `compute_loss` returns the mean of one batch, which `Trainer` has to divide
    # by the number of batches when it accumulates gradients.
    loss_is_scaled_for_ga = False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        outputs = model(**inputs)
        loss = outputs.loss
        if model.training:
            loss = loss + bnn.kl_divergence(model) / len(self.train_dataset)
        return (loss, outputs) if return_outputs else loss
```

Without `loss_is_scaled_for_ga`, which older versions of `transformers` do not know, the KL-Divergence counts too much if `gradient_accumulation_steps` is larger than 1. `Trainer` applies no weight decay by default. To use it, pass an optimizer with `parameter_groups` in the `optimizers` argument instead of setting `weight_decay`.

For the uncertainty, stack `model(**batch).logits` of several forward passes, as above.

If the loss is a mean over something else than the training examples, divide the KL-Divergence by the number of those in the training set. For a model that predicts a class per token, this is the number of labeled tokens.

## The KL-Divergence

`bnn.kl_divergence(model)` returns the KL-Divergence of all Bayesian parameters of a model. Where `torch.distributions` has a closed form, it is computed from the parameters, without a forward pass.

Otherwise, for example with the default mixture prior, it is a Monte Carlo estimate from the samples of the forward passes in training mode, averaged over these passes. Several forward passes before computing the KL-Divergence, for example for gradient accumulation, all count. The estimate can be computed as often as needed and stays the same until the next forward pass in training mode starts a new one. Forward passes in eval mode do not count.

A forward pass in training mode that should not count, for example of a batch that is skipped, can be discarded with `bnn.reset_kl_divergence(model)`.
