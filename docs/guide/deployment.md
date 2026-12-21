# Mean sampling and deployment

## Mean sampling

With mean sampling, every forward pass uses the posterior means instead of random weights, which makes the model deterministic:

```python
bnn.mean_sampling(model)  # use the posterior means
bnn.mean_sampling(model, enable=False)  # sample random weights again
```

## Deploying a model

The priors are only needed for training. To deploy a model that keeps sampling, for example to estimate its uncertainty, drop them:

```python
model = bnn.drop_priors(model).eval()
```

If the deployed model should be deterministic, `bnn.to_deterministic` replaces every Bayesian parameter by its posterior mean. The result is the plain PyTorch model, without any overhead, and its state dict fits the original architecture. The model can no longer quantify its uncertainty, and this can not be undone:

```python
model = bnn.to_deterministic(model).eval()
```

`bnn.to_deterministic` removes only what `bnn` added. Other parametrizations of a parameter, for example `weight_norm`, stay, and a model with a random parametrization of its own stays random.

## Saving and loading

PyTorch can not pickle parametrized modules, so `torch.save(model)` fails for a Bayesian model. Save its state dict instead:

```python
torch.save(model.state_dict(), "model.pt")
```

To load it, build and convert the model in the same way, with priors and posteriors of the same types, and load the state dict. Their initial values do not matter, the state dict replaces them:

```python
model = bnn.convert(MyModel())
model.load_state_dict(torch.load("model.pt"))
```

The state dict holds the priors, so apply `bnn.drop_priors` before loading a state dict that was saved without them. A model saved after `bnn.to_deterministic` loads into the unconverted model.
