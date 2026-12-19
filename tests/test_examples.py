from torch.utils.data import DataLoader

from bnn.examples.fully_bayesian import DummyDataset, FullyBayesianNeuralNetwork
from bnn.utils import BayesNetTrainer


def test_fully_bayesian_example_trains_and_predicts():
    dataset = DummyDataset(samples_per_class=1)
    trainer = BayesNetTrainer(net=FullyBayesianNeuralNetwork(), task="classification")
    x, y = next(iter(DataLoader(dataset, batch_size=3)))

    trainer.fit(x, y, batch_idx=0, total_batches=1, samples=1)
    pred, _, _ = trainer.predict(x, samples=1)

    assert tuple(pred.shape) == (3, 3)
