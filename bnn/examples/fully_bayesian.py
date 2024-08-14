from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import bnn
from bnn import BModule
from bnn.utils import BayesNetTrainer

EPOCHS = 200
BATCH_SIZE = 64
NUM_WORKERS = 0


class DummyDataset(Dataset):
    def __init__(self, samples_per_class: int = 300) -> None:
        super().__init__()

        self.data = torch.cat(
            (
                torch.randn((samples_per_class, 1, 32, 32)) - 0.1,
                torch.randn((samples_per_class, 1, 32, 32)),
                torch.randn((samples_per_class, 1, 32, 32)) + 0.1,
            )
        )
        self.labels = torch.cat(
            (
                torch.zeros((samples_per_class,), dtype=torch.long),
                torch.ones((samples_per_class,), dtype=torch.long),
                torch.full((samples_per_class,), 2, dtype=torch.long),
            )
        )

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, index) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.data[index], self.labels[index]


class FullyBayesianNeuralNetwork(BModule):
    def __init__(self, n_classes=3):
        super().__init__()

        self.model = nn.Sequential(
            bnn.BConv2d(
                in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1
            ),
            nn.Softplus(),
            bnn.BConv2d(
                in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1
            ),
            nn.Softplus(),
            bnn.BConv2d(
                in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            nn.Softplus(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            bnn.BLinear(in_features=4 * 4 * 128, out_features=64),
            nn.Softplus(),
            bnn.BLinear(in_features=64, out_features=32),
            nn.Softplus(),
            bnn.BLinear(in_features=32, out_features=n_classes),
        )

    def forward(self, x):
        out = self.model(x)
        return out


def main():
    train_data = DummyDataset()
    val_data = DummyDataset(samples_per_class=100)

    train_loader = DataLoader(
        train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    net = FullyBayesianNeuralNetwork()

    net_wrapper = BayesNetTrainer(
        net=net, learning_rate=1e-3, scheduling=True, task="classification"
    )

    for epoch in range(EPOCHS):
        avg_train_loss = 0
        avg_val_acc = 0

        # Training Phase
        for i, (x, y) in enumerate(train_loader):
            loss = net_wrapper.fit(
                x, y, batch_idx=i + 1, total_batches=len(train_loader), samples=1
            )
            avg_train_loss += loss

        net_wrapper.scheduler.step()

        avg_train_loss /= len(train_loader)

        # Validation Phase
        for x, y in val_loader:
            pred, ae, eu = net_wrapper.predict(x)
            avg_val_acc += (pred.argmax(1) == y).float().mean().item()
        avg_val_acc /= len(val_loader)

        print(
            f"Epoch {epoch + 1:>3} / {EPOCHS:>3} --- "
            f"Train-Loss: {avg_train_loss:.2f} --- "
            f"Validation Accuracy: {avg_val_acc:.2%}"
        )


if __name__ == "__main__":
    print("Started Training")
    main()
    print("Finished Training")
