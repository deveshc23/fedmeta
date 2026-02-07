"""
Define our models, and training and eval functions.
"""

from copy import deepcopy
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class StackedLSTM(nn.Module):
    """StackedLSTM architecture (FedMeta paper baseline)."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(80, 8)
        self.lstm = nn.LSTM(8, 256, num_layers=2, dropout=0.5, batch_first=True)
        self.fully_ = nn.Linear(256, 80)

    def forward(self, text: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(text)
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(embedded)
        final_output = self.fully_(lstm_out[:, -1, :])
        return final_output


class FemnistNetwork(nn.Module):
    """CNN architecture (FedMeta paper baseline)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5, padding=2)
        self.maxpool1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=(2, 2))
        self.linear1 = nn.Linear(7 * 7 * 64, 2048)
        self.linear2 = nn.Linear(2048, 62)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = self.maxpool1(x)
        x = torch.relu(self.conv2(x))
        x = self.maxpool2(x)
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.linear1(x))
        x = self.linear2(x)
        return x


def train(
    net: nn.Module,
    trainloader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> float:
    """Standard local training."""
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=0.001)
    net.train()

    last_loss = 0.0
    for _ in range(epochs):
        net, last_loss = _train_one_epoch(net, trainloader, device, criterion, optimizer)
    return float(last_loss)


def _train_one_epoch(
    net: nn.Module,
    trainloader: DataLoader,
    device: torch.device,
    criterion: torch.nn.CrossEntropyLoss,
    optimizer: torch.optim.Adam,
) -> Tuple[nn.Module, float]:
    """Train for one epoch."""
    total_loss = 0.0
    total = 0

    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(net(images), labels)
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total += bs

    if total == 0:
        return net, 0.0
    return net, total_loss / total


def test(
    net: nn.Module,
    trainloader: DataLoader,
    testloader: DataLoader,
    device: torch.device,
    algo: str,
    data: str,
    learning_rate: float,
    adapt_epochs: int = 1,  # NEW
) -> Tuple[float, float]:
    """Evaluate on query/test set. For fedavg_meta, do adaptation on support/trainloader."""
    criterion = torch.nn.CrossEntropyLoss()

    # --- Optional adaptation for fedavg_meta ---
    if algo == "fedavg_meta":
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=0.001)
        net.train()

        for _ in range(max(1, int(adapt_epochs))):
            if data == "femnist":
                optimizer.zero_grad()
                for images, labels in trainloader:
                    images, labels = images.to(device), labels.to(device)
                    loss = criterion(net(images), labels)
                    loss.backward()
                optimizer.step()

            elif data == "shakespeare":
                # Keep baseline behavior: step per batch
                for images, labels in trainloader:
                    images, labels = images.to(device), labels.to(device)
                    loss = criterion(net(images), labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

    # --- Evaluation (no-grad) ---
    correct, total = 0, 0
    loss_sum = 0.0

    net.eval()
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss_sum += criterion(outputs, labels).item() * labels.size(0)
            predicted = torch.max(outputs.data, 1)[1]
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if total == 0:
        raise ValueError("Testloader can't be 0, exiting...")

    return float(loss_sum / total), float(correct / total)


def train_meta(
    net: nn.Module,
    supportloader: DataLoader,
    queryloader: DataLoader,
    alpha: torch.nn.ParameterList,
    device: torch.device,
    gradient_step: int,
    meta_epochs: int = 1,  # NEW
) -> Tuple[float, List]:
    """Meta-train on (support, query). Repeat meta_epochs times and average grads."""
    criterion = torch.nn.CrossEntropyLoss()

    meta_epochs = max(1, int(meta_epochs))
    loss_acc = 0.0
    grads_acc = None

    for _ in range(meta_epochs):
        loss, grads = _train_meta_one_epoch(
            net, supportloader, queryloader, alpha, criterion, device, gradient_step
        )

        # loss is a tensor in the baseline; convert safely
        loss_acc += float(loss.detach().cpu().item() if hasattr(loss, "detach") else loss)

        if grads_acc is None:
            grads_acc = [g.copy() for g in grads]  # grads are numpy arrays
        else:
            for i in range(len(grads_acc)):
                grads_acc[i] += grads[i]

    grads_mean = [g / meta_epochs for g in grads_acc]
    loss_mean = loss_acc / meta_epochs
    return float(loss_mean), grads_mean


def _train_meta_one_epoch(
    net: nn.Module,
    supportloader: DataLoader,
    queryloader: DataLoader,
    alpha: torch.nn.ParameterList,
    criterion: torch.nn.CrossEntropyLoss,
    device: torch.device,
    gradient_step: int,
) -> Tuple[torch.Tensor, List]:
    """One meta-episode: inner adapt on support, outer gradient from query."""
    num_adaptation_steps = int(gradient_step)

    train_net = deepcopy(net)
    alpha_tensors = [a.to(device) for a in alpha]

    train_net.train()
    sup_num_sample = []
    sup_total_loss = []

    for _ in range(num_adaptation_steps):
        for images, labels in supportloader:
            images, labels = images.to(device), labels.to(device)

            loss = criterion(train_net(images), labels)
            sup_total_loss.append(loss * labels.size(0))
            sup_num_sample.append(labels.size(0))

            grads = torch.autograd.grad(
                loss,
                list(train_net.parameters()),
                create_graph=True,
                retain_graph=True,
            )

            # Baseline-style parameter update (minimal change)
            for param, grad_, a in zip(train_net.parameters(), grads, alpha_tensors):
                param.data = param.data - a * grad_

            for param in train_net.parameters():
                if param.grad is not None:
                    param.grad.zero_()

    # Outer loss on query set
    qry_total = 0
    loss_sum = 0.0
    for images, labels in queryloader:
        images, labels = images.to(device), labels.to(device)
        loss_q = criterion(train_net(images), labels)
        bs = labels.size(0)
        loss_sum = loss_sum + loss_q * bs
        qry_total += bs

    loss_sum = loss_sum / max(1, qry_total)

    grads = torch.autograd.grad(loss_sum, list(train_net.parameters()))
    grads = [g.detach().cpu().numpy() for g in grads]

    for param in train_net.parameters():
        if param.grad is not None:
            param.grad.zero_()

    loss_sup = sum(sup_total_loss) / max(1, sum(sup_num_sample))
    return loss_sup, grads


def test_meta(
    net: nn.Module,
    supportloader: DataLoader,
    queryloader: DataLoader,
    alpha: torch.nn.ParameterList,
    device: torch.device,
    gradient_step: int,
) -> Tuple[float, float]:
    """Meta-test: adapt on support, evaluate on query."""
    criterion = torch.nn.CrossEntropyLoss()
    test_net = deepcopy(net)

    num_adaptation_steps = int(gradient_step)
    alpha_tensors = [a.to(device) for a in alpha]

    test_net.train()
    for _ in range(num_adaptation_steps):
        for images, labels in supportloader:
            images, labels = images.to(device), labels.to(device)
            loss = criterion(test_net(images), labels)

            grads = torch.autograd.grad(
                loss,
                list(test_net.parameters()),
                create_graph=True,
                retain_graph=True,
            )

            for param, grad_, a in zip(test_net.parameters(), grads, alpha_tensors):
                param.data -= a * grad_

            for param in test_net.parameters():
                if param.grad is not None:
                    param.grad.zero_()

    test_net.eval()
    correct, total = 0, 0
    loss_sum = 0.0

    with torch.no_grad():
        for images, labels in queryloader:
            images, labels = images.to(device), labels.to(device)
            outputs = test_net(images)
            loss_sum += criterion(outputs, labels).item() * labels.size(0)
            predicted = torch.max(outputs.data, 1)[1]
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if total == 0:
        raise ValueError("Testloader can't be 0, exiting...")

    return float(loss_sum / total), float(correct / total)
