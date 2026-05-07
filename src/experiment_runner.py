# Experiment Runner for Project 5 MNIST Variations
# Author: Sri Balaji Yellela

import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import itertools
import os

# Define base CNN model with parameter flexibility
class FlexibleNet(nn.Module):
    def __init__(self, conv1_out, conv2_out, fc_size, kernel_size, dropout_rate, pool_size):
        super(FlexibleNet, self).__init__()
        self.conv1 = nn.Conv2d(1, conv1_out, kernel_size=kernel_size)
        self.conv2 = nn.Conv2d(conv1_out, conv2_out, kernel_size=kernel_size)
        self.dropout = nn.Dropout(dropout_rate)
        self.pool = nn.MaxPool2d(pool_size)
        conv_out_size = ((28 - kernel_size + 1) // pool_size - kernel_size + 1) // pool_size
        conv_out_size = conv2_out * (conv_out_size ** 2)
        self.fc1 = nn.Linear(conv_out_size, fc_size)
        self.fc2 = nn.Linear(fc_size, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(self.dropout(F.relu(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)

# Load MNIST
def load_data(batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_loader = DataLoader(datasets.MNIST('.', train=True, download=True, transform=transform),
                              batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('.', train=False, transform=transform),
                             batch_size=1000, shuffle=False)
    return train_loader, test_loader

# Train and evaluate model
def run_experiment(params, epochs=3):
    train_loader, test_loader = load_data(params['batch_size'])
    model = FlexibleNet(
        conv1_out=params['conv1_out'],
        conv2_out=params['conv2_out'],
        fc_size=params['fc_size'],
        kernel_size=params['kernel_size'],
        dropout_rate=params['dropout_rate'],
        pool_size=params['pool_size']
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses, accs = [], []

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            data, target = batch
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in test_loader:
                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += len(target)
        acc = correct / total
        accs.append(acc)
        print(f"Epoch {epoch+1}, Accuracy: {acc:.4f}")
    return accs[-1]

# Hyperparameters to vary
param_grid = {
    'conv1_out': [10, 16],
    'conv2_out': [20, 32],
    'fc_size': [50, 100],
    'kernel_size': [3, 5],
    'dropout_rate': [0.3, 0.5],
    'pool_size': [2],
    'batch_size': [32, 64]
}

# Run all combinations (limited for demonstration)
combinations = list(itertools.product(*param_grid.values()))
field_names = list(param_grid.keys())

results = []

for i, values in enumerate(combinations[:20]):
    param_dict = dict(zip(field_names, values))
    print(f"Running experiment {i+1}: {param_dict}")
    accuracy = run_experiment(param_dict)
    results.append((param_dict, accuracy))

# Save results
with open("experiment_results.txt", "w") as f:
    for conf, acc in results:
        f.write(f"{conf} -> Accuracy: {acc:.4f}\n")
