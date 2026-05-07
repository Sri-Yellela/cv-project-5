# Sri Balaji Yellela - Project 5 - MNIST Digit Recognition
# File: test_mnist.py
# Description: Test saved CNN model on MNIST test images.

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Load the trained model structure
class MyNetwork(nn.Module):
    def __init__(self):
        super(MyNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.dropout = nn.Dropout2d(0.25)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.dropout(self.conv2(x)), 2))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.log_softmax(self.fc2(x), dim=1)
        return x

# Main function
def main(argv):
    # Define transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Load test dataset
    test_dataset = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=10, shuffle=False)

    # Load model
    model = MyNetwork()
    model.load_state_dict(torch.load("mnist_cnn.pth"))
    model.eval()

    # Get first 10 test images
    examples = enumerate(test_loader)
    batch_idx, (example_data, example_targets) = next(examples)

    output = model(example_data)

    # Print results
    for i in range(10):
        print(f"Image {i}:")
        print("  Output values:", [round(v, 2) for v in output[i].tolist()])
        pred_label = output[i].argmax().item()
        true_label = example_targets[i].item()
        print(f"  Predicted Label: {pred_label}, True Label: {true_label}")

    # Plot first 9 images
    fig, axes = plt.subplots(3, 3, figsize=(6,6))
    for i in range(9):
        ax = axes[i//3, i%3]
        ax.imshow(example_data[i][0], cmap='gray')
        ax.set_title(f"Pred: {output[i].argmax().item()}")
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('predictions_grid.png')
    plt.show()

if __name__ == "__main__":
    main(sys.argv)
