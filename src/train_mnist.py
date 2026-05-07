# Sri Balaji Yellela - Project 5 - MNIST Digit Recognition
# File: train_mnist.py
# Description: Build, train, and save a CNN for MNIST digit classification.

# Import statements
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Class Definitions
class MyNetwork(nn.Module):
    def __init__(self):
        super(MyNetwork, self).__init__()
        # First convolutional layer: 10 filters, 5x5
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        # Second convolutional layer: 20 filters, 5x5
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        # Dropout layer
        self.dropout = nn.Dropout2d(0.25)
        # Fully connected layers
        self.fc1 = nn.Linear(320, 50)  # after conv + pool size
        self.fc2 = nn.Linear(50, 10)

    # Computes a forward pass for the network
    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.dropout(self.conv2(x)), 2))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.log_softmax(self.fc2(x), dim=1)
        return x

# Useful Functions
# Function to train the network
def train_network(model, train_loader, test_loader, epochs=5, learning_rate=0.01):
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    train_losses = []
    test_losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_losses.append(running_loss / len(train_loader))

        # Evaluate on test set
        model.eval()
        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                output = model(data)
                test_loss += F.nll_loss(output, target, reduction='sum').item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        test_loss /= len(test_loader.dataset)
        test_losses.append(test_loss)

        print(f"Epoch {epoch+1}: Train loss = {train_losses[-1]:.4f}, Test loss = {test_losses[-1]:.4f}, Accuracy = {100. * correct / len(test_loader.dataset):.2f}%")

    # Plot training vs test error
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Testing Loss Over Epochs')
    plt.legend()
    plt.grid()
    plt.savefig('training_plot.png')
    plt.show()

    # Save model
    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("Model saved as mnist_cnn.pth")

# Main function
# Handles data loading, model creation, and training

def main(argv):
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Load MNIST data
    train_dataset = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST('./data', train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # Show first six test images
    examples = enumerate(test_loader)
    batch_idx, (example_data, example_targets) = next(examples)

    fig, axes = plt.subplots(1, 6, figsize=(10, 2))
    for i in range(6):
        axes[i].imshow(example_data[i][0], cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(str(example_targets[i].item()))
    plt.savefig('first_six_digits.png')
    plt.show()

    # Initialize and train network
    model = MyNetwork()
    train_network(model, train_loader, test_loader)

if __name__ == "__main__":
    main(sys.argv)
