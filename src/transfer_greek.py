# transfer_greek.py
# Sri Yellela - Transfer learning from MNIST digit model to Greek letters (alpha, beta, gamma)

import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from train_mnist import MyNetwork
from greek_transform import GreekTransform
import matplotlib.pyplot as plt

def main(argv):
    # Paths
    model_path = "mnist_cnn.pth"
    training_set_path = "data/greek_train"
    test_set_path = "data/greek_test"

    # Load pre-trained model
    model = MyNetwork()
    model.load_state_dict(torch.load(model_path))

    # Freeze layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace last layer
    model.fc2 = nn.Linear(50, 3)

    # Greek transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        GreekTransform(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Data loaders
    train_loader = torch.utils.data.DataLoader(
        datasets.ImageFolder(training_set_path, transform=transform),
        batch_size=5, shuffle=True)

    test_loader = torch.utils.data.DataLoader(
        datasets.ImageFolder(test_set_path, transform=transform),
        batch_size=5, shuffle=False)

    # Train only new layer
    optimizer = optim.SGD(model.fc2.parameters(), lr=0.01, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    train_losses = []
    epochs = 10
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            output = model(images)
            loss = loss_fn(output, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}: Training loss = {avg_loss:.4f}")

    # Plot training error
    plt.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    plt.title("Greek Letter Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("greek_train_loss.png")
    plt.show()

    # Save new model
    torch.save(model.state_dict(), "greek_trained_model.pth")

if __name__ == "__main__":
    main(sys.argv)
