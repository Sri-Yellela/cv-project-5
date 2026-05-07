import torch
import torchvision
import matplotlib.pyplot as plt
import cv2
from train_mnist import MyNetwork

# Load trained model
model = MyNetwork()
model.load_state_dict(torch.load("mnist_cnn.pth"))
model.eval()

# Load the first training image
transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize((0.1307,), (0.3081,))
])
mnist = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
img = mnist[0][0].unsqueeze(0)  # shape: [1, 1, 28, 28]

# Apply each filter using conv1
with torch.no_grad():
    activations = model.conv1(img)

# Plot the 10 filtered outputs
fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for i in range(10):
    axes[i // 5, i % 5].imshow(activations[0, i].numpy(), cmap='gray')
    axes[i // 5, i % 5].set_title(f"Activation {i}")
    axes[i // 5, i % 5].axis('off')

plt.tight_layout()
plt.savefig("conv1_filterResults.png")
plt.show()
