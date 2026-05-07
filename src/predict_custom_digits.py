import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from train_mnist import MyNetwork


# Preprocess a custom digit image
# Loads the image, binarizes, centers, resizes, and normalizes it
def preprocess_custom_digit(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    if np.mean(img) > 127:
        img = cv2.bitwise_not(img)

    # Resize to maintain aspect ratio within 20x20
    h, w = img.shape
    if h > w:
        new_h = 20
        new_w = int(w * (20 / h))
    else:
        new_w = 20
        new_h = int(h * (20 / w))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Pad to 28x28
    pad_top = (28 - new_h) // 2
    pad_bottom = 28 - new_h - pad_top
    pad_left = (28 - new_w) // 2
    pad_right = 28 - new_w - pad_left
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right,
                                cv2.BORDER_CONSTANT, value=0)

    # Normalize
    tensor = transforms.ToTensor()(padded)
    normalized = transforms.Normalize((0.1307,), (0.3081,))(tensor)
    return normalized.unsqueeze(0)  # shape: [1, 1, 28, 28]

# Main function to run prediction on custom digit folder
def main():
    model_path = "mnist_cnn.pth"
    digit_folder = "customdigits"
    digit_files = sorted([f for f in os.listdir(digit_folder) if f.endswith(".jpg")])

    model = MyNetwork()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    images = []
    predictions = []

    for file in digit_files:
        path = os.path.join(digit_folder, file)
        try:
            input_tensor = preprocess_custom_digit(path)
        except ValueError as e:
            print(e)
            continue

        with torch.no_grad():
            output = model(input_tensor)
            pred = torch.argmax(output, dim=1).item()
            predictions.append(pred)
            images.append(input_tensor.squeeze().numpy())

    # Plot predictions
    plt.figure(figsize=(10, 4))
    for i in range(len(images)):
        plt.subplot(2, 5, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(f"Pred: {predictions[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("custom_digit_predictions.png")
    plt.show()

if __name__ == "__main__":
    main()
