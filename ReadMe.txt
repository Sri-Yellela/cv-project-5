# Project 5 — MNIST Digit Recognition and Deep Network Analysis
Sri Yellela  
project 5

Project Overview
This project builds, trains, analyzes, and experiments with convolutional neural networks (CNNs) for digit recognition on the MNIST dataset. It also extends the learned features to recognize Greek letters through transfer learning, and experiments with various architectural changes to improve performance.



Environment Setup
-Operating System:** Windows 11
-IDE: Visual Studio Code + Overleaf for LaTeX report
-Python Version:** 3.12
-Packages Used:
  - torch 2.7.0
  - torchvision 0.22.0
  - numpy
  - matplotlib
  - opencv-python


How to Run Each Part

1. Train MNIST Network

train_mnist.py

- Saves the model to `/models/mnist_model.pth`
- Plots training/testing loss over epochs

2. Evaluate on MNIST Test Set

test_mnist.py

- Loads the trained network and evaluates on first 10 test samples.
- Prints predicted outputs and displays prediction grid.

3. Predict Custom Handwritten Digits

predict_custom_digits.py

- Requires 10 handwritten digit images (digit0.jpg to digit9.jpg) inside /custom_digits
- Outputs predictions and displays results.

4. Analyze Network Filters

analyze_network.py

- Loads the trained model.
- Visualizes first-layer filters.
- Applies filters to sample input and plots activation results.

5. Transfer Learning on Greek Letters

transfer_greek.py

- Requires Greek training and test sets inside /data/greek_trai and /data/greek_test.
- Fine-tunes the last layer to classify α, β, and γ.
- Plots Greek training loss.

6. Architecture Experimentation

experiment_runner.py

- Runs systematic experiments across different hyperparameters.
- Outputs accuracy results across all experiments.
- Plots graphs comparing Conv filters, kernel size, FC size, batch size, and dropout rate.



Extensions Included
- Interactive file dialogs for image selection.
- Visualization of convolutional filters and activations.
- Transfer learning and fine-tuning for new tasks (Greek letters).
- Automated experiment runner testing multiple network architectures.
- Full project report generated using LaTeX.



Notes
- Greek letter examples used in training were cropped, resized, and inverted to match MNIST style.
- For custom digits, white digits on black background were maintained to ensure compatibility with MNIST-trained model.







Acknowledgments
- PyTorch Documentation
- Torchvision
- Course-Provided Materials




# End of README

