Final Project
===

Implementation of a CNN
---

By: BARBAUD Malo, NASSIET-COMBE Anne-Amélie, DOVHAN Nikita

Introduction
===

In this project we are going to explore an implementation of a CNN to evaluate production defects of hot rolled steel.

Why is this important?
---

Thanks to a CNN it is possible to develop an evaluation system that would perform quality-control analysis continuously on the steel produced. This would allow to catch potential defects early with less human intervention required, as well as potentially find more defects, thus increasing the product's value for the final customer.

Data
===

In order to develop this project we have used a ready dataset from Kaggle - [*NEU Surface Defect Database*](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database). This database contains photos of production defects of hot-rolled steel that is labeled by the type of defect. The dataset is already split into a training and validation set. The available classes are:

* crazing
* inclusion
* patches
* pitted_surface
* rolled-in_scale
* scratches

There are a total of 1800 samples, 1440 for training and 360 for validation which is sufficient for our training goals.

Model
===

We have opted for a Convolutional Neural Network thanks to its ability to recognise patters in images.

1. 128x128 -> 64x64
  - 2D Convolution: 3 input channels to 32 output channels, 3x3 kernel, padding 1. Detects low-level edges and basic patterns.
  - Batch Normalization: Normalizes activations across 32 channels to stabilize training.
  - ReLU Activation: Applies non-linearity (`max(0, x)`).
  - Max Pooling: 2x2 window with stride 2, reducing spatial dimensions from 128x128 to 64x64.

2. 64x64 -> 32x32
  - 2D Convolution: 32 input channels to 64 output channels, 3x3 kernel, padding 1.
  - Batch Normalization: Normalizes activations across 64 channels.
  - ReLU Activation: Applies non-linearity.
  - Max Pooling: 2x2 window with stride 2, reducing spatial dimensions from 64x64 to 32x32.

3. 32x32 -> 16x16
  - 2D Convolution: 64 input channels to 128 output channels, 3x3 kernel, padding 1.
  - Batch Normalization: Normalizes activations across 128 channels.
  - ReLU Activation: Applies non-linearity.
  - Max Pooling: 2x2 window with stride 2, reducing spatial dimensions from 32x32 to 16x16.

4. 16x16 -> 8x8
  - 2D Convolution: 128 input channels to 256 output channels, 3x3 kernel, padding 1.
  - Batch Normalization: Normalizes activations across 256 channels.
  - ReLU Activation: Applies non-linearity.
  - Max Pooling: 2x2 window with stride 2, reducing spatial dimensions from 16x16 to 8x8.

Training
===

We train models using Adam optimizer with 1e-3 step per iteration for 10 epochs.
![](readme_images/training_quality.png)

Evaluation
===

Test Accuracy: 0.9167

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **crazing** | 1.0000 | 1.0000 | 1.0000 | 60 |
| **inclusion** | 0.8000 | 0.8000 | 0.8000 | 60 |
| **patches** | 0.9836 | 1.0000 | 0.9917 | 60 |
| **pitted_surface** | 0.8167 | 0.8167 | 0.8167 | 60 |
| **rolled-in_scale** | 1.0000 | 0.9833 | 0.9916 | 60 |
| **scratches** | 0.9000 | 0.9000 | 0.9000 | 60 |
| **accuracy** | | | **0.9167** | **360** |
| **macro avg** | 0.9167 | 0.9167 | 0.9167 | 360 |
| **weighted avg** | 0.9167 | 0.9167 | 0.9167 | 36 |

![](readme_images/confusion_matrix.png)

![](readme_images/examples.png)
