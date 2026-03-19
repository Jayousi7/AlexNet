
# Paper-Accurate AlexNet (Almost)

This repository aims to replicate the original 2012 AlexNet architecture in PyTorch, with a few necessary mathematical modifications to make it compatible with the `32x32` CIFAR-100 dataset instead of the massive `224x224` ImageNet dataset.

### Architecture Differences from the Original Paper:
* **Input Size:** Accepts `32x32` images rather than `224x224`.


* **First Convolutional Layer (`conv1`):** 
    * Kernel size reduced from `11x11` to `5x5`.
    * Stride reduced from `4` to `1`.
    * *Context:* A stride of 4 was necessary to downsample massive ImageNet photos, but applying that to a `32x32` image would instantly crush its spatial dimensions. Dropping the stride to 1 preserves the data for the deeper layers.


* **First Fully Connected Layer (`fc1`):** * Input features reduced from `256 * 6 * 6` to `256 * 3 * 3`.
    * *Context:* Because the starting image is much smaller, the final feature maps exiting the last max-pooling layer are `3x3` pixels instead of `6x6`.
## Model Size & Parameter Count

Because this architecture was adapted for smaller $32 \times 32$ images and 100 classes, the total parameter count is roughly **28.9 Million**, down from the original paper's ~60 Million. The massive reduction primarily comes from the smaller flattened tensor entering the first fully connected layer (`fc1`) and the smaller output layer (`fc3`).

Here is the exact mathematical breakdown of the learnable parameters (Weights + Biases) per layer:

| Layer | Shape / Configuration | Calculation | Parameters |
| :--- | :--- | :--- | :--- |
| **`conv1`** | $3 \rightarrow 96$, $5 \times 5$ kernel | $(3 \times 96 \times 5 \times 5) + 96$ | 7,296 |
| **`conv2`** | $96 \rightarrow 256$, $5 \times 5$ (groups=2) | $(48 \times 256 \times 5 \times 5) + 256$ | 307,456 |
| **`conv3`** | $256 \rightarrow 384$, $3 \times 3$ kernel | $(256 \times 384 \times 3 \times 3) + 384$ | 885,120 |
| **`conv4`** | $384 \rightarrow 384$, $3 \times 3$ (groups=2) | $(192 \times 384 \times 3 \times 3) + 384$ | 663,936 |
| **`conv5`** | $384 \rightarrow 256$, $3 \times 3$ (groups=2) | $(192 \times 256 \times 3 \times 3) + 256$ | 442,624 |
| **`fc1`** | $2304 \rightarrow 4096$ nodes | $(2304 \times 4096) + 4096$ | 9,441,280 |
| **`fc2`** | $4096 \rightarrow 4096$ nodes | $(4096 \times 4096) + 4096$ | 16,781,312 |
| **`fc3`** | $4096 \rightarrow 100$ classes | $(4096 \times 100) + 100$ | 409,700 |
| | | **Total Parameters:** | **~28.9 Million** |

*Note: The `groups=2` parameter in `conv2`, `conv4`, and `conv5` perfectly cuts the number of required weights in half for those layers, acting as a historically accurate homage to the original authors splitting their network across two 3GB GTX 580 GPUs.*

### What Remains 100% Authentic:
* The exact placement and hyperparameters of the **Local Response Normalization** (LRN).
* The overlapping **Max Pooling** strategy (`kernel_size=3`, `stride=2`).
* The GPU-splitting **grouped convolutions** (`groups=2`) on `conv2`, `conv4`, and `conv5`.
* The massive **4096-node** fully connected hidden layers with a 50% **Dropout** rate.

***

## Dataset & Augmentation Pipeline

To efficiently test the architecture without requiring the 138GB ImageNet archive, this implementation uses the **CIFAR-100** dataset (100 classes, `32x32` RGB images). The data augmentation pipeline heavily mimics the techniques described in the original 2012 paper, mathematically scaled down for the smaller resolution.

### Training Augmentations (Paper-Accurate)
To artificially enlarge the dataset and combat overfitting, the training pipeline applies several transformations on the fly:
* **Spatial Extraction:** Images are resized to `36x36`, and a random `32x32` patch is extracted. This is the scaled-down equivalent of the paper's famous `256` to `224` random crop technique.
* **Reflection:** A 50% chance of horizontal flipping.
* **Fancy PCA (Section 4.1):** A custom `FancyPCA` class implements the exact RGB pixel intensity alteration described by the authors. It performs Principal Component Analysis on the RGB pixel values and adds multiples of the found principal components, with magnitudes proportional to corresponding eigenvalues times a random Gaussian variable.

### 10-Crop Evaluation (Testing)
Following the paper's testing methodology, the evaluation pipeline does not use a single center crop.
* **The 10-Crop Technique:** The test image is resized to `36x36`. The pipeline extracts five `32x32` patches (the four corners and the center) as well as their horizontal reflections, creating 10 total images per original input.
* **`StackTenCrop` Class:** To maintain compatibility with Windows CPU multithreading (which cannot pickle `lambda` functions), a custom picklable class is used to normalize and stack these 10 crops into a single tensor before they are sent to the GPU.

### DataLoader Engineering
Because the 10-Crop evaluation multiplies the validation dataset by 10 during the forward pass, the `DataLoader` utilizes asymmetric batch sizes to prevent VRAM exhaustion:
* **Train Batch Size:** `128` (Maximizes GPU throughput during standard training).
* **Test Batch Size:** `32` (Since 10-crop multiplies this, exactly 320 patches are evaluated simultaneously during testing).

***

## Training Results & The Dying ReLU Problem

To fully evaluate the architecture, the model was trained twice to compare the original 2012 initialization against modern standards. 

### Run 1: The 2012 Paper Initialization (Failed)
* **Setup:** Weights initialized from a zero-mean Gaussian distribution with a standard deviation of 0.01. Biases in specific layers initialized to 1.
* **Result:** Catastrophic failure. The training and validation loss immediately flatlined at 4.605, and Top-1 accuracy stalled at exactly 1.0% (random guessing for 100 classes).
* **The "Why" (Dying ReLUs):** The hardcoded initialization from 2012 is highly unstable by modern standards, especially when adapted to smaller datasets like CIFAR-100. The aggressive initial weights caused massive gradient swings in the very first epoch, pushing the neuron weights into negative numbers. Because the ReLU activation function outputs a flat `0` for any negative input, the gradients instantly became zero, permanently "killing" the network's ability to learn.

### Run 2: Modern PyTorch Initialization (Success)
* **Setup:** Removed the paper's hardcoded weight initialization, allowing PyTorch to use its mathematically stable default (Kaiming/He uniform initialization).
* **Result:** The network successfully woke up, gradients flowed properly, and the model converged as expected, proving the underlying architecture is still fundamentally sound when properly initialized.

***

**Note:** The paper's initialization was not used in the final model

#### **How to Run the Code**
1. Clone the repository and navigate to the directory:

        git clone https://github.com/Jayousi7/AlexNet.git
        cd AlexNet


2. Create and activate a virtual environment (Recommended):

   - Windows:

          python -m venv .venv
          .venv\Scripts\activate

   - Linux/Mac:

         python3 -m venv .venv
         source .venv/bin/activate

3. Install the dependencies:

        pip install -r requirements.txt

(Note: If you want to train on a GPU, ensure you install the correct PyTorch binaries for your specific CUDA version from the official PyTorch website before running this command).

4. Start the training loop:

       python training.py



## Model Visualization (ONNX & Netron)

This repository includes the ability to export the trained PyTorch model to the Open Neural Network Exchange (`.onnx`) format. 

By generating the `alexnet.onnx` file, you can easily visualize the entire computational graph, inspect the tensor dimensions at every layer, and verify the `groups=2` convolutional splits using [Netron](https://netron.app/). 

**To export the model:**
```bash
# Ensure your model has finished training and saved the .pth weights
python export_onnx.py
```
Once generated, simply upload the `alexnet.onnx` file to the Netron web app for a fully interactive 3D map of the architecture.

## References & Acknowledgments
* **Original Publication:** Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. Advances in Neural Information Processing Systems.
* **Historical Source Code:** The original AlexNet source code and historical context provided by the [Computer History Museum](https://computerhistory.org/blog/chm-releases-alexnet-source-code/).
* **Original Repository:** The preserved original code repository can be found [here](https://github.com/computerhistory/AlexNet-Source-Code).

***


