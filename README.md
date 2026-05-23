# SpikeVision-SNN

**Event-based Spiking Neural Network (SNN) for real-time gesture recognition**

This repository contains a 3-layer Convolutional SNN to process asynchronous temporal data from the **IBM DVS128 Gesture Dataset**. By utilizing Leaky Integrate-and-Fire (LIF) dynamics, surrogate gradient descent, and L1 spike regularization, this network enforces biological sparsity to efficiently classify complex spatiotemporal patterns.

**Author:** Rudraneel Shee | B.Tech Engineering Physics, IIT Patna

---

## Network Architecture

The core model (`GestureCSNN`) is a 3-layer hybrid Convolutional Spiking Neural Network:

* **Staggered Leaky Integrate-and-Fire (LIF) Dynamics:** Utilizes LIF neurons with progressive membrane decay ($\beta$) factors (0.7 $\rightarrow$ 0.85 $\rightarrow$ 0.95). This is to enable the early spatial layers to react rapidly to transient DVS polarity changes, while deeper layers maintain longer temporal memory to understand the full context of a 50-frame gesture
* **Surrogate Gradient Descent:** Bypasses the mathematically non-differentiable nature of discrete spike generation (the Heaviside step function) by applying a Fast Sigmoid surrogate gradient ($slope=50$) during the backward pass. This allows standard Backpropagation Through Time (BPTT) across temporal limits.
* **Hierarchical Spatial Compression:** Processes 64x64 spatial grids through 5x5 Convolutional blocks along with Max-Pooling. This allows us to compresses the high-dimensional, sparse event matrices into dense, 32-channel latent representations prior to flattening.
* **Temporal Rate Coding:** Discards traditional continuous softmax probabilities in favor of biologically plausible rate coding. The final layer consists of 11 linear output neurons, and the network's prediction is derived by integrating the discrete spike trains across all 50 time steps and selecting the maximum accumulated voltage
* **Pre-Classification Dropout:** Applies a strict 20% spatial dropout exclusively to the flattened tensor before the final dense layer, preventing the co-adaptation of deep spatiotemporal features without disrupting the early-stage geometric filters

---

## Optimization & Training

Training pipeline:

* **Adam Optimization with Weight Decay:** The network is optimized using the Adam algorithm ($lr = 5 \times 10^{-4}$). To prevent the exploding gradients common in deep SNNs and to softly penalize large synaptic weights, an $L_2$ weight decay of $10^{-3}$ is applied.
* **Dynamic Learning Rate Scheduling:** Utilizes a `ReduceLROnPlateau` scheduler monitoring the validation accuracy. If the validation metric stagnates for 3 consecutive epochs, the learning rate is halved ($factor = 0.5$), allowing the network to settle into local minima without oscillating.
* **Dual-Objective Loss Function:** The network minimizes a composite loss function. The primary objective is a Cross-Entropy Count Loss evaluated against the integrated spike trains. This is coupled with a global $L_1$ sparsity penalty ($10^{-5}$) that taxes every spike fired across the network, forcing energy-efficient feature extraction.

---

## Features

* **Neuromorphic Vision:** Bypasses standard static RGB frames to process asynchronous event-based camera data (DVS) across 50 discrete time steps,  mapping spatial convolutions to temporal membrane dynamics
* **Biological Sparsity:** Implements a custom L1 spike penalty within the loss function to constrain global firing rates. This enforces biological sparsity, mitigating overfitting and forcing the network to extract robust features rather than memorizing background sensor noise
* **Deterministic Optimization:** Locked random seed initialization to ensure reproducible weights and stable baseline benchmarking of accuracy
* **Interactive CLI Visualizer:** Includes a custom terminal-based visualization tool to watch the SNN process and classify raw DVS events.

---

## Performance & Benchmarks

* **Peak Accuracy:** 89.02%
* **Temporal Resolution:** 50 Time Steps
* **Hardware:** NVIDIA RTX 5050 (CUDA)

### Training Convergence
![Training Loop Output](media/Accuracy.png)

*(Raw terminal output demonstrating stable loss reduction and validation accuracy climbing to 89.02%)*

### Confusion Matrix
![SNN Confusion Matrix](media/confusion_matrix.png)

---

## Installation & Setup

**1. Clone the repository:**
```bash
git clone https://github.com/EigenRudra/SpikeVision-SNN.git
cd SpikeVision-SNN
```
**2. Install dependencies:**
```bash
pip install -r requirements.txt
```
> _Note: Requires PyTorch with CUDA support for optimal training speeds_

**3. Dataset Configuration:**
The scripts use the `tonic` library, which will attempt to automatically download the IBM DVS128 Gesture dataset. However, IBM's hosting servers frequently block automated downloads. 

If you receive an `HTTP 403: Forbidden` or timeout error:
1. Download the dataset archives manually from the following:
   * [Train Set](https://figshare.com/ndownloader/files/38022171)
   * [Test Set](https://figshare.com/ndownloader/files/38020584)
2. Create the exact folder structure `data/DVSGesture/` in the root of this repository.
3. Place both of the downloaded files directly into the `data/DVSGesture/` folder.
4. Run the script again; `tonic` will detect the local files in the subfolder and process them safely.

---

## Usage

### Training the network
To train the baseline model from scratch and view the model's accuracy, run:
```bash
python src/train.py
```

### Generating the Confusion Matrix
To evaluate the saved model.pth across the entire 264-video test set:
```bash
python src/confusion.py
```

### Visualizer
To view gestures and watch the network's frame-by-frame predictions:
```bash
python src/viz.py
```
#### Real-Time Inference Demos:
The visualizer tracks the accumulation of spatial events over 50 time steps. Red pixels represent positive DVS polarity spikes, and blue pixels represent negative polarity spikes.

**Complex Spatiotemporal Patterns**

![Air Guitar and Drums](media/DrumGuitar.gif)

*Classifying Air Guitar vs. Air Drums*

**Categorization & Noise**

![Rotations and Other](media/RotRightCWOther.gif)

*Classifying Right Arm CW vs. "Other"*

#### Analyzing Edge Cases:
Below, the network confuses a *Left Hand Wave* with a *Left Arm CW* rotation (left), compared to a successful *Wave* classification (right) optimization.

![Edge Case Confusion](media/LeftHand_CvsW.gif)

---
