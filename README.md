# 🧠 MPI-Handwritten-Digit-Classifier

A parallel and distributed machine learning pipeline for handwritten digit recognition using the MNIST dataset, powered by **MPI (Message Passing Interface)** with **mpi4py** and **PyTorch** in Python. This project demonstrates how distributed processes can collaboratively train a shared model using **data parallelism** and synchronized gradient updates.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-orange)
![MPI](https://img.shields.io/badge/MPI-mpi4py-informational)

---

## 🚀 Overview

Training large-scale models can be time-consuming. This project leverages parallel and distributed computing to speed up training of a **Multi-Layer Perceptron (MLP)** on the **MNIST handwritten digits dataset**. Multiple MPI processes train on partitions of the data, synchronizing gradients using **Allreduce**, resulting in efficient training and consistent model updates across nodes.

---

## 🧩 Features

- ✅ Parallel training using `mpi4py` with MPI
- ✅ Multi-process data loading and gradient synchronization
- ✅ MNIST dataset integration via `torchvision`
- ✅ Visualization of training loss and test accuracy
- ✅ Model evaluation and predictions
- ✅ Final test accuracy: **93.75%**

---

## 📁 Project Structure

```bash
MPI-Handwritten-Digit-Classifier/
├── data_loader.py         # Loads and partitions MNIST dataset
├── model.py               # Defines the MLP architecture
├── train_mpi.py           # Main training script using MPI
├── evaluate.py            # Evaluate model performance on test data
├── plot_metrics.py        # Plots loss curve and accuracy bar chart
├── loss_log.json          # (Generated) Training loss per epoch
├── model_mpi.pth          # (Generated) Saved trained model
├── README.md              # You are here!
```
---

## 🛠️ Tools & Libraries Used

- **Python 3.13**

- **PyTorch** – Deep learning framework

- **mpi4py** – MPI for Python

- **Torchvision** – For MNIST dataset loading

- **Matplotlib** – For visualizations

- **VS Code** – Development environment

- **MS-MPI** – For managing MPI processes (on Windows)
  
---

## 📦 Dataset
- **MNIST** – 70,000 grayscale images (28x28 pixels) of handwritten digits (0–9)

  - 60,000 for training

  - 10,000 for testing

- Automatically downloaded via torchvision.datasets.MNIST

- Training data is evenly split across MPI ranks

---

## ⚙️ How It Works
Each process (MPI rank):

- Loads a unique partition of the training data

- Trains the model independently

- Uses ```MPI.Allreduce()``` to synchronize gradients with all other ranks
  
- Only Rank 0 saves the trained model and logs

---

## 📈 Results

### ✅ **Accuracy**

- Test Accuracy: **93.75%**

<img width="400" height="500" alt="image" src="https://github.com/user-attachments/assets/de8e07da-c900-450a-a355-c91f001e1127" />


### 📉 **Loss Curve**

<img width="800" height="500" alt="image" src="https://github.com/user-attachments/assets/6620855c-9e45-4a78-a516-3dc60080d66f" />

### 🔍**Sample Predictions**

<img width="450" height="256" alt="image" src="https://github.com/user-attachments/assets/d6ec3bbe-4bbd-495e-b525-2e6e845e416e" />

---

## ▶️ Running the Project

### 📦 Prerequisites

Make sure you have the following installed:

- Python 3.13+
- `mpi4py`
- `torch`
- `torchvision`
- `matplotlib`
- Microsoft MPI (Windows) or OpenMPI (Linux/macOS)

Install required Python packages:

```bash
pip install torch torchvision matplotlib mpi4py
```

### ⚡ Run Training with MPI

Run the following command to start training with 4 parallel MPI processes:

```bash
mpiexec -n 4 python train_mpi.py
```
This will:

- Launch 4 MPI processes

- Train on distributed data

- Synchronize gradients using Allreduce

- Save the model (model_mpi.pth) and loss log (loss_log.json) by Rank 0
  

### 📊 Evaluate the Model

After training, evaluate the model on the test set:

```bash
python evaluate.py
```

### 📉 Plot Metrics

To visualize training loss and test accuracy:
```bash
python plot_metrics.py
```

## 📚 Learnings & Conclusion

- ✅ Implemented parallelized training with mpi4py

- ✅ Learned efficient model synchronization via Allreduce

- ✅ Achieved significant speedup and better resource efficiency

- ✅ Demonstrated collaborative training with distributed processes

*🔎 "Distributed training with MPI can drastically improve training time and resource utilization, especially for large-scale machine learning models."*

---

## 📬 **Contact**

Email: umymashahzad02@gmail.com

LinkedIn: https://www.linkedin.com/in/umyma-shahzad

---
## ⭐ Keywords

MPI · Parallel Training · MNIST · PyTorch · mpi4py · Distributed ML · Multi-Layer Perceptron · Python · Handwritten Digit Recognition · Data Parallelism

---
## **⭐ Don't forget to star the repo if you like it!**
