# Computer Vision

A collection of PyTorch, computer vision, and deep learning experiments exploring neural networks, convolutional architectures, image classification, model optimization, interpretability, video data, and large language model fine-tuning.

## Overview

This repository contains Jupyter notebooks that document an applied learning journey through:

- MNIST and fashion-style image classification
- Custom multilayer perceptrons and convolutional neural networks
- PyTorch data loading, preprocessing, training, and evaluation
- Optuna hyperparameter tuning and pruning
- ResNet transfer learning and fine-tuning
- Model size and inference-time evaluation
- Saliency maps and Grad-CAM visual explanations
- OpenCV and MediaPipe video exploration
- Transformer tokenization and parameter-efficient fine-tuning concepts

## Notebook Guide

| Notebook | Work covered |
|---|---|
| [`notebooks/Pytorch.ipynb`](notebooks/Pytorch.ipynb) | Introduces PyTorch, MNIST ingestion, preprocessing, a custom wide-and-deep classifier, training, evaluation, and inference. |
| [`notebooks/Neural_Network.ipynb`](notebooks/Neural_Network.ipynb) | Builds and trains a custom multilayer perceptron, summarizes model structure, plots training loss, and explores Optuna tuning and an HMDB51 workflow. |
| [`notebooks/MNIST_CLASSIFIER.ipynb`](notebooks/MNIST_CLASSIFIER.ipynb) | Implements an MNIST classifier with reusable training/evaluation functions, accuracy tracking, learning curves, and Optuna hyperparameter search. |
| [`notebooks/CNN.ipynb`](notebooks/CNN.ipynb) | Covers convolutional architectures, modular CNN blocks, learning-rate scheduling, Optuna tuning, pruning and visualizations, ResNet transfer learning, model benchmarking, saliency maps, and Grad-CAM. |
| [`notebooks/Calisthenics.ipynb`](notebooks/Calisthenics.ipynb) | Explores HMDB51 video metadata with OpenCV, standardizes filenames, performs exploratory data analysis, and begins a calisthenics CNN/data pipeline. |
| [`notebooks/NLP_1.ipynb`](notebooks/NLP_1.ipynb) | Introduces Hugging Face transformer tokenization and records work toward PEFT approaches including LoRA and QLoRA fine-tuning. |

## Technical Highlights

### Image classification

The MNIST notebooks demonstrate the complete PyTorch workflow:

- Tensor and image transformations
- Training, validation, and test datasets
- Custom `nn.Module` architectures
- Cross-entropy loss and multiclass accuracy
- Training and evaluation loops
- Learning-curve visualization
- Model summaries with `torchinfo`

### Convolutional networks

The CNN notebook explores both custom and pretrained architectures. It includes configurable convolution blocks, optimizer and learning-rate experiments, Optuna-based architecture/training search, median pruning, and Optuna optimization and parameter-importance plots.

### Transfer learning and interpretability

A pretrained ResNet is used for transfer learning and fine-tuning. The notebook also compares model properties and visualizes decisions with:

- Saliency maps
- Gradient-weighted class activation mapping (Grad-CAM)
- Model size measurements
- Inference-time measurements
- Constraint-based and weight-based model scoring

Recorded benchmark output from the notebook shows the fine-tuned ResNet as substantially larger and slower than the custom CNN and pretrained ResNet baseline under the measured environment. These values are hardware-dependent.

### Video and movement analysis

The calisthenics work uses OpenCV and MediaPipe concepts to inspect video metadata and prepare movement-recognition data. The current notebook is exploratory and includes dataset-setup and filename-standardization work.

### Model tuning

Optuna is used to search learning rates, weight decay, layer depth, filter counts, and kernel sizes. The CNN tuning run recorded the following best trial:

```text
n_layers: 2
learning rate: 0.06351221010640701
weight decay: 0.008471801418819975
kernel sizes: 3, 3
filter counts: 113, 83
```

This result is from a notebook run and should be interpreted as an experiment-specific result rather than a universal optimum.

## Repository Structure

```text
Computer-Vision/
├── notebooks/
│   ├── Pytorch.ipynb
│   ├── Neural_Network.ipynb
│   ├── MNIST_CLASSIFIER.ipynb
│   ├── CNN.ipynb
│   ├── Calisthenics.ipynb
│   └── NLP_1.ipynb
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Environment Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/T-droid-Ollila/Computer-Vision.git
cd Computer-Vision

python -m venv venv
source venv/bin/activate
# Windows: venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip install jupyter
```

Additional libraries used by selected notebooks may need to be installed separately:

```bash
pip install opencv-python mediapipe pandas pillow scikit-image transformers datasets peft
```

GPU acceleration is optional. The notebooks detect CUDA when available and otherwise continue on CPU.

## Running the Notebooks

Start Jupyter from the repository root:

```bash
jupyter notebook
```

Open an individual notebook under `notebooks/` and run the cells. Because some notebooks were developed in Colab or local Windows environments, paths and credentials may need to be adjusted.

## Dataset and Environment Notes

- MNIST is downloaded automatically by the torchvision dataset API.
- `CNN.ipynb` includes pretrained ResNet weights and may download model assets on first use.
- `Calisthenics.ipynb` expects HMDB51 video and annotation directories. The original notebook also contains an environment-specific Windows dataset path.
- `Neural_Network.ipynb` contains Colab mount instructions for accessing HMDB51 through Google Drive.
- `NLP_1.ipynb` uses Hugging Face models and therefore requires internet access and, where applicable, authentication or downloaded model assets.

Hardware, package versions, and dataset availability may affect notebook execution and benchmark results.

## License

This project is licensed under the [MIT License](LICENSE).
