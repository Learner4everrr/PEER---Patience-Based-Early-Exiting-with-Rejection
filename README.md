# Patience Based Selective Classification

This project implements a patience-based selective classification model using PyTorch and the Hugging Face Transformers library. The model is designed to make predictions based on the outputs of multiple layers of a pre-trained transformer model, allowing for early exits based on prediction confidence.

## Project Structure

```
patience_based_selective_classification
├── src
│   ├── models
│   │   └── patience_model.py  # Contains the PatienceModel class
│   ├── datasets
│   │   └── dataset.py          # Handles dataset loading and preprocessing
│   ├── training
│   │   └── trainer.py          # Encapsulates the training logic
└── run.py                      # Entry point for the application
└── README.md                   # Documentation for the project
```

## Installation

To set up the project, ensure you have Python 3.6 or higher installed. Then, install the required packages using pip:

```bash
pip install torch transformers
```

## Usage

1. **Model Initialization**: The `PatienceModel` class can be initialized with a pre-trained model name, number of classes, and patience level.

2. **Dataset Preparation**: The dataset class in `dataset.py` should be used to load and preprocess your data. Ensure your data is in the expected format.

3. **Training**: Use the `Trainer` class in `trainer.py` to handle the training loop. This class will manage the optimization steps and validation.

4. **Running the Application**: Execute the `run.py` file to start the training process. This file serves as the main entry point for the application.