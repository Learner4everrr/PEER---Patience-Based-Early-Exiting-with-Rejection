import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from datasets import Dataset as HFDataset
import torch.nn as nn

class CustomDataset(Dataset):
    def __init__(self, data, labels, tokenizer, max_length):
        self.data = data
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            "text": text,
        }



def load_tsv(file_path, is_test=False):
    data = pd.read_csv(file_path, sep='\t', header=None, encoding="utf-8")  # No header in the file
    print(data.head())

    if is_test and len(data.columns) == 4:
        labels = data.iloc[:, 1].tolist()  # First column is label
        texts = data.iloc[:, 3].tolist()  # Third column is text
    elif is_test:
        labels = data.iloc[:, 0].tolist()  # First column is label
        texts = data.iloc[:, 1].tolist()  # Second column is text
    else:
        labels = data.iloc[:, 1].tolist()  # Second column is label
        texts = data.iloc[:, 3].tolist()  # Third column is text

    return texts, labels

def get_datasets(dataset_name, tokenizer, max_length=128):
    base_path = os.path.join("src", "data", dataset_name)

    # Load train, val, and test datasets
    train_texts, train_labels = load_tsv(os.path.join(base_path, "train.tsv"))
    # print(train_texts[:10], train_labels[:10])  # Debugging line to check data loading
    # print("Train data loaded successfully.")
    # exit()
    val_texts, val_labels = load_tsv(os.path.join(base_path, "dev.tsv"))
    test_texts, test_labels = load_tsv(os.path.join(base_path, "test.tsv"), is_test=True)

    # Create Torch datasets
    train_dataset = CustomDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = CustomDataset(val_texts, val_labels, tokenizer, max_length)
    test_dataset = CustomDataset(test_texts, test_labels, tokenizer, max_length)

    return train_dataset, val_dataset, test_dataset
