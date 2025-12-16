import argparse
import torch
import os
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from src.models.bert import BertForSequenceClassificationWithPatience
from src.models.llama import LlamaForSequenceClassificationWithPatience
from src.models.albert import AlbertForSequenceClassificationWithPatience
from src.models.distilbert import DistilBertForSequenceClassificationWithPatience
from src.models.gpt2 import GPT2ForSequenceClassificationWithPatience
from src.dataset.dataset import get_datasets
from src.training.trainer import get_huggingface_trainer
from transformers import AutoConfig
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def train(model, tokenizer, dataset_name, output_dir, num_epochs, batch_size, learning_rate, device):
    # Freeze all layers except the classifier
    # for param in model.bert.parameters():
    #     param.requires_grad = False
    # for param in model.albert.parameters():
    #     param.requires_grad = False
    # for param in model.llama.parameters():
    #     param.requires_grad = False
        
    # Load datasets
    train_dataset, val_dataset, _ = get_datasets(dataset_name, tokenizer)

    # Get Hugging Face Trainer
    trainer = get_huggingface_trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=output_dir,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    # Train and evaluate
    trainer.train()
    trainer.evaluate()

def inference(model, tokenizer, dataset_name, patience, device, args):

    # Load test dataset
    _, _, test_dataset = get_datasets(dataset_name, tokenizer)

    # Initialize metrics
    all_predictions_with_rejection = []
    all_labels_with_rejection = []

    all_predictions = []
    all_labels = []
    rejected_count = 0
    total_samples = len(test_dataset)
    total_layers = 0

    # Example inference logic
    model.eval()
    for i, sample in enumerate(tqdm(test_dataset, desc="Inference Progress", ncols=100)):
        input_ids = sample['input_ids'].unsqueeze(0).to(device)
        attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
        label = sample['labels'].item()

        # Forward pass
        with torch.no_grad():
            logits_per_layer = model(input_ids=input_ids, attention_mask=attention_mask)['logits']

        # Early exit logic
        predictions, rejected, pre_index = model.early_exit(logits_per_layer)

        if rejected:
            rejected_count += 1

            # ###
            # with open("rejected_samples.txt", "a") as f:
            #     f.write(f"Sample {i} rejected at layer {pre_index}:\n")
            #     f.write(f"Text: {sample['text']}\n")
            #     f.write(f"Label: {label}\n")
            #     f.write(f"Predictions: {predictions}\n")
            #     f.write("-"*20 + "\n")
        else:
            all_labels_with_rejection.append(label)
            all_predictions_with_rejection.append(predictions.item())
            
        all_labels.append(label)
        all_predictions.append(predictions.item())

        total_layers += pre_index

    # Calculate metrics
    accuracy = accuracy_score(all_labels_with_rejection, all_predictions_with_rejection)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels_with_rejection, all_predictions_with_rejection, average='weighted')
    speedupratio = 1 -  total_layers / (total_samples*model.config.num_hidden_layers)

    accuracy_all = accuracy_score(all_labels, all_predictions)
    precision_all, recall_all, f1_all, _ = precision_recall_fscore_support(all_labels, all_predictions, average='weighted')

    # Print metrics
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Speedup ratio: {speedupratio:.4f}")
    print(f"Rejected samples: {rejected_count}/{total_samples} ({(rejected_count / total_samples) * 100:.2f}%)")
    print("-"*20)
    print(f"Accuracy: {accuracy_all:.4f}")
    print(f"Precision: {precision_all:.4f}")
    print(f"Recall: {recall_all:.4f}")
    print(f"F1 Score: {f1_all:.4f}")

    # Write metrics to a file
    output_file = os.path.join(args.output_dir, f"patience_{patience}.txt")
    with open(output_file, "w") as f:
        f.write(f"My method resutls:\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write(f"Speedup ratio: {speedupratio:.4f}\n")
        f.write(f"Rejected samples: {rejected_count}/{total_samples} ({(rejected_count / total_samples) * 100:.2f}%)\n")
        f.write(f"-"*20 + "\n")
        f.write(f"without rejection results:\n")
        f.write(f"Accuracy: {accuracy_all:.4f}\n")
        f.write(f"Precision: {precision_all:.4f}\n")
        f.write(f"Recall: {recall_all:.4f}\n")
        f.write(f"F1 Score: {f1_all:.4f}\n")


def rename_checkpoints(output_dir):
    """
    Rename checkpoint folders in the given output directory.
    Example: Rename 'checkpoint-xx' to 'checkpoint_epoch_xx'.
    """
    for folder_name in os.listdir(output_dir):
        if folder_name.startswith("checkpoint-"):
            old_path = os.path.join(output_dir, folder_name)
            new_folder_name = "best_checkpoint"
            new_path = os.path.join(output_dir, new_folder_name)
            os.rename(old_path, new_path)
            print(f"Renamed {old_path} to {new_path}")

def main():
    parser = argparse.ArgumentParser(description="Train or inference with PatienceModel.")
    parser.add_argument("--train", action="store_true", help="Run training.")
    parser.add_argument("--inference", action="store_true", help="Run inference.")
    parser.add_argument("--dataset_name", type=str, required=True, help="Name of the dataset folder under `data/`.")
    parser.add_argument("--model_name", type=str, default="bert-base-uncased", help="Pretrained model name.")
    parser.add_argument("--num_classes", type=int, default=2, help="Number of output classes.")
    parser.add_argument("--patience", type=str, default="3,4,5", help="Patience for early exit.")
    parser.add_argument("--num_epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training.")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate for training.")
    args = parser.parse_args()
    # args.output_dir = os.path.join("outputs", args.dataset_name, args.model_name)
    args.output_dir = os.path.join("outputs", "lossincrease", args.dataset_name, args.model_name)
    # args.output_dir = os.path.join("outputs", "lossdecrease", args.dataset_name, args.model_name)
    os.makedirs(args.output_dir, exist_ok=True)
    print(args)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dicts = {
        "bert-base-uncased":BertForSequenceClassificationWithPatience,
        "bert-large-uncased":BertForSequenceClassificationWithPatience,
        "distilbert-base-uncased":DistilBertForSequenceClassificationWithPatience,
        "meta-llama/Llama-3.2-1B":LlamaForSequenceClassificationWithPatience,
        "albert/albert-base-v2":AlbertForSequenceClassificationWithPatience,
        "gpt2":GPT2ForSequenceClassificationWithPatience,
    }

    if args.train:
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        if args.model_name in ["meta-llama/Llama-3.2-1B", "gpt2"]:
            tokenizer.pad_token = tokenizer.eos_token
        config = AutoConfig.from_pretrained(args.model_name, num_labels=args.num_classes)
        config.patience = args.patience
        model = model_dicts[args.model_name](config).to(device)
        train(model, tokenizer, args.dataset_name, args.output_dir, args.num_epochs, args.batch_size, args.learning_rate, device)
        rename_checkpoints(args.output_dir)

    if args.inference:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        if args.model_name in ["meta-llama/Llama-3.2-1B", "gpt2"]:
            tokenizer.pad_token = tokenizer.eos_token
        model = model_dicts[args.model_name].from_pretrained(os.path.join(args.output_dir, "best_checkpoint")).to(device)
        patiences = [int(p) for p in args.patience.split(",")]
        for p in patiences:
            print(f"Running inference with patience: {p}")
            model.set_patience(p)
            inference(model, tokenizer, args.dataset_name, p, device, args)

if __name__ == "__main__":
    main()