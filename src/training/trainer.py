from transformers import Trainer, TrainingArguments

def get_huggingface_trainer(model, train_dataset, val_dataset, output_dir, num_epochs, batch_size, learning_rate):
    """
    Returns a Hugging Face Trainer instance configured with the given parameters.

    Args:
        model: The model to be trained.
        train_dataset: The training dataset.
        val_dataset: The validation dataset.
        output_dir: Directory to save model checkpoints and logs.
        num_epochs: Number of training epochs.
        batch_size: Batch size for training and evaluation.
        learning_rate: Learning rate for the optimizer.

    Returns:
        A configured Hugging Face Trainer instance.
    """
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=learning_rate,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        save_total_limit=1,
        load_best_model_at_end=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    return trainer