import torch
from torch import nn
from transformers import DistilBertModel, DistilBertPreTrainedModel

class DistilBertForSequenceClassificationWithPatience(DistilBertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.patience = config.patience
        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(config.seq_classif_dropout)
        self.classifiers = nn.ModuleList([
            nn.Linear(config.hidden_size, self.num_labels)
            for _ in range(config.n_layers)
        ])
        self.init_weights()

    def set_patience(self, patience):
        self.patience = patience
        print(f"Patience set to: {self.patience}")

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.distilbert(input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # DistilBERT does not include embedding layer separately
        # print(f"Hidden states shape: {[hs.shape for hs in hidden_states]}")  # Debugging line
        logits_per_layer = [classifier(self.dropout(hidden[:, 0, :])) for hidden, classifier in zip(hidden_states, self.classifiers)]
        # print(f"Logits per layer shape: {[logits.shape for logits in logits_per_layer]}")  # Debugging line

        if labels is not None:
            loss = self.compute_loss(logits_per_layer, labels)
            return {"loss": loss, "logits": logits_per_layer}
        return {"logits": logits_per_layer}

    def compute_loss(self, logits_per_layer, labels):
        loss_fct = nn.CrossEntropyLoss()
        total_loss = 0
        for logits in logits_per_layer:
            total_loss += loss_fct(logits, labels)
        return total_loss / len(logits_per_layer)

    def early_exit(self, logits_per_layer):
        consecutive_agreements = 0
        last_prediction = None

        for idx, logits in enumerate(logits_per_layer):
            prediction = torch.argmax(logits, dim=-1)
            if last_prediction is not None and torch.equal(prediction, last_prediction):
                consecutive_agreements += 1
                if consecutive_agreements >= self.patience:
                    return prediction, False, idx + 1  # Return prediction and not rejected
            else:
                consecutive_agreements = 1
            last_prediction = prediction

        return last_prediction, True, len(logits_per_layer)  # Return last prediction and rejected