import torch
from torch import nn
from transformers import AlbertModel, AlbertPreTrainedModel

class AlbertForSequenceClassificationWithPatience(AlbertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.patience = config.patience
        self.albert = AlbertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifiers = nn.ModuleList([
            nn.Linear(config.hidden_size, self.num_labels)
            for _ in range(config.num_hidden_layers)
        ])
        self.init_weights()

    def set_patience(self, patience):
        self.patience = patience
        print(f"Patience set to: {self.patience}")

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        outputs = self.albert(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, output_hidden_states=True)
        hidden_states = outputs.hidden_states[1:]  # Skip embedding layer
        logits_per_layer = [classifier(self.albert.pooler(self.dropout(hidden))) for hidden, classifier in zip(hidden_states, self.classifiers)]

        if labels is not None:
            loss = self.compute_loss(logits_per_layer, labels)
            return {"loss": loss, "logits": logits_per_layer}
        return {"logits": logits_per_layer}

    def compute_loss(self, logits_per_layer, labels):
        loss_fct = nn.CrossEntropyLoss()
        total_loss = 0
        for logits in logits_per_layer:
            # print(logits.shape)
            # print(labels)
            # print(labels.shape)
            
            if labels.dim() > 1:  # Ensure labels are 1D
                labels = labels.squeeze(-1)
            total_loss += loss_fct(logits[:,-1,:], labels)
        # exit()
        return total_loss / len(logits_per_layer)

    def early_exit(self, logits_per_layer):
        consecutive_agreements = 0
        last_prediction = None

        for idx, logits in enumerate(logits_per_layer):
            prediction = torch.argmax(logits[:,-1,:], dim=-1)
            if last_prediction is not None and torch.equal(prediction, last_prediction):
                consecutive_agreements += 1
                if consecutive_agreements >= self.patience:
                    return prediction, False, idx + 1  # Return prediction and not rejected
            else:
                consecutive_agreements = 1
            last_prediction = prediction

        return last_prediction, True, len(logits_per_layer)  # Return last prediction and rejected