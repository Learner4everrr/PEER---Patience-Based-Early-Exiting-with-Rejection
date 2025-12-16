import torch
from torch import nn
from transformers import ViTModel, ViTPreTrainedModel

class ViTForImageClassificationWithPatience(ViTPreTrainedModel):
    def __init__(self, config, args):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.patience = config.patience
        self.vit = ViTModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifiers = nn.ModuleList([
            nn.Linear(config.hidden_size, self.num_labels)
            for _ in range(config.num_hidden_layers)
        ])
        self.init_weights()

        # if args.dataset_name in ["pneumoniamnist", "tissuemnist", "chestmnist", "organamnist", "breastmnist"]:
        #     config.num_channels = 1
        #     # 修改 patch embedding 层，使其接受单通道输入
        #     original_conv1 = self.vit.embeddings.patch_embeddings.projection

        #     self.vit.embeddings.patch_embeddings.projection = nn.Conv2d(
        #         in_channels=1,  # 改为单通道输入
        #         out_channels=original_conv1.out_channels,  # 768，保持不变
        #         kernel_size=original_conv1.kernel_size,
        #         stride=original_conv1.stride,
        #         padding=original_conv1.padding,
        #         bias=original_conv1.bias is not None
        #     )

        #     # 重新初始化权重
        #     nn.init.kaiming_normal_(
        #         self.vit.embeddings.patch_embeddings.projection.weight, 
        #         mode='fan_out', 
        #         nonlinearity='relu'
        #     )

        #     self.vit.embeddings.patch_embeddings.num_channels=1
        #     self.vit.embeddings.patch_embeddings.projection.num_channels=1
        #     self.vit.embeddings.num_channels = 1

        #     config.num_channels = 1
        #     self.vit.config.num_channels = 1
        #     self.config.num_channels = 1
            
        #     self.vit.num_channels = 1

    def set_patience(self, patience):
        self.patience = patience
        print(f"Patience set to: {self.patience}")

    def forward(self, pixel_values, labels=None):
        outputs = self.vit(pixel_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states[1:]  # Skip embedding layer
        logits_per_layer = [classifier(self.dropout(hidden[:, 0, :])) for hidden, classifier in zip(hidden_states, self.classifiers)]
    
        if labels is not None:
            loss = self.compute_loss(logits_per_layer, labels)
            return {"loss": loss, "logits": logits_per_layer, "features": {"pixel_values": pixel_values, "labels": labels}}
        return {"logits": logits_per_layer, "features": {"pixel_values": pixel_values}}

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