import torch
import torch.nn as nn


# Define the feature extractor for state inputs
class TransformerFeatureExtractor(nn.Module):
    def __init__(self, input_dim, output_dim=17, nhead=4, num_layers=2, dropout=0.1):
        super(TransformerFeatureExtractor, self).__init__()
        assert input_dim % nhead == 0, "input_dim must be divisible by nhead"
        self.embedding = nn.Linear(input_dim, input_dim)

        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.fc = nn.Linear(input_dim, output_dim)
        self.activation = nn.ReLU()  # Optional activation function

    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)  # Aggregate features across the sequence length
        x = self.fc(x)
        x = self.activation(x)  # Apply activation function
        return x
