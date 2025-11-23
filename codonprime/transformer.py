'''
@author: Xiaoyu Zhao @ UCSD
'''
import torch
import torch.nn as nn

class Transformer_Net(nn.Module):
    def __init__(self,
                 input_dim,
                 z_dim,
                 device,
                 num_layers=2,
                 num_heads=4,
                 ff_dim=256,
                 dropout=0.1,
                 max_seq_len=512):
        super(Transformer_Net, self).__init__()
        self.device = device
        self.z_dim = z_dim
        self.input_proj = nn.Linear(input_dim, z_dim)
        self.positional_encoding = self._generate_positional_encoding(max_seq_len, z_dim).to(device)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=z_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def _generate_positional_encoding(self, max_len, d_model):
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def forward_complete(self, x_embed, x_len, requires_grad=True):
        """
        Args:
            x_embed: (batch_size, seq_len, input_dim)
            x_len: list or tensor of sequence lengths (batch_size,)
        Returns:
            z: (batch_size, seq_len, z_dim)
        """
        batch_size, seq_len, _ = x_embed.size()
        x_proj = self.input_proj(x_embed)  # (batch_size, seq_len, z_dim)

        pos_embed = self.positional_encoding[:, :seq_len, :].expand(batch_size, -1, -1).to(x_proj.device)
        x_proj = x_proj + pos_embed


        # Create padding mask
        max_len = x_proj.shape[1]
        mask = torch.arange(max_len, device=x_proj.device).unsqueeze(0) >= x_len.to(x_proj.device).unsqueeze(1)

        z = self.transformer_encoder(x_proj, src_key_padding_mask=mask)
        return None, z





