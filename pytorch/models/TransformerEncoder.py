import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import os
from pytorch.models.ClassificationModel import ClassificationModel
from pytorch.models.transformer.Models import Encoder
from datetime import datetime, timedelta
import numpy as np
from pytorch.utils.legacy_compat import install_legacy_pickle_compat

class TransformerEncoder(ClassificationModel):
    def __init__(self, in_channels=13, len_max_seq=100,
            d_word_vec=512, d_model=512, d_inner=2048,
            n_layers=6, n_head=8, d_k=64, d_v=64,
            dropout=0.2, nclasses=6, response=None, pooling="attention", doy_start=0,
            pe_mode='thermal_hybrid', pe_combine='add'):

        self.doy_start = int(doy_start)
        self.response = response
        self.d_model = d_model
        self.pooling = pooling
        self.pe_mode = pe_mode
        self.pe_combine = pe_combine
        super(TransformerEncoder, self).__init__()

        if d_model % n_head != 0:
            raise ValueError(f"hidden_dims ({d_model}) must be devidable by n_heads ({n_head}).")
        if pooling not in ("max", "mean", "attention"):
            raise ValueError(f"unknown pooling: {pooling}")

        self.inlayernorm = nn.LayerNorm(in_channels)
        self.convlayernorm = nn.LayerNorm(d_model)
        self.outlayernorm = nn.LayerNorm(d_model)

        #self.inconv = torch.nn.Conv1d(in_channels, d_model, 1)
        self.inconv = nn.Sequential(
            nn.Conv1d(in_channels, d_model, 1), nn.GELU(),
            nn.Conv1d(d_model, d_model, 1))
        #self.inconv_bn = nn.BatchNorm1d(d_model) #keep for later adjustments
        self.encoder = Encoder(
            n_src_vocab=None, len_max_seq=len_max_seq,
            d_word_vec=d_word_vec, d_model=d_model, d_inner=d_inner,
            n_layers=n_layers, n_head=n_head, d_k=d_k, d_v=d_v,
            dropout=dropout, pe_combine=pe_combine)

        self.outlinear = nn.Linear(d_model, nclasses, bias=True)

        if pooling == "attention":
            self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * (d_model ** -0.5))

    def _logits(self, x, doy, thermal = None, mask=None):

        # b,d,t - > b,t,d
        x = x.transpose(1,2)
        device = x.device

        if mask is None:
            raise ValueError("no mask defined")
        mask = mask.to(device)

        #x = self.inlayernorm(x)
        x = self.inconv(x.transpose(1,2)).transpose(1,2)
        x = self.convlayernorm(x)


        if self.pe_mode == "calendar":
            abs_pos = doy
            cyc_pos = torch.remainder(doy + self.doy_start, 365)
        elif self.pe_mode == "thermal_hybrid":
            abs_pos = doy
            cyc_pos = thermal                      # B x T
        else:  # "thermal"
            cyc_pos = thermal[..., 0]              # B x T x 2 -> reset channel
            abs_pos = thermal[..., 1]              # cumulative channel

        enc_output, = self.encoder.forward(
            src_seq=x, abs_pos=abs_pos, cyc_pos=cyc_pos,
            mask=mask, return_attns=False)
        enc_output = self.outlayernorm(enc_output)
        ##########masking for padding
        mask_u = mask.unsqueeze(-1)  # B x T x 1

        if self.pooling == "max":
            pooled = enc_output.masked_fill(~mask_u, float('-inf')).max(dim=1).values
        elif self.pooling == "mean":
            pooled = (enc_output * mask_u).sum(dim=1) / mask_u.sum(dim=1).clamp(min=1)
        else:  # attention
            q = self.pool_query.expand(enc_output.size(0), -1, -1)  # B x 1 x d
            scores = torch.matmul(q, enc_output.transpose(1, 2)) / (self.d_model ** 0.5)
            scores = scores.masked_fill(~mask.unsqueeze(1), float('-inf'))
            pooled = torch.matmul(scores.softmax(dim=-1), enc_output).squeeze(1)

        logits = self.outlinear(pooled)


        return logits, None, None, None

    def forward(self, x, doy, thermal = None, mask=None):
        logits, *_ = self._logits(x, doy, thermal, mask)

        if self.response == "classification":
            logprobabilities = F.log_softmax(logits, dim=-1)
        elif self.response == "regression_relu":
            logprobabilities = F.relu(logits)
        elif self.response == "regression_sigmoid":
            logprobabilities = torch.sigmoid(logits)
        elif self.response == "regression":
            logprobabilities = logits  # Return logits directly without any activation
        elif self.response == "regression_hlgauss":
            logprobabilities = logits  # rohe Bin-Logits, Softmax passiert in der Loss
        else:
            # If response is not one of the predefined types, raise an error
            raise ValueError("Response type must be 'classification', 'regression', 'regression_relu', or 'regression_sigmoid'.")

        return logprobabilities, None, None, None

    def save(self, path="model.pth", **kwargs):
        print("\nsaving model to "+path)
        model_state = self.state_dict()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(dict(model_state=model_state,**kwargs),path)

    def load(self, path):
        print("loading model from "+path)
        install_legacy_pickle_compat()
        snapshot = torch.load(path, map_location="cpu", weights_only=False)
        model_state = snapshot.pop('model_state', snapshot)
        self.load_state_dict(model_state)
        return snapshot
