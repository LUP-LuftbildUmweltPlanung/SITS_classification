''' Define the Transformer model '''
import torch
import torch.nn as nn
from pytorch.models.transformer.Layers import EncoderLayer, DecoderLayer

__author__ = "Yu-Hsiang Huang"
Pad_Value = 0

def get_non_pad_mask(mask):
    """mask: B x T bool, True = echte Beobachtung."""
    return mask.unsqueeze(-1).type(torch.float)

def get_attn_key_pad_mask(mask, len_q):
    """True an Positionen, die maskiert (also ignoriert) werden sollen."""
    return (~mask).unsqueeze(1).expand(-1, len_q, -1)

def positional_encoding(positions, d_model, max_seq_length, pad_mask=None):
    ''' Compute positional encodings for arbitrary positions. '''
    angle_rates = 1 / torch.pow(
        max_seq_length,
        (2 * (torch.arange(d_model, device=positions.device) // 2).float()) / d_model)
    angle_rads = positions.unsqueeze(-1).float() * angle_rates

    pos_encoding = torch.zeros_like(angle_rads)
    pos_encoding[:, :, 0::2] = torch.sin(angle_rads[:, :, 0::2])
    pos_encoding[:, :, 1::2] = torch.cos(angle_rads[:, :, 1::2])

    if pad_mask is not None:
        pos_encoding = pos_encoding.masked_fill(~pad_mask.unsqueeze(-1), 0)
    return pos_encoding

class Encoder(nn.Module):
    ''' A encoder model with self attention mechanism. '''

    def __init__(
            self,
            n_src_vocab, len_max_seq, d_word_vec,
            n_layers, n_head, d_k, d_v,
            d_model, d_inner, dropout=0.1, pe_combine="add"):

        super().__init__()

        self.n_position = len_max_seq
        self.d_model = d_model

        if pe_combine not in ("add", "concat"):
            raise ValueError(f"unknown pe_combine: {pe_combine}")
        if pe_combine == "concat" and d_model % 2 != 0:
            raise ValueError(
                f"hidden_dims ({d_model}) must be even for pe_combine='concat'")
        self.pe_combine = pe_combine

        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)])

    def forward(self, src_seq, abs_pos, cyc_pos, mask, return_attns=False):
        """abs_pos: unique position in the window (doy or cumulative cGDD)
           cyc_pos: seasonal phase (doy mod 365 or cGDD with yearly reset)"""

        enc_slf_attn_list = []

        slf_attn_mask = get_attn_key_pad_mask(mask, src_seq.size(1))
        non_pad_mask = get_non_pad_mask(mask)

        masked_src_seq = src_seq * non_pad_mask


        # "concat": abs and cyc each get half of the embedding dimensions. Adding two
        # sinusoidal codes from the same frequency basis leaves them linearly
        # inseparable and injects meaningless <doy, cGDD> cross terms into the
        # attention similarity. Concatenation removes both exactly.
        # The combined PE is still ADDED to the learned spectral embedding - that
        # fusion is fine, because the embedding can move out of the PE subspace.
        pe_dim = self.d_model // 2 if self.pe_combine == "concat" else self.d_model
        abs_pe = positional_encoding(abs_pos.to(src_seq.device), pe_dim,
                                     max_seq_length=10000, pad_mask=mask)
        cyc_pe = positional_encoding(cyc_pos.to(src_seq.device), pe_dim,
                                     max_seq_length=10000, pad_mask=mask)
        if self.pe_combine == "concat":
            pos_enc = torch.cat([abs_pe, cyc_pe], dim=-1)
        else:
            pos_enc = abs_pe + cyc_pe
        enc_output = masked_src_seq + pos_enc



        for enc_layer in self.layer_stack:
            enc_output, enc_slf_attn = enc_layer(
                enc_output, non_pad_mask=non_pad_mask, slf_attn_mask=slf_attn_mask)
            if return_attns:
                enc_slf_attn_list += [enc_slf_attn]

        if return_attns:
            return enc_output, enc_slf_attn_list
        return enc_output,