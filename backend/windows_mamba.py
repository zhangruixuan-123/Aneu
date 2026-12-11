
import math

import torch
from torch import nn
import torch.nn.functional as F


def scan(u, delta, a, b, c, chunk_size=256):
    
    state = u.new_zeros((*u.shape[:2], a.shape[-1]))
    pieces = []
    for start in range(0, u.shape[-1], chunk_size):
        stop = start + chunk_size
        x = u[..., start:stop]
        dt = delta[..., start:stop]
        decay = torch.exp(dt.unsqueeze(2) * a[None, :, :, None])
        drive = (x * dt).unsqueeze(2) * b[:, None, :, start:stop]
        shift = 1
        while shift < x.shape[-1]:
            drive = torch.cat((drive[..., :shift],
                               drive[..., shift:] + decay[..., shift:] * drive[..., :-shift]), dim=-1)
            decay = torch.cat((decay[..., :shift], decay[..., shift:] * decay[..., :-shift]), dim=-1)
            shift *= 2
        states = drive + decay * state.unsqueeze(-1)
        state = states[..., -1].contiguous()
        pieces.append((states * c[:, None, :, start:stop]).sum(dim=2))
    return torch.cat(pieces, dim=-1)


class Mamba(nn.Module):
    

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        inner = d_model * expand
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * inner, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, d_conv, groups=inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner)
        self.A_log = nn.Parameter(torch.zeros(inner, d_state))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, d_model, bias=False)

    def forward(self, hidden):
        x, z = self.in_proj(hidden).transpose(1, 2).chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :hidden.shape[1]])
        dt, b, c = self.x_proj(x.transpose(1, 2)).split(
            (self.dt_rank, self.d_state, self.d_state), dim=-1)
        delta = F.linear(dt, self.dt_proj.weight).transpose(1, 2)
        delta = F.softplus(delta.float() + self.dt_proj.bias.float()[None, :, None])
        y = scan(x.float(), delta, -self.A_log.float().exp(),
                 b.transpose(1, 2).float(), c.transpose(1, 2).float())
        y = (y + x.float() * self.D.float()[None, :, None]) * F.silu(z)
        return self.out_proj(y.to(dtype=x.dtype).transpose(1, 2))
