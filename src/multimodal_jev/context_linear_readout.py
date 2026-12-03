"""Independent membership logits read directly from the backbone marker."""
import torch
from torch import nn


def linear_branch(hidden_size):
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError('positive linear readout width required')
    return dict(kind='linear_marker', hidden_size=hidden_size, layers=0, bias=True,
                readout='decision_marker_itself')


class LinearMarkerReadout(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.branch = linear_branch(hidden_size)
        self.hidden_size = hidden_size
        self.projection = nn.Linear(hidden_size, 1, bias=True)

    def forward(self, hidden, positions, valid_tokens, *, return_logits=False):
        if (hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size
                or positions.ndim != 2 or positions.shape[0] != hidden.shape[0]
                or positions.shape[1] == 0 or positions.dtype != torch.long
                or valid_tokens.shape != hidden.shape[:2] or valid_tokens.dtype != torch.bool
                or type(return_logits) is not bool):
            raise ValueError('aligned backbone states, mask and decision positions required')
        # The context model or authenticated collator validates marker content
        # and the valid token mask before invoking this readout.
        state = hidden.gather(1, positions[..., None].expand(-1, -1, self.hidden_size))
        logits = self.projection(state).squeeze(-1)
        if logits.dtype in (torch.bfloat16, torch.float16):
            logits = logits.float()
        return logits if return_logits else logits.sigmoid()
