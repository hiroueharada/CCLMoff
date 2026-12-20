import os

import torch
import torch.nn as nn

try:
    # rna-fm installs the package as `fm`
    from fm import pretrained as rnapretrained
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "CCLMoff requires the RNA-FM backbone. Install it with:\n"
        "    pip install rna-fm==0.2.2\n"
        "It is imported as `fm`, not `rnafm`."
    ) from exc


def _load_rna_backbone(model_location=None):
    """Load the RNA-FM t12 backbone.

    The loader was renamed upstream from ``esm1b_rna_t12`` to ``rna_fm_t12``;
    both are accepted here so that older RNA-FM checkouts keep working.

    ``model_location`` may point at a local ``RNA-FM_pretrained.pth``. It
    defaults to the ``RNA_FM_CHECKPOINT`` environment variable, and falls back
    to the upstream download when neither is set.
    """
    if model_location is None:
        model_location = os.environ.get("RNA_FM_CHECKPOINT")

    if hasattr(rnapretrained, "rna_fm_t12"):
        return rnapretrained.rna_fm_t12(model_location)
    return rnapretrained.esm1b_rna_t12(model_location)


class ProtRNA(nn.Module):
    def __init__(self, model_location=None):
        super().__init__()

        self.rna_model, self.rna_alphabet = _load_rna_backbone(model_location)

        self.dense1 = nn.Linear(640, 64)
        self.dense2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(0.2)
        self.act = nn.Sigmoid()
        self.elu = nn.ELU()

        for m in self.children():
            if isinstance(m, nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight.data)

    def get_alphabet(self):
        return self.rna_alphabet

    def forward(self, tokens):
        rna_results = self.rna_model(tokens, repr_layers=[12], return_contacts=True)
        seq_emb = rna_results["representations"][12]
        seq_emb = seq_emb[:, 0, :]

        dense1 = self.elu(self.dropout(self.dense1(seq_emb)))
        dense2 = self.dense2(self.dropout(dense1))
        out = self.act(dense2)

        return out
