from types import SimpleNamespace

import torch

from noScribe.plugins.local_nemotron.worker import _predict_logits


def test_offline_forward_reports_completed_frames_and_returns_the_same_logits():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                chunk_length=3, audio_config=SimpleNamespace(subsampling_factor=2)
            )
            self.classifier = torch.nn.Identity()

        def forward(self, input_features):
            blocks = [self.classifier(block) for block in input_features.split(6, dim=1)]
            return SimpleNamespace(logits=torch.cat(blocks, dim=1))

    model = Model()
    inputs = {"input_features": torch.arange(15).reshape(1, 15, 1)}
    progress = []

    assert torch.equal(_predict_logits(model, inputs, progress.append), model(**inputs).logits)
    assert progress == [50, 80, 95]
