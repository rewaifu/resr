"""The size of the result against the scale that was asked for."""

import numpy as np
import pytest
import torch

from resr.tiling import NoTiling, process_tiles

HEIGHT, WIDTH = 24, 16


class Nearest(torch.nn.Module):
    """A model without weights: only the size of its output matters here."""

    def __init__(self, scale: int | tuple[int, ...]) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor, scale: int | None = None) -> torch.Tensor:
        return torch.nn.functional.interpolate(x, scale_factor=scale or self.scale, mode='nearest')


def enlargement(model_scale: int | tuple[int, ...], target_scale: float | None) -> tuple[float, float]:
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    result = process_tiles(image, Nearest(model_scale), target_scale, model_scale, NoTiling(), device=torch.device('cpu'), amp=False)
    height, width = result.shape[:2]
    return height / HEIGHT, width / WIDTH


@pytest.mark.parametrize('model_scale', [2, 3, 4, 8, (1, 2, 3, 4)])
@pytest.mark.parametrize('target_scale', [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 16])
def test_target_scale(model_scale: int | tuple[int, ...], target_scale: float) -> None:
    assert enlargement(model_scale, target_scale) == (target_scale, target_scale)


@pytest.mark.parametrize('model_scale', [1, 2, 3, 4, 8])
def test_model_scale_without_a_target(model_scale: int) -> None:
    assert enlargement(model_scale, None) == (model_scale, model_scale)
