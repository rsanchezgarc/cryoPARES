import pytest
import torch

from cryoPARES.configs.mainConfig import main_config
from cryoPARES.models.image2sphere.so3Components import SO3OutputGrid


@pytest.fixture(scope="module")
def c2_grid():
    old_train_bs = main_config.train.batch_size
    old_inf_bs = main_config.inference.batch_size
    main_config.train.batch_size = 8
    main_config.inference.batch_size = 8
    try:
        yield SO3OutputGrid(lmax=2, hp_order=1, symmetry="C2")
    finally:
        main_config.train.batch_size = old_train_bs
        main_config.inference.batch_size = old_inf_bs


@pytest.mark.parametrize("batch_size", [1, 8, 9, 12, 16, 17, 40])
def test_aggregate_symmetry_keeps_batch_size(c2_grid, batch_size):
    """Batches larger than the pre-allocated index cache must not be truncated."""
    assert c2_grid._cached_ies.shape[0] == 8
    n_rotmats = c2_grid.output_rotmats.shape[0]
    signal = torch.randn(batch_size, n_rotmats)
    out = c2_grid.aggregate_symmetry(signal)
    assert out.shape == (batch_size, n_rotmats)
    expected = signal[:, c2_grid.sym_equiv_idxs.reshape(n_rotmats, -1)].sum(-1)
    torch.testing.assert_close(out, expected)


def test_aggregate_symmetry_scripted(c2_grid):
    n_rotmats = c2_grid.output_rotmats.shape[0]

    class Wrapper(torch.nn.Module):
        def __init__(self, grid):
            super().__init__()
            self.grid = grid

        def forward(self, x):
            return self.grid.aggregate_symmetry(x)

    scripted = torch.jit.script(Wrapper(c2_grid))
    for batch_size in (8, 12, 20):
        assert scripted(torch.randn(batch_size, n_rotmats)).shape == (batch_size, n_rotmats)
