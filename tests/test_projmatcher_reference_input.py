"""In-memory reference volumes must behave like the same volume loaded from an MRC file."""

import mrcfile
import numpy as np
import pytest
import torch


def _volume(box=32):
    rng = np.random.default_rng(0)
    return rng.standard_normal((box, box, box)).astype(np.float32)


def _scope_config(monkeypatch, resolution):
    from cryoPARES.configs.mainConfig import main_config
    # The constructor's decorator writes explicit arguments back to the shared config.
    for key, value in dict(grid_distance_degs=2.0, grid_step_degs=1.0,
                           max_resolution_A=resolution, verbose=False).items():
        monkeypatch.setattr(main_config.projmatching, key, value)


@pytest.mark.parametrize('resolution', [None, 6.])
@pytest.mark.parametrize('source', ['tensor', 'numpy'])
def test_array_reference_matches_file_reference(source, resolution, tmp_path, monkeypatch):
    from cryoPARES.projmatching.projMatcher import ProjectionMatcher
    _scope_config(monkeypatch, resolution)
    vol, px = _volume(), 1.5
    fname = str(tmp_path / 'ref.mrc')
    mrcfile.write(fname, vol, voxel_size=px)

    ref = torch.from_numpy(vol.copy()) if source == 'tensor' else vol.copy()
    from_array = ProjectionMatcher(ref, pixel_size=px)
    from_file = ProjectionMatcher(fname)

    assert from_array.vol_voxel_size == pytest.approx(px)
    assert torch.equal(from_array.reference_vol, from_file.reference_vol)
    assert torch.equal(from_array.rmask, from_file.rmask)


@pytest.mark.parametrize('resolution', [None, 6.])
def test_array_reference_without_pixel_size_is_rejected(resolution, monkeypatch):
    from cryoPARES.projmatching.projMatcher import ProjectionMatcher
    _scope_config(monkeypatch, resolution)
    with pytest.raises(ValueError, match='pixel_size is required'):
        ProjectionMatcher(torch.from_numpy(_volume()))
