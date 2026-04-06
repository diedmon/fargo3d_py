from types import SimpleNamespace

import numpy as np

from fargo3d.boundary.conditions import apply_antisymmetric_y, apply_antisymmetric_z


def _expected_outer_y(arr: np.ndarray, nghy: int, grid_ny: int) -> np.ndarray:
    expected = arr.copy()
    j_null = nghy + grid_ny
    expected[:, j_null, :] = 0.0
    for j in range(j_null + 1, expected.shape[1]):
        expected[:, j, :] = -expected[:, 2 * j_null - j, :]
    return expected


def _expected_upper_z(arr: np.ndarray, nghz: int, grid_nz: int) -> np.ndarray:
    expected = arr.copy()
    k_null = nghz + grid_nz
    expected[:, :, k_null] = 0.0
    for k in range(k_null + 1, expected.shape[2]):
        expected[:, :, k] = -expected[:, :, 2 * k_null - k]
    return expected


def test_apply_antisymmetric_y_outer_matches_c_staggered_layout():
    grid = SimpleNamespace(nghy=3, ny=4)
    arr = np.arange(2 * (grid.ny + 2 * grid.nghy), dtype=np.float64).reshape(2, grid.ny + 2 * grid.nghy, 1)

    expected = _expected_outer_y(arr, grid.nghy, grid.ny)
    actual = arr.copy()
    apply_antisymmetric_y(actual, grid, inner=False, nghost=grid.nghy)

    np.testing.assert_allclose(actual, expected)


def test_apply_antisymmetric_z_upper_matches_c_staggered_layout():
    grid = SimpleNamespace(nghz=3, nz=4)
    arr = np.arange(2 * (grid.nz + 2 * grid.nghz), dtype=np.float64).reshape(2, 1, grid.nz + 2 * grid.nghz)

    expected = _expected_upper_z(arr, grid.nghz, grid.nz)
    actual = arr.copy()
    apply_antisymmetric_z(actual, grid, lower=False, nghost=grid.nghz)

    np.testing.assert_allclose(actual, expected)
