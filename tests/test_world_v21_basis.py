"""Independent quadrature and differentiability checks for the v2.1 PAW basis."""

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxd_epc import AnalyticalPhysicalBasisDecoder, build_paw_radial_basis_from_potcar
from test_analytical_physical_basis import _potcar_block


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _basis(n_shells=8):
    return AnalyticalPhysicalBasisDecoder(n_shells, cutoff=4.5, orthogonal=True)


def _quadrature(n=112):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return torch.from_numpy(2.25 * (nodes + 1)), torch.from_numpy(2.25 * weights)


@pytest.mark.parametrize("n_shells", [6, 8, 10, 12])
def test_orthogonal_radial_gram_and_analytic_moments(n_shells):
    basis = _basis(n_shells)
    assert not list(basis.parameters())
    assert basis.orthogonal and basis.cutoff == 4.5
    r, w = _quadrature()
    for z in (1, 8, 14, 26, 44, 74, 82, 118):
        radial = basis.radial_functions(r, torch.full_like(r, z, dtype=torch.long))
        gram = torch.einsum("ral,rbl,r->lab", radial, radial, w * r**2) / 0.02**2
        tol = 1e-10 if n_shells > 8 else 1e-12
        torch.testing.assert_close(gram, torch.eye(n_shells).to(gram).expand_as(gram), atol=tol, rtol=0)
        for degree, table in enumerate((basis.I, basis.J)):
            integral = (w * r ** (degree + 2)) @ radial[..., degree]
            integral *= math.sqrt(4 * math.pi / (2 * degree + 1))
            torch.testing.assert_close(integral, table[z], atol=tol, rtol=0)


def test_paw_anchor_and_buffer_roundtrip(tmp_path):
    potcar = tmp_path / "POTCAR"
    potcar.write_text(_potcar_block("Si", 4, 0.72))
    legacy = build_paw_radial_basis_from_potcar(potcar)
    assert set(legacy.state_dict()) == {"sigma", "amplitude", "I", "J", "radius"}
    basis = build_paw_radial_basis_from_potcar(potcar, n_shells=8, cutoff=4.5, orthogonal=True)
    scale = ((legacy.sigma[:, 0] / 0.65 / 0.65) ** 0.3).clamp(0.82, 1.18)
    widths = scale.new_tensor([0.135, 0.23, 0.38, 0.58, 0.90, 1.60, 0.30, 0.73])
    torch.testing.assert_close(basis.sigma, scale[:, None] * widths, atol=1e-15, rtol=0)
    restored = _basis().float()
    restored.load_state_dict(basis.state_dict(), strict=True)
    for key, original in basis.state_dict().items():
        assert original.dtype == restored.state_dict()[key].dtype == torch.float64
        assert torch.equal(original, restored.state_dict()[key])
    z = torch.arange(1, 119)
    coeff = torch.randn(118, 8, 49, dtype=torch.double, generator=torch.Generator().manual_seed(23))
    neutral = restored.project_neutral(coeff, z)
    assert torch.equal(neutral[..., 1:], coeff[..., 1:])
    assert restored.exact_multipole_moments(neutral, z)[0].sum().abs() < 1e-14


def test_independent_cartesian_quadrature():
    # Uniform azimuth exact through m=7, Gauss in cos(theta). The integrand
    # includes all degrees up to l=6 and one extra Cartesian position factor.
    basis = _basis()
    r, w = _quadrature()
    t, wt = map(torch.from_numpy, np.polynomial.legendre.leggauss(6))
    phi = torch.arange(12, dtype=torch.double) * (2 * math.pi / 12)
    r, t, phi = torch.meshgrid(r, t, phi, indexing="ij")
    plane = r * (1 - t.square()).sqrt()
    xyz = torch.stack((plane * phi.cos(), plane * phi.sin(), r * t), -1).reshape(-1, 3)
    dv = (w[:, None, None] * wt[None, :, None] * r**2 * (2 * math.pi / 12)).flatten()
    z = torch.tensor([74])
    coeff = torch.randn(1, 8, 49, dtype=torch.double, generator=torch.Generator().manual_seed(29))
    pts = torch.arange(len(xyz))
    rho = basis.field(coeff, z, pts, torch.zeros_like(pts), xyz[:, [1, 2, 0]], len(pts))
    q, p = basis.exact_multipole_moments(coeff, z)
    torch.testing.assert_close((rho * dv).sum(), q[0], atol=1e-12, rtol=0)
    torch.testing.assert_close((rho * dv) @ xyz, p[0], atol=1e-12, rtol=0)


def test_nucleus_and_c2_cutoff_gradients():
    basis = _basis()
    z = torch.tensor([8, 82])
    coeff = torch.randn(2, 8, 49, dtype=torch.double,
                        generator=torch.Generator().manual_seed(31), requires_grad=True)
    v = torch.tensor([[0., 0., 0.], [0.33, 0.41, -0.12], [0., 4.5, 0.], [4.6, 0., 0.]],
                     dtype=torch.double, requires_grad=True)
    pts = torch.arange(len(v))

    def evaluate(c, vec):
        return basis.field(c, z, pts, pts % 2, vec, len(v), chunk_size=2)

    rho = evaluate(coeff, v)
    dv, = torch.autograd.grad(rho.sum(), v, create_graph=True)
    d2v, = torch.autograd.grad(dv.sum(), v)
    assert dv[0].norm() > 0
    for result in (rho, dv, d2v):
        assert torch.isfinite(result).all()
        assert torch.count_nonzero(result[2:]) == 0
    assert torch.autograd.gradcheck(evaluate, (coeff, v), fast_mode=True)
