"""Finite spatial point groups, orbital representations and complete-CI projectors.

Group tables
------------
``spatial_group_data(group)`` returns ``(operations, labels, weights)``.  Every
group is defined by the same four entries, all indexed by the same node order:

``operations``     ``(|G|, 3, 3)`` active coordinate rotations, identity first.
``labels``         irrep names, in the order used by ``project_ci`` and training.
``characters``     ``(n_irrep, |G|)`` table ``chi_r(g_j)``.
``row_factor``     ``(n_irrep,)`` integer row factor, see below.

The shared tail of ``spatial_group_data`` forms
``weights = row_factor[:, None] * characters.conj() / |G|``, so that

    P_r = sum_j weights[r, j] R(g_j)

projects any representation ``R`` of the same group onto irrep ``r``.
``row_factor`` is ``d_r`` for a genuine ``d_r``-dimensional complex irrep
(A/B rows, C3v E, D4h E), whose character already is the full trace.  It is 1
for a row that stores the summed character of a conjugate pair of
one-dimensional complex irreps (S6 Ag/Eg/Au/Eu, S4 E+/E-): that sum already
carries the factor two, so multiplying by the real dimension again would
return ``2 P_r`` instead of ``P_r``.

Orbital representation
----------------------
``spatial_rotations`` builds ``R(g) = X† S_AO T(g) X`` from fixed MO coefficients
``X`` in PySCF AO order for complete shells.  s and p shells use the Cartesian
components; spherical d shells use the five real traceless quadratic forms
``xy, yz, z^2, xz, x^2-y^2``. Higher spherical shells use real Wigner rotation
matrices for non-diagonal operations. Cartesian d and higher shells are rejected.

The module is the single definition shared by CI decomposition and by
``pynqs.vafqmc.spatial_projection`` fixed-spatial-projection training.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import torch
from torch import Tensor


def s4_operations() -> np.ndarray:
    """e, S4z, C2z, S4z**3; active rotations around the z axis."""
    generator = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    return np.stack([np.linalg.matrix_power(generator, j) for j in range(4)])


def d2h_operations() -> np.ndarray:
    """e, C2z, C2y, C2x, i, sigma(xOy), sigma(xOz), sigma(yOz)."""
    proper = [np.diag(signs) for signs in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1))]
    return np.stack(proper + [-rotation for rotation in proper]).astype(float)


def c3v_operations() -> np.ndarray:
    """e, C3z, C3z**2, sigma(xOz), C3z*sigma, C3z**2*sigma."""
    generator = np.array([[-0.5, -np.sqrt(3) / 2, 0.0], [np.sqrt(3) / 2, -0.5, 0.0], [0.0, 0.0, 1.0]])
    reflection = np.diag([1.0, -1.0, 1.0])
    rotations = [np.linalg.matrix_power(generator, j) for j in range(3)]
    return np.stack(rotations + [rotation @ reflection for rotation in rotations])


def d4h_operations() -> np.ndarray:
    """Eight proper operations (e, C4z, C4z**3, C2z, C2x, C2y, sigma_d, sigma_d') then their inverses.

    The node order matches LinearPHF.group_rotations('D4h', ...).
    """
    r = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.diag([1.0, -1.0, -1.0])
    proper = [np.linalg.matrix_power(r, j) for j in (0, 1, 3, 2)]
    proper += [np.linalg.matrix_power(r, j) @ t for j in (0, 2, 1, 3)]
    return np.stack(proper + [-proper[j] for j in (0, 2, 1, 3, 5, 4, 7, 6)])


def s6_operations() -> np.ndarray:
    """e, S6z, C3z, i, C3z**2, S6z**5; improper sixfold axis along z."""
    angle = np.pi / 3
    generator = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, -1.0]]
    )
    return np.stack([np.linalg.matrix_power(generator, k) for k in range(6)])


def _d4h_characters() -> np.ndarray:
    """A1g,A2g,B1g,B2g,Eg characters on the eight proper nodes, then the inverted ones."""
    proper = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, -1, -1, -1, -1],
            [1, -1, -1, 1, 1, 1, -1, -1],
            [1, -1, -1, 1, -1, -1, 1, 1],
            [2, 0, 0, -2, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    inverted = proper[:, [0, 2, 1, 3, 5, 4, 7, 6]]
    return np.concatenate(
        (np.concatenate((proper, inverted), axis=1), np.concatenate((proper, -inverted), axis=1)), axis=0
    )


def spatial_group_data(group: str) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Group table as ``(operations, labels, weights)``, see the module docstring.

    Each branch fills the same four entries in the same order, and the single
    return below turns them into weights:

    ``operations``     ``(|G|, 3, 3)`` coordinate operations, identity first.
    ``labels``         irrep names, one per row of ``characters``.
    ``characters``     ``(n_irrep, |G|)`` characters ``chi_r(g_j)``.
    ``row_factor``     ``(n_irrep,)`` 1 for A/B rows and for a row that holds the
                       summed character of a conjugate pair, ``d_r`` for a genuine
                       ``d_r``-dimensional irrep.
    """
    if group == "S4":
        operations = s4_operations()
        labels = ("A", "B", "E+", "E-")
        # chi_k(g**j) = (1, -1, i, -i)**j: four one-dimensional complex characters.
        characters = np.array([1, -1, 1j, -1j])[:, None] ** np.arange(4)
        row_factor = np.ones(4, dtype=int)
    elif group == "S6":
        operations = s6_operations()
        labels = ("Ag", "Eg", "Au", "Eu")
        powers = np.arange(6)
        angle = np.pi / 3
        # Eg and Eu rows sum the conjugate pair k, 6-k, hence the real 2*cos characters.
        characters = np.stack(
            (np.ones(6), 2 * np.cos(2 * angle * powers), (-1.0) ** powers, 2 * np.cos(angle * powers))
        )
        row_factor = np.ones(4, dtype=int)
    elif group == "Cs":
        operations = np.stack((np.eye(3), np.diag([1.0, -1.0, 1.0])))
        labels = ("A'", 'A"')
        characters = np.array([[1, 1], [1, -1]])
        row_factor = np.ones(2, dtype=int)
    elif group == "C3v":
        operations = c3v_operations()
        labels = ("A1", "A2", "E")
        # e, C3z, C3z**2, sigma(xOz), C3z*sigma, C3z**2*sigma.
        characters = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, -1, -1, -1], [2, -1, -1, 0, 0, 0]], dtype=float)
        row_factor = np.array([1, 1, 2])
    elif group == "D2h":
        operations = d2h_operations()
        labels = ("Ag", "B1g", "B2g", "B3g", "Au", "B1u", "B2u", "B3u")
        proper = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
        characters = np.block([[proper, proper], [proper, -proper]])
        row_factor = np.ones(8, dtype=int)
    elif group == "D4h":
        operations = d4h_operations()
        labels = ("A1g", "A2g", "B1g", "B2g", "Eg", "A1u", "A2u", "B1u", "B2u", "Eu")
        characters = _d4h_characters()
        row_factor = np.array([1, 1, 1, 1, 2] * 2)
    else:
        raise ValueError(f"Unknown spatial group {group!r}; expected S4, S6, Cs, C3v, D2h or D4h")
    return operations, labels, row_factor[:, None] * characters.conj() / len(operations)


def validate_spatial_rotations(rotations: Tensor, group: str) -> None:
    """Check a possibly nonfaithful orbital representation against the group table."""
    tolerance = max(1.0e-9, 16 * torch.finfo(rotations.real.dtype).eps)
    operations, _, _ = spatial_group_data(group)
    count = len(operations)
    if rotations.ndim != 3 or rotations.shape[0] != count or rotations.shape[1] != rotations.shape[2]:
        raise ValueError(f"{group} needs {count} square rotations, got {tuple(rotations.shape)}")
    eye = torch.eye(rotations.shape[-1], dtype=rotations.dtype, device=rotations.device)
    torch.testing.assert_close(rotations[0], eye, atol=tolerance, rtol=0)
    torch.testing.assert_close(rotations.mH @ rotations, eye.expand_as(rotations), atol=tolerance, rtol=0)
    for a in range(count):
        for b in range(count):
            product = operations[a] @ operations[b]
            indices = np.flatnonzero(np.max(np.abs(operations - product), axis=(1, 2)) < 1e-9)
            if len(indices) != 1:
                raise ValueError(f"{group} coordinate operations are not a group")
            torch.testing.assert_close(
                rotations[a] @ rotations[b], rotations[int(indices[0])], atol=tolerance, rtol=0
            )


def spatial_rotations(
    mol,
    basis_coeff: np.ndarray,
    operations: np.ndarray,
    *,
    origin: np.ndarray,
    tolerance: float = 1.0e-9,
) -> np.ndarray:
    """R(g)=X† S_AO T(g) X in PySCF AO order, including spherical f/g/higher shells.

    Coordinates and origin are in Bohr. basis_coeff must be the actual fixed
    basis used by the Hamiltonian, including its ordering and orbital phases.
    """
    coeff = np.asarray(basis_coeff)
    operations = np.asarray(operations, dtype=float)
    origin = np.asarray(origin, dtype=float)
    if tolerance <= 0 or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin must be finite with shape (3,), and tolerance must be positive")
    if operations.ndim != 3 or operations.shape[1:] != (3, 3) or not np.isfinite(operations).all():
        raise ValueError(f"operations must have shape (n_operation, 3, 3), got {operations.shape}")
    if coeff.ndim != 2 or coeff.shape[0] != mol.nao_nr() or not np.isfinite(coeff).all():
        raise ValueError(f"basis_coeff must have {mol.nao_nr()} AO rows, got {coeff.shape}")
    overlap = mol.intor("int1e_ovlp")
    if not np.allclose(coeff.conj().T @ overlap @ coeff, np.eye(coeff.shape[1]), atol=tolerance, rtol=0):
        raise ValueError("basis_coeff is not orthonormal in the AO overlap metric")
    coords = mol.atom_coords() - origin
    locations = mol.ao_loc_nr()
    shells = [[j for j in range(mol.nbas) if mol.bas_atom(j) == a] for a in range(mol.natm)]
    rotations = []
    for operation in operations:
        if not np.allclose(operation.T @ operation, np.eye(3), atol=tolerance, rtol=0):
            raise ValueError("spatial coordinate operation is not orthogonal")
        transform = np.zeros_like(overlap)
        atom_images = []
        for a in range(mol.natm):
            candidates = [
                b
                for b in range(mol.natm)
                if mol.atom_pure_symbol(a) == mol.atom_pure_symbol(b)
                and mol.atom_charge(a) == mol.atom_charge(b)
                and np.max(np.abs(coords[b] - operation @ coords[a])) < tolerance
            ]
            if len(candidates) != 1:
                raise ValueError(f"operation does not give a unique equivalent image for atom {a}")
            b = candidates[0]
            atom_images.append(b)
            if len(shells[a]) != len(shells[b]):
                raise ValueError(f"basis shell counts differ for atoms {a} and {b}")
            for source, target in zip(shells[a], shells[b]):
                angular = mol.bas_angular(source)
                diagonal = np.allclose(operation, np.diag(np.diag(operation)), atol=tolerance, rtol=0)
                if angular >= 2 and mol.cart:
                    raise NotImplementedError("spatial_rotations requires spherical d and higher shells")
                if (
                    angular != mol.bas_angular(target)
                    or mol.bas_nctr(source) != mol.bas_nctr(target)
                    or not np.array_equal(mol.bas_exp(source), mol.bas_exp(target))
                    or not np.array_equal(mol.bas_ctr_coeff(source), mol.bas_ctr_coeff(target))
                ):
                    raise ValueError(f"basis shells differ for atoms {a} and {b}")
                block = np.eye(mol.bas_nctr(source))
                if angular == 1:
                    block = np.kron(block, operation)
                elif angular == 2:
                    # PySCF order: xy, yz, z^2, xz, x^2-y^2; orthonormal traceless tensors.
                    tensors = np.zeros((5, 3, 3))
                    for row, a, b in ((0, 0, 1), (1, 1, 2), (3, 0, 2)):
                        tensors[row, a, b] = tensors[row, b, a] = 1 / np.sqrt(2)
                    tensors[2] = np.diag([-1, -1, 2]) / np.sqrt(6)
                    tensors[4] = np.diag([1, -1, 0]) / np.sqrt(2)
                    d_rotation = np.einsum("iab,ac,jcd,bd->ij", tensors, operation, tensors, operation)
                    block = np.kron(block, d_rotation)
                elif angular > 2 and diagonal:
                    # PySCF real harmonics: m=-l,...,l; negative m is the sine component.
                    m = np.arange(-angular, angular + 1)
                    py = np.where(m < 0, -1.0, 1.0)
                    parities = np.stack(((-1.0) ** abs(m) * py, py, (-1.0) ** (angular + abs(m))))
                    signs = np.where(np.diag(operation)[:, None] < 0, parities, 1).prod(0)
                    block = np.kron(block, np.diag(signs))
                elif angular > 2:
                    from pyscf.symm.Dmatrix import Dmatrix, get_euler_angles

                    # Separate inversion from the proper rotation. PySCF takes the rotated axes as rows.
                    inversion = np.linalg.det(operation) < 0
                    proper = -operation if inversion else operation
                    angles = get_euler_angles(np.eye(3), proper.T)
                    parity = (-1) ** angular if inversion else 1
                    block = np.kron(block, parity * Dmatrix(angular, *angles))
                transform[
                    locations[target] : locations[target + 1], locations[source] : locations[source + 1]
                ] = block
        if len(set(atom_images)) != mol.natm:
            raise ValueError("atom mapping is not a permutation")
        if not np.allclose(transform.T @ overlap @ transform, overlap, atol=tolerance, rtol=0):
            raise ValueError("AO transformation does not preserve the overlap metric")
        rotation = coeff.conj().T @ overlap @ transform @ coeff
        if not np.allclose(transform @ coeff, coeff @ rotation, atol=tolerance, rtol=0):
            raise ValueError("retained calculation basis is not closed under the spatial operation")
        rotations.append(rotation)
    return np.stack(rotations)


def spatial_permutation_preimage(occupations: Tensor, rotation: Tensor) -> tuple[Tensor, Tensor]:
    """Return m=g^-1 n and <n|R(g)|m> in interleaved spin-orbital order.

    Only monomial orbital matrices (permutations with unit-modulus phases)
    have one contributing input ONV. Its matrix element is a Slater minor;
    dense rotations require summing over multiple input ONVs.
    """
    norb = rotation.shape[-1]
    if rotation.ndim != 2 or rotation.shape != (norb, norb) or norb == 0:
        raise ValueError("rotation must be a nonempty square orbital matrix")
    if occupations.ndim != 2 or occupations.shape[1] != 2 * norb or len(occupations) == 0:
        raise ValueError(f"occupations must have nonempty shape (batch, {2 * norb})")
    if occupations.device != rotation.device or not torch.all((occupations == 0) | (occupations == 1)):
        raise ValueError("occupations must contain 0/1 values on the rotation device")
    permutation = rotation.abs().argmax(0)
    entries = rotation[permutation, torch.arange(norb, device=rotation.device)]
    monomial = torch.zeros_like(rotation)
    monomial[permutation, torch.arange(norb, device=rotation.device)] = entries
    if (
        permutation.unique().numel() != norb
        or not torch.allclose(entries.abs(), torch.ones_like(entries.real), atol=1e-9, rtol=0)
        or not torch.allclose(rotation, monomial, atol=1e-9, rtol=0)
    ):
        raise ValueError(
            "Sampled projection requires monomial orbital rotations; use exact for dense rotations"
        )
    spin_permutation = (2 * permutation[:, None] + torch.arange(2, device=rotation.device)).flatten()
    preimage = occupations[:, spin_permutation]
    nele = int(preimage[0].sum())
    if not torch.all(preimage.sum(1) == nele):
        raise ValueError("occupations must have a fixed electron count")
    left = occupations.nonzero(as_tuple=False)[:, 1].reshape(len(occupations), nele)
    right = preimage.nonzero(as_tuple=False)[:, 1].reshape(len(preimage), nele)
    # R_sp = R tensor I_2 for interleaved alpha/beta spin orbitals.
    spin_rotation = torch.kron(
        rotation.contiguous(), torch.eye(2, dtype=rotation.dtype, device=rotation.device)
    )
    overlap = torch.linalg.det(spin_rotation[left[:, :, None], right[:, None, :]])
    return preimage.contiguous(), overlap


def occupation_rows(norb: int, nele: int, *, device: torch.device | str = "cpu") -> Tensor:
    """Occupied rows in PySCF's increasing integer-bitstring order."""
    if not 0 <= nele <= norb:
        raise ValueError(f"expected 0 <= nele <= norb, got {nele}, {norb}")
    rows = sorted(combinations(range(norb), nele), key=lambda row: sum(1 << j for j in row))
    return torch.tensor(rows, dtype=torch.long, device=device).reshape(len(rows), nele)


def slater_ci(alpha: Tensor, beta: Tensor) -> Tensor:
    """Complete alpha-first/beta-second CI array; exponential in orbital count."""
    if alpha.shape[-2] != beta.shape[-2] or alpha.device != beta.device:
        raise ValueError("alpha and beta must have the same orbital rows and device")
    norb = alpha.shape[-2]

    def minors(orbital: Tensor) -> Tensor:
        rows = occupation_rows(norb, orbital.shape[-1], device=orbital.device)
        return torch.linalg.det(orbital[..., rows, :])

    return minors(alpha).unsqueeze(-1) * minors(beta).unsqueeze(-2)


def rotate_ci(ci: Tensor, rotation: Tensor, n_alpha: int, n_beta: int) -> Tensor:
    """Induce a spatial orbital rotation on the complete fixed-Ms CI basis."""
    if rotation.ndim != 2 or rotation.shape[0] != rotation.shape[1]:
        raise ValueError(f"rotation must be square, got {tuple(rotation.shape)}")
    norb = rotation.shape[0]
    expected = (comb(norb, n_alpha), comb(norb, n_beta))
    if tuple(ci.shape[-2:]) != expected or ci.device != rotation.device:
        raise ValueError(f"CI must end in {expected} on {rotation.device}, got {tuple(ci.shape)}")
    dtype = torch.promote_types(ci.dtype, rotation.dtype)
    ci, rotation = ci.to(dtype), rotation.to(dtype)

    def exterior(nele: int) -> Tensor:
        rows = occupation_rows(norb, nele, device=rotation.device)
        return torch.linalg.det(rotation[rows[:, None, :, None], rows[None, :, None, :]])

    return exterior(n_alpha) @ ci @ exterior(n_beta).T


@torch.no_grad()
def project_ci(ci: Tensor, rotations: Tensor, n_alpha: int, n_beta: int, group: str) -> Tensor:
    """Complete-irrep CI components using the same group weights as projected training."""
    validate_spatial_rotations(rotations, group)
    _, _, weights = spatial_group_data(group)
    nodes = torch.stack([rotate_ci(ci, rotation, n_alpha, n_beta) for rotation in rotations])
    if bool((weights.imag != 0).any() if weights.dtype.kind == "c" else False):
        dtype = torch.complex128 if ci.real.dtype == torch.float64 else torch.complex64
    else:
        dtype = nodes.dtype
        weights = weights.real
    weight = torch.as_tensor(weights, device=ci.device, dtype=dtype)
    return torch.einsum("rg,g...ij->r...ij", weight, nodes.to(dtype))


def project_s4_ci(ci: Tensor, rotations: Tensor, n_alpha: int, n_beta: int) -> Tensor:
    """Frozen-state A, B, E+, E- components in generator-power node order."""
    return project_ci(ci, rotations, n_alpha, n_beta, "S4")


def project_s6_ci(ci: Tensor, rotations: Tensor, n_alpha: int, n_beta: int) -> Tensor:
    """Ag, Eg, Au, Eu components; the Eg/Eu rows hold summed conjugate-pair characters."""
    return project_ci(ci, rotations, n_alpha, n_beta, "S6")


def project_c3v_ci(ci: Tensor, rotations: Tensor, n_alpha: int, n_beta: int) -> Tensor:
    """Frozen-state A1, A2, complete two-dimensional E components."""
    return project_ci(ci, rotations, n_alpha, n_beta, "C3v")


def project_d4h_ci(ci: Tensor, rotations: Tensor, n_alpha: int, n_beta: int) -> Tensor:
    """A1g,A2g,B1g,B2g,Eg,A1u,A2u,B1u,B2u,Eu; full two-dimensional E types."""
    return project_ci(ci, rotations, n_alpha, n_beta, "D4h")


def projection_fractions(ci: Tensor, projected: Tensor) -> Tensor:
    """Full CI norm denominator, with projector rows on the first output axis."""
    if projected.shape[1:] != ci.shape or not torch.isfinite(ci).all() or not torch.isfinite(projected).all():
        raise ValueError("projected must have shape (n_irrep, *ci.shape), with finite amplitudes")
    norm = ci.abs().square().sum(dim=(-2, -1))
    if torch.any(norm <= 0):
        raise ValueError("cannot analyze a zero-norm state")
    return projected.abs().square().sum(dim=(-2, -1)) / norm
