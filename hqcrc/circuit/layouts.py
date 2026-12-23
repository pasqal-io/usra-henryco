"""Predefined atom layouts (coordinates in micrometres) and helpers to build Pulser registers.

``grid4x5`` is a 20-atom grid (4 columns, 5 rows); ``replicas6x8`` is six copies
of an 8-atom cluster (48 atoms, replica-major). Both are keyed ``q0, q1, ...``
and listed in ``layout_dict``.
"""

import numpy as np
from pulser.register import Register

Point = tuple[float, float]


grid4x5 = {
    "q0": (0.18709406106792958, -0.06301701321246425),
    "q1": (6.350570999471853, 0.01743215916868728),
    "q2": (11.708202369449657, -0.10962075902289135),
    "q3": (17.918601136064993, 0.1776951588981188),
    "q4": (-0.07259666373699983, 5.664953015165458),
    "q5": (5.7839997370808565, 6.224290915446945),
    "q6": (11.742730899155726, 5.826686807564152),
    "q7": (18.068638496416664, 6.34897535655244),
    "q8": (-0.08573955095497149, 12.165352247785723),
    "q9": (6.247081423058597, 12.03071084502083),
    "q10": (12.242518138613496, 12.295147926601562),
    "q11": (18.323574722343206, 11.6648524313239),
    "q12": (0.22023878455387083, 18.056831441168917),
    "q13": (6.308219369357204, 17.845955150626065),
    "q14": (12.234074367229693, 17.97830436566163),
    "q15": (18.173493572279636, 18.059100044652602),
    "q16": (0.2522552474636071, 23.644750137547373),
    "q17": (6.205881408628157, 23.66166898937918),
    "q18": (12.33234831854565, 23.824608045048343),
    "q19": (17.75850815578828, 23.900492620999362),
}


replicas6x8 = {
    "q0": (-27.773811068303402, -3.07394146828252),
    "q1": (-21.61033412989948, -2.993492295901368),
    "q2": (-16.252702759921675, -3.120545214092947),
    "q3": (-10.04230399330634, -2.833229296171937),
    "q4": (-28.033501793108336, 2.6540285600954023),
    "q5": (-22.17690539229048, 3.2133664603768892),
    "q6": (-16.21817423021561, 2.8157623524940965),
    "q7": (-9.89226663295467, 3.3380509014823847),
    "q8": (10.226188931696596, -3.07394146828252),
    "q9": (16.38966587010052, -2.993492295901368),
    "q10": (21.747297240078325, -3.120545214092947),
    "q11": (27.95769600669366, -2.833229296171937),
    "q12": (9.966498206891666, 2.6540285600954023),
    "q13": (15.823094607709523, 3.2133664603768892),
    "q14": (21.78182576978439, 2.8157623524940965),
    "q15": (28.10773336704533, 3.3380509014823847),
    "q16": (-27.773811068303402, 21.92605853171748),
    "q17": (-21.61033412989948, 22.00650770409863),
    "q18": (-16.252702759921675, 21.879454785907054),
    "q19": (-10.04230399330634, 22.166770703828064),
    "q20": (-28.033501793108336, 27.6540285600954),
    "q21": (-22.17690539229048, 28.21336646037689),
    "q22": (-16.21817423021561, 27.815762352494097),
    "q23": (-9.89226663295467, 28.338050901482383),
    "q24": (10.226188931696596, 21.92605853171748),
    "q25": (16.38966587010052, 22.00650770409863),
    "q26": (21.747297240078325, 21.879454785907054),
    "q27": (27.95769600669366, 22.166770703828064),
    "q28": (9.966498206891666, 27.6540285600954),
    "q29": (15.823094607709523, 28.21336646037689),
    "q30": (21.78182576978439, 27.815762352494097),
    "q31": (28.10773336704533, 28.338050901482383),
    "q32": (-27.773811068303402, -28.07394146828252),
    "q33": (-21.61033412989948, -27.99349229590137),
    "q34": (-16.252702759921675, -28.120545214092946),
    "q35": (-10.04230399330634, -27.833229296171936),
    "q36": (-28.033501793108336, -22.3459714399046),
    "q37": (-22.17690539229048, -21.78663353962311),
    "q38": (-16.21817423021561, -22.184237647505903),
    "q39": (-9.89226663295467, -21.661949098517617),
    "q40": (10.226188931696596, -28.07394146828252),
    "q41": (16.38966587010052, -27.99349229590137),
    "q42": (21.747297240078325, -28.120545214092946),
    "q43": (27.95769600669366, -27.833229296171936),
    "q44": (9.966498206891666, -22.3459714399046),
    "q45": (15.823094607709523, -21.78663353962311),
    "q46": (21.78182576978439, -22.184237647505903),
    "q47": (28.10773336704533, -21.661949098517617),
}

layout_dict = {
    "grid4x5": grid4x5,
    "replicas6x8": replicas6x8,
}


def get_layout(
    name: str,
    n_qubits: int,
    centers: list[Point] | None = None,
    min_distance: float | None = None,
) -> Register:
    """Build a Pulser register from a predefined layout in ``layout_dict``.

    The first ``n_qubits`` atoms of the named layout form the native register. If
    ``centers`` is given, that cluster is replicated at each center (see
    :func:`replicate_cluster_to_centers`), giving ``len(centers) * n_qubits`` atoms in
    replica-major order, as expected by ``Hyperparameters.replicas``.

    Args:
        name: Key of ``layout_dict`` (``'grid4x5'`` or ``'replicas6x8'``).
        n_qubits: Number of qubits to use (per replica, if ``centers`` is given).
        centers: Optional center-of-mass positions, one per replica. ``None`` returns
            the native layout.
        min_distance: Optional minimum allowed distance between any two atoms of the
            final register. ``None`` skips the check.

    Returns:
        The register.

    Raises:
        KeyError: If ``name`` is not a key of ``layout_dict``.
        ValueError: If ``n_qubits`` is not in ``[1, len(layout)]``, if ``centers``
            is empty, or if two atoms are closer than ``min_distance``.
    """
    layout = layout_dict[name]
    if not 1 <= n_qubits <= len(layout):
        raise ValueError(
            f"n_qubits={n_qubits} is invalid for layout '{name}' with {len(layout)} atoms.",
        )
    coords = dict(list(layout.items())[:n_qubits])
    if centers is not None:
        coords = replicate_cluster_to_centers(coords, centers)
    if min_distance is not None:
        _check_min_distance(coords, min_distance)
    return Register(coords)


def replicate_cluster_to_centers(
    base_coords: dict[str, Point],
    centers: list[Point],
) -> dict[str, Point]:
    """Replicate a base cluster of points at user-defined centers.

    Each copy is translated so that the cluster's center of mass lies at its
    center.

    Args:
        base_coords: Coordinates ``{qubit_id: (x, y)}`` of one cluster (in any
            position), e.g. ``grid4x5``.
        centers: Desired center-of-mass positions ``(cx, cy)``, one per replica.

    Returns:
        The translated copies. Atoms are renumbered
        ``q0 .. q{len(centers) * len(base_coords) - 1}`` in replica-major order:
        replicas in the order of ``centers``, each replica in the same point order
        as ``base_coords``.

    Raises:
        ValueError: If ``base_coords`` or ``centers`` is empty.
    """
    if len(base_coords) == 0:
        raise ValueError("base_coords must contain at least one atom.")
    if len(centers) == 0:
        raise ValueError("centers must contain at least one center.")

    # 1) Compute center of mass of the base cluster
    points = list(base_coords.values())
    n = len(points)
    com_x = sum(x for x, _ in points) / n
    com_y = sum(y for _, y in points) / n

    # 2) Precompute coords relative to COM (cluster centered at origin)
    rel_coords = [(x - com_x, y - com_y) for (x, y) in points]

    # 3) Replicate cluster at each center, renumbering atoms replica-major
    result: dict[str, Point] = {}
    for k, (cx, cy) in enumerate(centers):
        for i, (rx, ry) in enumerate(rel_coords):
            result[f"q{k * n + i}"] = (cx + rx, cy + ry)

    return result


def _check_min_distance(coords: dict[str, Point], min_distance: float) -> None:
    """Raise if any two atoms in ``coords`` are closer than ``min_distance``."""
    if len(coords) < 2:
        return
    ids = list(coords)
    pos = np.array(list(coords.values()), dtype=float)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    if dist[i, j] < min_distance:
        raise ValueError(
            f"Atoms '{ids[i]}' and '{ids[j]}' are {dist[i, j]:.3f} apart, below "
            f"min_distance={min_distance}.",
        )
