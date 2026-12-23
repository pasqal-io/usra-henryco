"""Edge lists (qubit index groups) for the measurement graphs: ring, chain, fully connected."""


def ring_graph(NQ: int) -> list[list[int]]:
    """Return the nearest-neighbour edges of ``NQ`` nodes, closed into a ring when ``NQ`` is even.

    The edges come in this order: ``[i, i + 1]`` for even ``i``, then the
    closing edge ``[0, NQ - 1]`` (only when ``NQ`` is even), then ``[i, i + 1]``
    for odd ``i``. For odd ``NQ`` there is no closing edge, so the result is an
    open chain. ``NQ == 2`` gives the single edge ``[[0, 1]]``.

    Args:
        NQ: Number of nodes (qubits).

    Returns:
        List of two-node edges.
    """
    if NQ == 2:
        return [[0, 1]]

    g = []

    for i in range(NQ):
        if i % 2 == 0 and i + 1 != NQ:
            g.append([i, i + 1])
    if NQ % 2 == 0:
        g.append([0, NQ - 1])
    for i in range(NQ):
        if i % 2 != 0 and i + 1 != NQ:
            g.append([i, i + 1])
    return g


def chain_graph(
    NQ: int,
    degree: int = 2,
) -> list[list[int]]:
    """Return the edges of a linear chain: consecutive pairs or triples of nodes.

    Args:
        NQ: Number of nodes (qubits).
        degree: Nodes per edge, 2 (``[i, i + 1]``) or 3 (``[i, i + 1, i + 2]``).
            Any other value gives an empty list.

    Returns:
        List of edges in increasing order of their first node.
    """
    g = []
    if degree == 2:
        for i in range(NQ):
            if i + 1 != NQ:
                g.append([i, i + 1])
    elif degree == 3:
        for i in range(NQ):
            if i + 2 < NQ:
                g.append([i, i + 1, i + 2])
    return g


def fully_connected(
    NQ: int,
    degree: int = 2,
) -> list[list[int]]:
    """Return every set of 2 or 3 distinct nodes, as sorted lists in lexicographic order.

    Args:
        NQ: Number of nodes (qubits).
        degree: Nodes per edge, 2 or 3. Any other value gives an empty list.

    Returns:
        List of edges ``[i, j]`` or ``[i, j, k]`` with ``i < j < k``.
    """
    g = []
    if degree == 2:
        for i in range(NQ):
            for j in range(NQ):
                if i < j:
                    g.append([i, j])
    elif degree == 3:
        for i in range(NQ):
            for j in range(NQ):
                for k in range(NQ):
                    if i < j and j < k:
                        g.append([i, j, k])
    return g


def fully_connected_subset(
    nodes: list,
    degree: int = 2,
) -> list:
    """Return every pair or triple of the given nodes, in the order they are listed.

    Entries of ``nodes`` may be plain ints (e.g. ``[0, 2, 4, 6]``) or lists
    (e.g. ``[[0], [2], [4], [6]]``); a plain int ``n`` is treated as ``[n]``.
    Each edge is the concatenation of the chosen entries, so a multi-element
    entry contributes all its qubits.

    Args:
        nodes: Node labels, ints or lists of ints.
        degree: Entries per edge, 2 or 3. Any other value gives an empty list.

    Returns:
        List of edges, one per combination of entries ``i < j`` (``< k``).
    """
    groups = [node if isinstance(node, list) else [node] for node in nodes]
    g = []
    if degree == 2:
        for i in range(len(groups)):
            for j in range(len(groups)):
                if i < j:
                    g.append(groups[i] + groups[j])
    elif degree == 3:
        for i in range(len(groups)):
            for j in range(len(groups)):
                for k in range(len(groups)):
                    if i < j and j < k:
                        g.append(groups[i] + groups[j] + groups[k])
    return g
