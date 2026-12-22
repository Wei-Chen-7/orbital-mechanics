"""Barnes-Hut tree-code gravity -- O(N log N) in 2D (quadtree) or 3D (octree).

The direct sum in :mod:`nbody.forces` costs O(N^2), which becomes the
bottleneck well before "galaxy" sizes.  Barnes-Hut recursively partitions space
into a tree -- a quadtree in 2D, an octree in 3D -- and when a group of distant
bodies subtends a small enough angle (cell width / distance < ``theta``) it is
replaced by its center of mass.  That drops the per-step cost to O(N log N) at
the price of a controlled, ``theta``-dependent force error -- which
``tests/test_barnes_hut.py`` checks against the exact direct sum in both 2D and
3D.

Plug it into the integrators with::

    from nbody.barnes_hut import barnes_hut_accelerations
    traj = simulate(system, dt, n, acc_func=barnes_hut_accelerations(theta=0.5))

The implementation is dimension-agnostic: a cell has ``2**D`` children, indexed
by one bit per axis.  Both the construction and the traversal go through the
tree one level at a time, so each level is a handful of NumPy array operations
instead of a Python loop over nodes.  The API mirrors
:func:`nbody.forces.accelerations`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Bodies whose forces are evaluated together.  Bounds the memory of the
# traversal for large N; it has no effect on the result beyond round-off.
_BLOCK = 512


class _Node:
    """A (hyper)cubic cell holding the aggregate mass of its subtree.

    ``center`` and ``com`` are length-``D`` lists of floats; ``half`` is the
    half-width of the cell.  A node is a leaf (one ``body``, or ``body == -1``
    for a bucket of near-coincident bodies) or an internal node with ``2**D``
    ``children``, the empty ones being ``None``.
    """

    __slots__ = ("center", "half", "mass", "com", "body", "children")

    def __init__(self, center, half, mass, com, body):
        self.center = center
        self.half = half
        self.mass = mass
        self.com = com
        self.body = body
        self.children = None


@dataclass
class _Tree:
    """The tree as flat arrays, one row per (non-empty) cell; row 0 is the root.

    The children of a cell occupy consecutive rows starting at
    ``first_child``; a leaf has ``n_children == 0``.
    """

    center: np.ndarray  # (M, D)
    half: np.ndarray  # (M,)
    mass: np.ndarray  # (M,)
    com: np.ndarray  # (M, D)
    body: np.ndarray  # (M,) body index for one-body leaves, else -1
    octant: np.ndarray  # (M,) which child of its parent the cell is
    first_child: np.ndarray  # (M,)
    n_children: np.ndarray  # (M,)


def _bounds(positions):
    """Center and half-width of a cube enclosing all bodies."""
    mins = positions.min(axis=0)
    maxs = positions.max(axis=0)
    center = list(0.5 * (mins + maxs))
    half = 0.5 * float(np.max(maxs - mins))
    half = half * 1.0000001 + 1e-12  # pad so all points are strictly inside
    return center, half


def _build(positions, masses, max_depth):
    """Build the flat tree level by level, splitting every cell that holds more
    than one body until ``max_depth`` (where they are bucketed together)."""
    n, d = positions.shape
    root_center, half = _bounds(positions)
    centers = np.array([root_center])
    octants = np.zeros(1, dtype=np.intp)
    first = np.zeros(1, dtype=np.intp)  # one representative body per cell
    bodies = np.arange(n)  # bodies still being sorted into cells ...
    cell = np.zeros(n, dtype=np.intp)  # ... and the cell each one is in
    axis_bits = 1 << np.arange(d)

    levels = []
    n_nodes = 0
    depth = 0
    while len(centers):
        n_cells = len(centers)
        n_nodes += n_cells
        count = np.bincount(cell, minlength=n_cells)

        # Center of mass, measured from the representative body: this makes it
        # exact (no round-off) when all bodies in the cell share one position,
        # which the self-interaction check in _forces_on relies on.
        m = masses[bodies]
        mass = np.bincount(cell, weights=m, minlength=n_cells)
        origin = positions[first]
        offset = (positions[bodies] - origin[cell]) * m[:, None]
        moment = np.column_stack([
            np.bincount(cell, weights=offset[:, k], minlength=n_cells)
            for k in range(d)
        ])
        # Massless cells exert no force; any finite center of mass will do.
        com = origin + moment / np.where(mass == 0.0, 1.0, mass)[:, None]

        split = (count > 1) & (depth < max_depth)
        keep = split[cell]
        node_body = np.where(count == 1, first, -1)
        bodies, cell = bodies[keep], cell[keep]

        # Sort the remaining bodies into child cells.
        upper = positions[bodies] >= centers[cell]
        key = (cell << d) | (upper @ axis_bits)
        key, rep, child_cell = np.unique(key, return_index=True,
                                         return_inverse=True)
        parent = key >> d
        n_children = np.bincount(parent, minlength=n_cells)
        first_child = n_nodes + np.cumsum(n_children) - n_children
        levels.append((centers, np.full(n_cells, half), mass, com, node_body,
                       octants, first_child, n_children))

        half *= 0.5
        octants = key & ((1 << d) - 1)
        centers = centers[parent] + np.where(upper[rep], half, -half)
        first = bodies[rep]
        cell = child_cell
        depth += 1

    return _Tree(*(np.concatenate(column) for column in zip(*levels)))


def build_tree(positions, masses, max_depth=64):
    """Build the tree over all bodies (2D or 3D) and return its root node."""
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    tree = _build(positions, masses, max_depth)
    nodes = [
        _Node(*row)
        for row in zip(tree.center.tolist(), tree.half.tolist(),
                       tree.mass.tolist(), tree.com.tolist(),
                       tree.body.tolist())
    ]
    for i in np.flatnonzero(tree.n_children):
        nodes[i].children = [None] * (1 << positions.shape[1])
        start = tree.first_child[i]
        for c in range(start, start + tree.n_children[i]):
            nodes[i].children[tree.octant[c]] = nodes[c]
    return nodes[0]


def _forces_on(tree, points, G, softening, theta):
    """Accelerations at ``points`` (K, D) by walking the tree.

    All points descend together: the frontier is a list of (point, node) pairs,
    each of which either contributes a force or is replaced by one pair per
    child of its node.
    """
    n, d = points.shape
    soft2 = softening * softening
    # Opening criterion ``width < theta * distance``, squared.
    width2 = (2.0 * tree.half) ** 2
    theta2 = theta * theta
    is_leaf = tree.n_children == 0

    acc = np.zeros((n, d))
    target = np.arange(n)
    node = np.zeros(n, dtype=np.intp)
    while len(node):
        dx = tree.com[node] - points[target]
        dist2 = np.einsum("ij,ij->i", dx, dx) + soft2

        # A cell far enough away acts as a single mass.  A leaf always does,
        # except on the target body itself (zero separation).
        use = np.where(is_leaf[node], dist2 != soft2,
                       width2[node] < theta2 * dist2)
        near = dist2[use]
        pull = tree.mass[node[use]] / (near * np.sqrt(near))
        hit = target[use]
        for k in range(d):
            acc[:, k] += np.bincount(hit, weights=pull * dx[use, k],
                                     minlength=n)

        # Open the other cells (leaves have no children, so they drop out).
        opened = node[~use]
        n_children = tree.n_children[opened]
        target = np.repeat(target[~use], n_children)
        # Rows first_child, first_child + 1, ... for each opened cell.
        run_start = np.cumsum(n_children) - n_children
        node = (np.repeat(tree.first_child[opened] - run_start, n_children)
                + np.arange(len(target)))
    return G * acc


def accelerations_bh(positions, masses, G=1.0, softening=0.0, theta=0.5,
                     max_depth=64):
    """Barnes-Hut acceleration of every body (2D quadtree or 3D octree)."""
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if positions.shape[1] not in (2, 3):
        raise ValueError("Barnes-Hut supports 2D or 3D positions only")

    tree = _build(positions, masses, max_depth)
    return np.concatenate([
        _forces_on(tree, positions[i:i + _BLOCK], G, softening, theta)
        for i in range(0, len(positions), _BLOCK)
    ])


def barnes_hut_accelerations(theta=0.5, max_depth=64):
    """Return an ``acc_func`` closure for :func:`nbody.integrators.simulate`."""

    def acc(positions, masses, G, softening):
        return accelerations_bh(positions, masses, G, softening, theta, max_depth)

    return acc
