"""Load a neighborly triangulation and derive the polyhedron's combinatorics from it."""
from itertools import islice
from pathlib import Path

from triangulations.neighborly import neighborly_triangulations

CACHE_DIR = Path(__file__).parent.parent / "triangulations"
REPO_TOPOLOGIES = Path(__file__).parent.parent / "tmp/NeighborlyPolyhedra/topologies.txt"

Triangle = tuple[int, int, int]  # three faces meeting at one polyhedron vertex
Face = list[int]                 # polyhedron vertex indices in cyclic order
Edge = tuple[int, int]           # polyhedron vertex indices, smaller first


def load_triangulation(n: int, index: int = 0, cached: bool = False) -> list[Triangle]:
    """Return the index-th triangulation of K_n as a list of (a, b, c) triples."""
    path = CACHE_DIR / f"trian{n}.txt"
    if cached and path.exists():
        line = path.read_text().splitlines()[index]
        return [(int(t[0], 36), int(t[1], 36), int(t[2], 36)) for t in line.split()]
    tris = next(islice(neighborly_triangulations(n), index, None), None)
    if tris is None:
        raise IndexError(f"triangulation {index} for n={n} does not exist")
    return [(a, b, c) for a, b, c in tris]


def repo_topology(index: int, path: Path = REPO_TOPOLOGIES) -> list[Triangle]:
    """index-th (0-based) line of a topologies.txt-style file (optional "no.XX" name first)."""
    line = [l for l in Path(path).read_text().splitlines() if l.strip()][index]
    return [(int(t[0], 36), int(t[1], 36), int(t[2], 36)) for t in line.split() if len(t) == 3]


def polyhedron(tris: list[Triangle], n: int) -> tuple[list[Face], list[Edge]]:
    """Faces and edges of the polyhedron dual to the triangulation.

    Polyhedron vertex k is triangle k (where its three planes meet). Face i is the
    cycle of triangles around triangulation vertex i. Edge (k, l) joins the two
    triangles that share a triangulation edge.
    """
    faces: list[Face] = []
    for i in range(n):
        around = {k: [v for v in t if v != i] for k, t in enumerate(tris) if i in t}
        start = next(iter(around))
        cycle, v = [start], around[start][1]
        while True:  # walk the link of i: next triangle shares link vertex v
            k = next(k for k, e in around.items() if v in e and k != cycle[-1])
            if k == start:
                break
            cycle.append(k)
            a, b = around[k]
            v = b if a == v else a
        faces.append(cycle)
    return faces, edges_of(faces)


def edges_of(faces: list[Face]) -> list[Edge]:
    """All polygon sides of the faces, each once."""
    return sorted({(min(f[j], f[j - 1]), max(f[j], f[j - 1])) for f in faces for j in range(len(f))})
