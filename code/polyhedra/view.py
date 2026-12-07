"""Show a polyhedron in an interactive 3D window (drag to rotate, right-drag to zoom)."""
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from polyhedra.geometry import Array
from polyhedra.topology import Face


def show(verts: Array, faces: list[Face], title: str = "") -> None:
    ax = plt.figure().add_subplot(projection="3d")
    cmap = plt.get_cmap("tab20")
    ax.add_collection3d(Poly3DCollection(
        [verts[f] for f in faces], facecolors=[cmap(i % 20) for i in range(len(faces))],
        edgecolors="k", linewidths=0.8, alpha=0.6))
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ax.auto_scale_xyz(*zip(lo, hi))
    ax.set_box_aspect(hi - lo)
    ax.set_title(title)
    plt.show()



if __name__ == "__main__":
    import sys

    from polyhedra.objfile import load_obj

    verts, faces, _ = load_obj(sys.argv[1])
    show(verts, faces, sys.argv[1])
