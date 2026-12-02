"""Save/load a polyhedron as Wavefront OBJ (same format as the reference repo's solutions)."""
import numpy as np


def save_obj(path, verts, faces):
    with open(path, "w") as f:
        f.writelines(f"v {x:.10f} {y:.10f} {z:.10f}\n" for x, y, z in verts)
        f.writelines("f " + " ".join(str(k + 1) for k in face) + "\n" for face in faces)


def load_obj(path):
    """Return (verts, faces, planes); planes are fitted to the faces in polar form a.p = 1."""
    verts, faces = [], []
    for line in open(path):
        p = line.split()
        if p and p[0] == "v":
            verts.append([float(x) for x in p[1:4]])
        elif p and p[0] == "f":
            faces.append([int(x.split("/")[0]) - 1 for x in p[1:]])
    verts = np.array(verts)
    planes = np.array([np.linalg.lstsq(verts[f], np.ones(len(f)), rcond=None)[0] for f in faces])
    return verts, faces, planes
