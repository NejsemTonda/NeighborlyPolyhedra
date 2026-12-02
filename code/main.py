#!/usr/bin/python3
import argparse

import numpy as np

from polyhedra.defects import count_crossings, count_intersections
from polyhedra.geometry import random_planes, vertices
from polyhedra.objfile import save_obj
from polyhedra.topology import load_triangulation, polyhedron
from polyhedra.view import show

parser = argparse.ArgumentParser(description="Random planes on a neighborly triangulation.")
parser.add_argument("-n", type=int, default=4, help="number of faces")
parser.add_argument("-t", "--topology", type=int, default=0, help="index of the triangulation")
parser.add_argument("-c", "--cached", action="store_true", help="use triangulations/trian{n}.txt if present")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("-s", "--save", metavar="FILE.obj", help="write the polyhedron to an OBJ file")
parser.add_argument("-d", "--display", action="store_true", help="open an interactive 3D view")


def main(args: argparse.Namespace) -> None:
    N = args.n
    tris = load_triangulation(N, args.topology, args.cached)
    faces, edges = polyhedron(tris, N)
    planes = random_planes(N, np.random.default_rng(args.seed))
    verts = vertices(planes, tris)
    c = count_crossings(verts, planes, faces)
    i = count_intersections(verts, planes, faces, edges)
    print("crossings:", c)
    print("intersections:", i)
    if args.save:
        save_obj(args.save, verts, faces)
    if args.display:
        show(verts, faces, f"{args.load or f'n={args.n}'}  crossings={c}  intersections={i}")


if __name__ == "__main__":
    main(parser.parse_args())
