# Thesis context: Neighborly polyhedra — handoff summary

Paste this into a new Claude session as background. It summarizes what was established
while exploring the code. Items marked **[verify]** come from memory and must be checked
against the original source before they go into the thesis.

## 1. The problem

A polyhedron is *(face-)neighborly* if every pair of faces shares an edge. Known examples:
the tetrahedron (4 faces, genus 0) and the Szilassi polyhedron (7 hexagonal faces, genus 1,
found 1977 **[verify year]**). Whether any other exists is open. The next candidate has
**12 faces on an orientable surface of genus 6**.

Dual problem: *vertex-neighborly* polyhedra (every pair of vertices joined by an edge).
Known: tetrahedron and Császár polyhedron (7 vertices, torus, 1949 **[verify]**). For 12
vertices, Schewe proved none of the 59 combinatorial types is realizable in R^3 **[verify
exact scope: arXiv:0801.2582]**. This does **not** settle the face version: polar duality
preserves realizability only for convex polyhedra.

## 2. Mathematical background

**Counting (Euler).** n faces, every pair sharing one edge, exactly 3 faces per vertex:
- E = n(n−1)/2, V = n(n−1)/3, F = n
- V − E + F = 2 − 2g  ⇒  **g = (n−3)(n−4)/12**
- Integer for n ≡ 0, 3, 4, 7 (mod 12): n = 4 (g=0), 7 (g=1), 12 (g=6), 15 (g=11), 16 (g=13), …

**Why 3 faces per vertex.** Each vertex has degree ≥ 3, so 3V ≤ 2E, giving
V − E + F ≤ n − n(n−1)/6. Equality (smallest genus) holds iff all vertices have degree 3 and
each face pair shares exactly one edge. Degree-4 vertices force a higher genus (for n=12:
g ≥ 7, since V − E + F must be even for orientable surfaces and degrees must sum to 2E=132).
At a degree-4 vertex, opposite faces touch only at a point, which does not count.
Geometrically, 4 planes through a point is non-generic. (This argument was derived in the
session, not taken from a source.)

**Existence of the combinatorics.** Ringel–Youngs (Map Color Theorem, 1968): K_n has a
triangular embedding in the orientable surface of genus (n−3)(n−4)/12 for all admissible n.
So the combinatorial structure always exists; the open question is geometric realizability
(flat polygons, no self-intersections).

**Terminology.**
- *Neighborly (2-neighborly) triangulation* of a surface / *triangular embedding of K_n* —
  the vertex-side object (what `topologies.txt` stores).
- Its dual is a *cubic (3-valent) map with n mutually adjacent regions* — the worst case of
  Heawood's map-coloring problem. (Note: "the Heawood graph" is one specific 14-vertex graph,
  the 1-skeleton of the Szilassi polyhedron, not the name of the family.)
- *Vertex-minimal triangulation*; *Möbius torus* (the unique 7-vertex torus triangulation).
- *Polyhedral / geometric realization*; *realizable* vs *non-realizable*.

**The 12-vertex case.** Altshuler, Bokowski, Schuchert, *Neighborly 2-Manifolds with 12
Vertices*, J. Combin. Theory Ser. A (1996), doi:10.1006/jcta.1996.0069: exactly **59**
combinatorially distinct orientable neighborly triangulations of the genus-6 surface.

## 3. How `topologies.txt` encodes a topology

Each line: `no.XX` followed by 44 triples over labels `0–9, a, b` (12 vertices).
- Read as a **triangulation**: each triple is a triangle; every vertex pair is an edge;
  every edge lies in exactly 2 triangles; triangles around each vertex form one 11-cycle.
- Read as the **face-neighborly polyhedron** (dual): each label is a **face**, each triple is
  a **vertex where those 3 faces meet**. Face i is an 11-gon whose corners are the triples
  containing i, ordered around its link cycle. Its 11 sides are shared with all 11 other faces.
- Triples do *not* triangulate faces. The tetrahedron is self-dual, which makes the two
  readings coincide only there.

Worked example (line no.01, vertex/face 0): triples `01a 01b 023 029 038 045 04a 058 067 069 07b`;
cyclic order 01a→04a→045→058→038→023→029→069→067→07b→01b; neighbour order around face 0:
1 a 4 5 8 3 2 9 6 7 b.

n=7 analogue (Szilassi/Császár): orbit of {0,1,3} and {0,2,3} under i → i+1 mod 7 (14 triples).

## 4. The reference implementation (Razorcross's NeighborlyPolyhedra, C++/Eigen)

Source of the "Razorcross" result (YouTube video by the repo author).
1. Loads one of the 59 topologies; `dual_graph` + `fix_face_ordering` produce the 12 face
   polygons (11-gons) and 44 vertices.
2. **Parametrization by planes**: x ∈ R^36, 12 planes stored as n·d. Each vertex =
   intersection of its 3 planes (`planes_to_v3ds`) — faces are planar by construction.
3. **Objective** (`objective_sum`) = #crossings + #intersections:
   - crossings: self-intersections of a face polygon (projected to 2D);
   - intersections: edges piercing the interior of a non-incident face (point-in-polygon),
     excluding cases already counted as crossings.
   0 would mean a true neighborly polyhedron.
4. **Optimizer** (`my_optimizer`): gradient-free population search. 32×10 random starts,
   keep best 32 clusters; each step adds Gaussian noise (σ=0.5) then scales by β=0.998;
   accept if better than own cost or within 1.25× global best; stragglers restart from a
   random cluster; early exit thresholds by iteration count. Optional symmetry enforcement
   (`make_symmetric_o4` etc.) ties planes together.
5. Loops over all 59 topologies forever; saves `shape_c<crossings>_i<intersections>_<iter>.obj`
   when crossings = 0 or total ≤ 10.
6. Quality polishing (`study_sample`): adaptive-σ local search with penalties for sharp/flat
   angles, extreme edge lengths, near-crossings.

**Result:** no topology reached 0. Best = topology 42 ("Razorcross"): 4 intersections or
4 crossings. Symmetric solutions (topologies 6, 37, 42, 49, 55, 58) tend to be best.
Empirical only, no optimality proof.

## 5. Own code: `neighborly.py` (Python, generates topologies)

Goal: generate topologies for any admissible n instead of relying on `topologies.txt`.
Design decision: generate the **triangulations** (equivalently rotation systems of K_n), not
cubic graphs — a cubic graph alone does not determine which cycles are faces.

**`neighborly_triangulations(n, up_to_isomorphism=True, seed=None)`** — backtracking generator:
- Fix vertex 0's link to the cycle 1-2-…-(n−1) (WLOG by relabeling).
- State: edge counts, third vertices per edge, used oriented edges, set of open edges
  (edges in exactly one triangle).
- Repeatedly pick the **most constrained open edge** (fewest candidate triangles; 0 ⇒ backtrack).
- Candidate triangle (v,u,w) for open edge u→v must: keep edge counts ≤ 2; keep a consistent
  **orientation** (only orientable surfaces embed in R^3); not close a vertex-link cycle
  shorter than n−1 (`closes_bad_cycle`). No open edges left ⇒ every link is a full
  (n−1)-cycle ⇒ neighborly.
- Isomorphism (relabeling + mirror): `canonical_form` = lexicographically smallest sorted
  triangle list over the n(n−1)·2 relabelings that normalize some vertex's link to 1..n−1.
  Duplicates are filtered on the fly with a seen-set.
- `seed` shuffles branch order (reproducible).

**`sample_triangulations(n, seed)`** — endless stream for large n: a fresh randomized search
per result (first solution only), deduplicated across restarts. Gives a spread-out sample
instead of near-identical neighbours from one DFS branch.

**No static files.** Everything is generated on demand. `KNOWN_COUNTS = {4: 1, 7: 1, 12: 59}`:
for these n the generator stops as soon as all classes are found, skipping the (much longer)
exhaustive confirmation of the rest of the search tree. For n ≥ 15 no complete count is
known, so there is no stopping point (use `sample_triangulations`).
- Repo `topologies.txt` verified in-session: 59 lines, each a valid orientable neighborly
  triangulation (66 edges, each in exactly 2 triangles), 59 pairwise non-isomorphic.
- n=12 discovery timeline (full search, before early stop was added): 10 types after 5 s,
  40 after 16 s, 55 after 40 s, 58 after 92 s, all 59 after 188 s. The exhaustive search
  had not finished after >8 more minutes.
- With the early stop: `neighborly_triangulations(12)` finishes in 3 min 40 s and its 59
  classes are **exactly the repo's 59** (compared by canonical form) — an independent
  reproduction of the Altshuler–Bokowski–Schuchert enumeration.
- n=15 sampling: 100 distinct types in 5 min 18 s (~3.2 s per type), seed=0.

**Known counts from the literature (orientable, non-isomorphic):** n=4: 1, n=7: 1,
n=12: 59. n=13 has no orientable ones (genus not an integer); its nonorientable count is
243,088,286, and n=12 has 182,200 nonorientable (Ellingham & Stephens **[verify]**).
n=15, 16, 19, …: no complete enumeration known; only lower bounds (exponentially many for
families such as K_{12s+3}; at least 3 for K19 by Lawrencenko–Negami–White) **[verify]**.
n=17 is not admissible ((17−3)(17−4)/12 is not an integer).

**Measurements so far.** n=4, 7: instant, 1 result each (asserted). n=12: ~18 s per result
early on (old canonical-filter version); full enumeration time not yet known — a timed run
comparing against the repo's 59 was started. n=15 sampling: ~3 s per distinct result.
Full n=15 enumeration is infeasible; the total count of n=15 types is unknown to us
(believed to be very large; per line ≈ 290 bytes).

**Related method:** Sulanke & Lutz, *Isomorphism-free lexicographic enumeration of
triangulated surfaces and 3-manifolds* (Europ. J. Combin. ~2009, arXiv 2006), program
`lextri`; Lutz's "Manifold Page" catalogue **[verify title, year, URL]**. Their method:
build the lexicographically sorted triangle list in order with backtracking, prune by
lex-min canonicity of partial lists. Our generator uses most-constrained-edge branching and
post-hoc canonical dedup instead.

## 6. Open items / ideas for the thesis experiment

- Get the full n=12 enumeration time and confirm it reproduces exactly the 59.
- Possible speedups: lex-min pruning à la Lutz on partial lists, or rewrite the core in C++.
- Feed generated n=15 topologies into the plane-based optimizer (port or reuse the C++ solver)
  and compare minimal crossing/intersection counts with the n=12 results.
- Measure sample diversity of `sample_triangulations` (not yet checked).
- Ringel's rule R* for rotation systems as an alternative generation method **[verify statement]**.

## 7. References (verify all before citing)

- Szilassi polyhedron; Császár polyhedron (Wikipedia entries as starting points).
- G. Ringel, *Map Color Theorem*, Springer 1974; Ringel & Youngs 1968.
- A. Altshuler, J. Bokowski, P. Schuchert, *Neighborly 2-Manifolds with 12 Vertices*,
  JCTA 75 (1996), doi:10.1006/jcta.1996.0069.
- L. Schewe, *Nonrealizable Minimal Vertex Triangulations of Surfaces*, arXiv:0801.2582.
- T. Sulanke, F. H. Lutz, *Isomorphism-free lexicographic enumeration of triangulated
  surfaces and 3-manifolds*, European J. Combin. (2009) **[verify]**.
- Reference repo: "NeighborlyPolyhedra" (Razorcross), C++ solver + 59 topologies + video.
