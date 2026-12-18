"""TRUTH SIDE. The only module that opens the object STL.

It answers physical questions on behalf of the simulator: where does a ray hit,
does a robot body touch something. The pipeline never imports this package;
the executor passes sensor measurements across the boundary instead.
"""
import numpy as np
import point_cloud_utils as pcu
import trimesh
from scipy.spatial import cKDTree
from trimesh.ray.ray_pyembree import RayMeshIntersector

HANGAR, OBJECT = 0, 1


class TruthWorld:
    def __init__(self, hangar_stl, object_stl):
        self.hangar = trimesh.load(hangar_stl, force="mesh")
        self.object = trimesh.load(object_stl, force="mesh")
        self.scene = trimesh.util.concatenate([self.hangar, self.object])
        self.n_hangar_faces = len(self.hangar.faces)
        self._rays = RayMeshIntersector(self.scene)
        self._normals = self.scene.face_normals
        # dense surface samples for fast clearance queries (collision checks)
        self._kd = {}
        for name, mesh, sp in (("object", self.object, 0.02), ("hangar", self.hangar, 0.08)):
            n = int(min(mesh.area / sp**2, 6e6))
            pts, _ = trimesh.sample.sample_surface(mesh, n, seed=7)
            spacing = np.sqrt(mesh.area / max(len(pts), 1))
            self._kd[name] = (cKDTree(pts, balanced_tree=False, compact_nodes=False), 1.2 * spacing)   # random samples: allow for gaps
        self._mesh_vf = {
            HANGAR: (np.asarray(self.hangar.vertices, np.float64), np.asarray(self.hangar.faces, np.int32)),
            OBJECT: (np.asarray(self.object.vertices, np.float64), np.asarray(self.object.faces, np.int32)),
        }

    def raycast(self, origins, dirs, max_range):
        """First hit per ray. Returns (hit_mask, dist, normal, mesh_id)."""
        n = len(dirs)
        origins = np.broadcast_to(origins, (n, 3)).astype(np.float64)
        tri = self._rays.intersects_first(origins, dirs)
        hit = tri >= 0
        dist = np.full(n, np.inf)
        normal = np.zeros((n, 3))
        mesh_id = np.full(n, -1, np.int8)
        if hit.any():
            idx = np.nonzero(hit)[0]
            t = tri[idx]
            # exact distance along the ray to the hit triangle's plane
            p0 = self.scene.vertices[self.scene.faces[t, 0]]
            nrm = self._normals[t]
            denom = np.einsum("ij,ij->i", dirs[idx], nrm)
            denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
            dist[idx] = np.einsum("ij,ij->i", p0 - origins[idx], nrm) / denom
            normal[idx] = nrm
            mesh_id[idx] = np.where(t < self.n_hangar_faces, HANGAR, OBJECT)
        hit &= dist <= max_range
        return hit, dist, normal, mesh_id

    def clearance(self, points):
        """Distance from each query point to the hangar and to the object.
        Uses dense surface samples; the sample spacing is subtracted, so the
        value never over-states the true clearance by more than a few mm."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        out = {}
        for name, (tree, slack) in self._kd.items():
            # only nearby surfaces matter for collisions; beyond 3 m report 3 m
            d, _ = tree.query(pts, k=1, workers=1, distance_upper_bound=3.0)
            out[name] = np.minimum(d, 3.0) - slack
        return out

    def clearance_exact(self, points):
        """Exact point-to-mesh distance (slow: rebuilds a BVH on every call)."""
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        n = len(pts)
        if n == 1:
            # point_cloud_utils returns wrong distances for a single query point
            pts = np.vstack([pts, pts])
        out = {}
        for mid, name in ((HANGAR, "hangar"), (OBJECT, "object")):
            V, F = self._mesh_vf[mid]
            d, _, _ = pcu.closest_points_on_mesh(pts, V, F)
            out[name] = np.asarray(d)[:n]
        return out
