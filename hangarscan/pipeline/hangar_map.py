"""Hangar map, built from the hangar STL (the only STL the pipeline may read)."""
import numpy as np
import trimesh

from .icp import Reference


class HangarMap:
    def __init__(self, hangar_stl, grid=0.25, sample_spacing=0.10, seed=0):
        self.mesh = trimesh.load(hangar_stl, force="mesh")
        lo, hi = self.mesh.bounds
        self.lo = lo.copy()
        self.grid = grid
        self.shape = np.ceil((hi - lo) / grid).astype(int) + 1
        # dense surface samples: localisation reference and "near hangar" mask
        n = int(self.mesh.area / sample_spacing**2)
        pts, fi = trimesh.sample.sample_surface_even(self.mesh, n, seed=seed)
        self.samples = np.asarray(pts)
        self.sample_normals = self.mesh.face_normals[fi]
        self.near = np.zeros(self.shape, bool)
        # floor is handled by a height test, so leave it out of the mask
        # (a dilated floor mask would delete the lowest 0.5 m of the object)
        # (also leave out the slab underside and edges below the floor: dilated, they
        #  would reach 0.25 m above the floor and delete the bottom of every object)
        not_floor = ~((self.samples[:, 2] < lo[2] + 0.6) & (np.abs(self.sample_normals[:, 2]) > 0.9))
        not_floor &= self.samples[:, 2] > 0.02
        ijk = self.index(self.samples[not_floor])
        self.near[tuple(ijk.T)] = True
        # dilate by three cells (~0.75 m): lidar angular noise at 40 m is ~0.15 m
        from scipy.ndimage import binary_dilation
        self.near = binary_dilation(self.near, iterations=3)
        # interior = the clear floor box, from the mesh bounds minus wall thickness
        self.interior_lo = lo + np.array([0.6, 0.6, 0.0])
        self.interior_hi = hi - np.array([0.6, 0.6, 0.6])
        self.floor_z = 0.0
        self._ref = None

    def index(self, pts):
        ijk = np.floor((pts - self.lo) / self.grid).astype(int)
        return np.clip(ijk, 0, self.shape - 1)

    def is_structure(self, pts):
        """Near walls, roof or fixed structure (not the floor)."""
        return self.near[tuple(self.index(pts).T)]

    def is_hangar(self, pts):
        """True for points on or near the hangar structure (walls, roof, floor)."""
        near = self.near[tuple(self.index(pts).T)]
        # lidar range noise at 15-25 m is several cm, so the floor band is 0.25 m
        # for lidar data (scanner data uses is_structure plus a 10 mm floor cut)
        return near | (pts[:, 2] < self.floor_z + 0.25)

    def reference(self, stride=4):
        if self._ref is None:
            s = slice(None, None, stride)
            self._ref = Reference(self.samples[s], self.sample_normals[s])
        return self._ref
