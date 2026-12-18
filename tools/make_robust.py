"""Varied synthetic test objects for robustness checks (never read by the pipeline)."""
import numpy as np, trimesh
from trimesh.creation import box, cylinder, icosphere, annulus
from trimesh.transformations import rotation_matrix as R, translation_matrix as T

def place(m, xy, yaw_deg=0.0):
    m = m.copy(); m.apply_translation([0, 0, -m.bounds[0, 2]])
    m.apply_transform(R(np.radians(yaw_deg), [0, 0, 1]))
    m.apply_translation([xy[0], xy[1], 0]); return m

def cat(*ms):
    # boolean union so no hidden internal faces end up in the truth surface
    return trimesh.boolean.union([m for m in ms], engine='manifold')

objs = {}
# 1 tall thin column with a crossarm, off centre
objs["tall_mast"] = place(cat(cylinder(0.6, 11, sections=48, transform=T([0, 0, 5.5])),
                              box([5, 0.4, 0.4], transform=T([0, 0, 10.2])),
                              box([2.5, 2.5, 0.3], transform=T([0, 0, 0.15]))), (-21, -14), 20)
# 2 flat low plate, 8 x 5 x 0.15 m on short blocks
objs["flat_plate"] = place(cat(box([8, 5, 0.15], transform=T([0, 0, 0.375])),
                               *[box([0.3, 0.3, 0.3], transform=T([x, y, 0.15])) for x in (-3.5, 3.5) for y in (-2, 2)]), (9, 12), -33)
# 3 big hollow pipe section lying on two cradles (inside is reachable from the ends)
pipe = annulus(1.6, 1.8, 8, sections=64); pipe.apply_transform(R(np.pi / 2, [0, 1, 0])); pipe.apply_translation([0, 0, 2.3])
objs["hollow_pipe"] = place(cat(pipe, box([0.4, 3.0, 0.8], transform=T([-2.8, 0, 0.4])),
                                box([0.4, 3.0, 0.8], transform=T([2.8, 0, 0.4]))), (-6, 8), 65)
# 4 wide raised slab on thin legs (mostly underside surface)
objs["raised_table"] = place(cat(box([12, 4, 0.25], transform=T([0, 0, 3.0])),
                                 *[cylinder(0.12, 2.9, transform=T([x, y, 1.45])) for x in (-5.7, 5.7) for y in (-1.8, 1.8)]), (4, -10), 12)
# 5 object close to a wall and corner
objs["near_wall"] = place(cat(box([3, 2, 4], transform=T([0, 0, 2])), icosphere(3, 0.9, ).apply_translation([0, 0, 4.9])), (35.0, -30.5), 0)
# 6 small aircraft-like: fuselage + wing + tail, yawed
fus = cylinder(0.9, 14, sections=48); fus.apply_transform(R(np.pi / 2, [0, 1, 0])); fus.apply_translation([0, 0, 2.2])
nose = icosphere(3, 0.9); nose.apply_translation([7, 0, 2.2])
wing = box([2.5, 16, 0.2], transform=T([0.5, 0, 1.7])); tail = box([1.6, 0.15, 2.4], transform=T([-6.3, 0, 3.6]))
hst = box([1.2, 5, 0.12], transform=T([-6.3, 0, 2.6]))
gear = [cylinder(0.12, 1.3, transform=T([x, y, 0.65])) for x, y in ((4, 0), (0, 2), (0, -2))]
objs["mini_jet"] = place(cat(fus, nose, wing, tail, hst, *gear), (-12, -2), 137)
# 7 tiny part, 0.3 m
objs["tiny_part"] = place(cat(box([0.3, 0.2, 0.08]), cylinder(0.05, 0.2, transform=T([0.08, 0, 0.14]))), (-3, 25), 50)
# 8 tilted/irregular: rotated box resting on an edge-ish stand, plus a sphere — upside-down-ish overhang
cone = trimesh.creation.cone(1.5, 3.0); cone.apply_transform(R(np.pi, [1, 0, 0])); cone.apply_translation([0, 0, 3.6])
objs["inverted_cone"] = place(cat(cone, cylinder(0.25, 0.6, transform=T([0, 0, 0.3]))), (22, 5), 0)

for k, m in objs.items():
    m.export(f"data/robust/{k}.stl"); print(k, m.bounds.round(2).tolist(), round(m.area, 1), "m2")
