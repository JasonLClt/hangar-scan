"""Shared geometry helpers (no file access, safe for both sides)."""
import numpy as np


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Sensor pose: z axis (optical) from eye toward target, x right, y down."""
    eye = np.asarray(eye, float)
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    up = np.asarray(up, float)
    if abs(np.dot(z, up)) > 0.98:          # looking straight up or down
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T


def rotvec_to_R(w):
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def perturb(T, dpos, drot):
    """Apply a small world-frame error (translation dpos, rotation vector drot) to pose T."""
    out = T.copy()
    out[:3, :3] = rotvec_to_R(drot) @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + dpos
    return out


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti
