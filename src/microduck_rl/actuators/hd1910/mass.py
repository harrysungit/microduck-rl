"""HD-1910 mass model: heavier servos, and the masses weighed on our duck.

The MJCF bodies carry the XL330 build's masses: 18 g per servo housing,
0.737 kg in all. An HD-1910 weighs 21 g, so each of the 15 housings gains 3 g
at its centroid, and its body's mass, centre of mass and inertia follow by the
parallel-axis theorem.

Our duck was then weighed in parts (2026-11-28, metal servo horns fitted):
128.7 g per leg (LEG_MASS_KG) and 567.8 g for the head, trunk and battery,
825.2 g in all (TOTAL_MASS_KG). A leg is the subtree below its hip-yaw servo
(LEG_ROOTS); the two hip-yaw housings stay on trunk_base. A leg keeps its four
housings and scales the rest of it, 57.0 g in the model, to fill its weight:

- a housing is what the servo correction makes of it: the XL330's 18 g as a
  solid of uniform density in the shape of the XL330 mesh, where the body's
  mesh geom puts it, and the 3 g at its centroid;
- the rest of a body is its mass, first moment and inertia (about the body
  origin) less its housings';
- one factor per leg scales the rest's mass and inertia alike, so the rest
  keeps its centre of mass and radii of gyration. A body's centre of mass
  moves toward its housings; a body without one keeps its centre of mass.

The head and neck (subtree ``neck``) keep the model's 294.9 g: how the 567.8 g
splits between them and the trunk was not measured. trunk_base takes what is
left of TOTAL_MASS_KG, with its inertia scaled alike so its centre of mass and
radii of gyration stay put.

Editing the spec at load time leaves the MJCF and meshes untouched; the idea
follows qiaosiyi/microduck_rl_hd1910 (Apache-2.0).
"""

import mujoco
import numpy as np

SERVO_MESH = "xl330"
SERVO_HOUSINGS = 15
XL330_HOUSING_KG = 0.018
SERVO_DELTA_KG = 0.021 - XL330_HOUSING_KG
# Weighed on 2026-11-28: a leg 128 g with its metal servo horn 0.7 g; the head and trunk 457 g, the
# battery 108 g and the trunk's four metal servo horns 2.8 g.
LEG_MASS_KG = 0.1287
TOTAL_MASS_KG = 0.8252
LEG_ROOTS = ("yaw2roll", "bearing_roll")  # left, right: the body below each hip-yaw servo
PAYLOAD_BODY = "trunk_base"


def _matrix(six) -> np.ndarray:
    """MuJoCo fullinertia (ixx, iyy, izz, ixy, ixz, iyz) as a 3x3 matrix."""
    xx, yy, zz, xy, xz, yz = six
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _six(m: np.ndarray) -> list[float]:
    """A 3x3 inertia as MuJoCo fullinertia."""
    return [m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]]


def _point(mass: float, r: np.ndarray) -> np.ndarray:
    """Inertia of a point mass at r about the origin."""
    return mass * (r @ r * np.eye(3) - np.outer(r, r))


def _rotation(quat) -> np.ndarray:
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, np.asarray(quat, dtype=float))
    return rot.reshape(3, 3)


def _housing_frames(spec: mujoco.MjSpec):
    """The compiled spec, its XL330 mesh id, and body name -> (centroid, rotation) of each housing.

    Compiling moves each mesh geom to its mesh's centroid and turns it to the mesh's principal axes.
    """
    model = spec.compile()
    mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, SERVO_MESH)
    frames: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_dataid[g] != mesh:
            continue
        if model.geom_contype[g] or model.geom_conaffinity[g]:
            continue  # count each housing once, by its visual geom
        body = model.body(model.geom_bodyid[g]).name
        frames.setdefault(body, []).append((model.geom_pos[g].copy(), _rotation(model.geom_quat[g])))
    return model, mesh, frames


def servo_housings(spec: mujoco.MjSpec) -> dict[str, list[np.ndarray]]:
    """Body name -> centroids of its XL330 housing meshes, in the body frame."""
    return {body: [pos for pos, _ in frames] for body, frames in _housing_frames(spec)[2].items()}


def _solid(model: mujoco.MjModel, mesh: int, mass: float) -> np.ndarray:
    """Inertia about its centroid of a uniform solid shaped as a compiled mesh, in the mesh frame."""
    vert = slice(model.mesh_vertadr[mesh], model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh])
    face = slice(model.mesh_faceadr[mesh], model.mesh_faceadr[mesh] + model.mesh_facenum[mesh])
    spec = mujoco.MjSpec()
    shape = spec.add_mesh()
    shape.name = "solid"
    shape.uservert = model.mesh_vert[vert].ravel().tolist()
    shape.userface = model.mesh_face[face].ravel().tolist()
    body = spec.worldbody.add_body()
    body.add_freejoint()
    geom = body.add_geom()
    geom.type, geom.meshname, geom.mass = mujoco.mjtGeom.mjGEOM_MESH, "solid", mass
    one = spec.compile()
    if np.linalg.norm(one.body_ipos[1]) > 1e-6:
        raise ValueError(f"mesh {SERVO_MESH} is not centred on its centroid once compiled")
    rot = _rotation(one.body_iquat[1])
    return rot @ np.diag(one.body_inertia[1]) @ rot.T


def housing_inertia(spec: mujoco.MjSpec, mass_kg: float = XL330_HOUSING_KG) -> np.ndarray:
    """Inertia about its centroid of a uniform solid XL330 housing, in the frame of its mesh geom."""
    model, mesh, _ = _housing_frames(spec)
    return _solid(model, mesh, mass_kg)


def _rigid(inertia: np.ndarray) -> bool:
    """Positive principal moments that satisfy the triangle inequality."""
    a, b, c = np.linalg.eigvalsh(inertia)  # ascending
    return a > 0 and a + b >= c


def _subtree(model: mujoco.MjModel, root: str) -> list[str]:
    """``root`` and every body below it."""
    top = model.body(root).id
    names = []
    for b in range(model.nbody):
        a = b
        while a not in (0, top):
            a = model.body_parentid[a]
        if a == top:
            names.append(model.body(b).name)
    return names


def _scale_rest(body, housings, solid: np.ndarray, housing_kg: float, scale: float) -> None:
    """Scale a body's mass, first moment and inertia, less its housings', by ``scale``."""
    mass, com = body.mass, np.asarray(body.ipos, dtype=float)
    first, inertia = mass * com, _matrix(body.fullinertia) + _point(mass, com)  # about the body origin
    h_mass = housing_kg * len(housings)
    h_first = housing_kg * sum((pos for pos, _ in housings), np.zeros(3))
    h_inertia = sum((rot @ solid @ rot.T + _point(housing_kg, pos) for pos, rot in housings), np.zeros((3, 3)))
    rest_mass, rest_first, rest_inertia = mass - h_mass, first - h_first, inertia - h_inertia
    if rest_mass <= 0 or not _rigid(rest_inertia - _point(rest_mass, rest_first / rest_mass)):
        raise ValueError(f"{body.name}: what its housings leave is not a rigid body")
    new_mass = h_mass + scale * rest_mass
    new_com = (h_first + scale * rest_first) / new_mass
    body.mass, body.ipos = new_mass, new_com
    body.fullinertia = _six(h_inertia + scale * rest_inertia - _point(new_mass, new_com))


def apply_hd1910_mass(
    spec: mujoco.MjSpec,
    servo_delta_kg: float = SERVO_DELTA_KG,
    total_mass_kg: float = TOTAL_MASS_KG,
    leg_mass_kg: float | None = LEG_MASS_KG,
) -> mujoco.MjSpec:
    """Apply the HD-1910 mass model to ``spec`` in place and return it.

    ``leg_mass_kg=None`` leaves the legs as the servo correction makes them.
    """
    model, mesh, frames = _housing_frames(spec)
    found = sum(len(housings) for housings in frames.values())
    if found != SERVO_HOUSINGS:
        raise ValueError(f"expected {SERVO_HOUSINGS} {SERVO_MESH} housings, found {found}")

    for name, housings in frames.items():
        points = [pos for pos, _ in housings]
        body = spec.body(name)
        mass, com = body.mass, np.asarray(body.ipos, dtype=float)
        new_mass = mass + servo_delta_kg * len(points)
        new_com = (mass * com + servo_delta_kg * np.sum(points, axis=0)) / new_mass
        inertia = _matrix(body.fullinertia) + _point(mass, com - new_com)
        for p in points:
            inertia += _point(servo_delta_kg, p - new_com)
        body.mass, body.ipos = new_mass, new_com
        body.fullinertia = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]

    if leg_mass_kg is not None:
        housing_kg = XL330_HOUSING_KG + servo_delta_kg
        solid = _solid(model, mesh, XL330_HOUSING_KG)
        for root in LEG_ROOTS:
            leg = _subtree(model, root)
            kept = housing_kg * sum(len(frames.get(name, ())) for name in leg)
            if leg_mass_kg <= kept:
                raise ValueError(f"a {leg_mass_kg} kg leg is not heavier than its housings ({kept:.4f} kg)")
            scale = (leg_mass_kg - kept) / (sum(spec.body(name).mass for name in leg) - kept)
            for name in leg:
                _scale_rest(spec.body(name), frames.get(name, []), solid, housing_kg, scale)

    payload = total_mass_kg - sum(body.mass for body in spec.bodies)
    if payload < -1e-9:
        raise ValueError(f"total mass {total_mass_kg} kg is below the servo-corrected model's")
    payload = max(payload, 0.0)
    body = spec.body(PAYLOAD_BODY)
    scale = (body.mass + payload) / body.mass
    body.mass *= scale
    body.fullinertia = [v * scale for v in body.fullinertia]
    return spec
