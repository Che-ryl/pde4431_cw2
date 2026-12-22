"""PDE4431 CW2 - R-P-R-R manipulator pick-and-place simulation.

This project extends the supplied starter kinematics.py.

Robot joints:
    J1: Revolute   - base yaw about vertical z axis
    J2: Prismatic  - vertical column slide (required prismatic joint)
    J3: Revolute   - shoulder pitch
    J4: Revolute   - elbow pitch

Run:
    python -m pip install -r requirements.txt
    python kinematics.py

The simulation shows three separate objects being picked up from the floor,
carried by the end effector, and released on three shelves. The objects are
represented by coloured square markers because the coursework only requires
showing the end-effector position; a physical gripper is not modelled.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# =============================================================================
# 1. KINEMATIC PARAMETERS (metres)
# =============================================================================
L0 = 0.30                       # fixed height of the base column
L3 = 0.50                       # upper arm: shoulder -> elbow
L4 = 0.40                       # forearm: elbow -> end effector
D2_MIN, D2_MAX = 0.0, 0.50     # prismatic joint travel

# Animation settings. Increase STEPS for smoother but slower motion.
STEPS = 22
FRAME_DELAY = 0.015
OBJECT_SIZE = 0.04              # half-height of the visual object marker (m)
HOVER_HEIGHT = 0.14             # safe approach/retreat distance (m)


def dh_table(q: np.ndarray | list[float]) -> list[list[float]]:
    """Return standard D-H rows [theta, d, a, alpha].

    q = [theta1 (rad), d2 (m), theta3 (rad), theta4 (rad)].
    """
    t1, d2, t3, t4 = q
    return [
        [t1,  L0, 0.0, 0.0],        # J1 revolute
        [0.0, d2, 0.0, np.pi / 2],  # J2 prismatic
        [t3,  0.0, L3, 0.0],        # J3 shoulder revolute
        [t4,  0.0, L4, 0.0],        # J4 elbow revolute
    ]


def dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Homogeneous transform from frame i-1 to frame i (standard D-H)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ], dtype=float)


def forward_kinematics(q: np.ndarray | list[float]) -> np.ndarray:
    """Return xyz positions for the base and each successive D-H frame."""
    T = np.eye(4)
    points = [T[:3, 3].copy()]
    for row in dh_table(q):
        T = T @ dh_matrix(*row)
        points.append(T[:3, 3].copy())
    return np.asarray(points)


def inverse_kinematics(x: float, y: float, z: float) -> np.ndarray:
    """Solve the R-P-R-R arm for a required end-effector position.

    The base angle is obtained from atan2(y, x). The vertical prismatic value
    is selected from its allowed range, and the remaining two joints are
    solved as a 2-link planar arm using the cosine rule.

    The negative-elbow solution is selected for a consistent arm posture.
    A small search over d2 chooses a non-singular posture near the middle of
    the prismatic travel. Raises ValueError when the point is unreachable.
    """
    x, y, z = float(x), float(y), float(z)
    theta1 = np.arctan2(y, x)
    r = float(np.hypot(x, y))

    candidates: list[tuple[float, np.ndarray]] = []
    # A fine search is adequate because d2 is a redundant degree of freedom.
    for d2 in np.linspace(D2_MIN, D2_MAX, 501):
        h = z - L0 - d2
        cos_theta4 = (r * r + h * h - L3 * L3 - L4 * L4) / (2.0 * L3 * L4)
        if cos_theta4 < -1.0 - 1e-10 or cos_theta4 > 1.0 + 1e-10:
            continue

        cos_theta4 = float(np.clip(cos_theta4, -1.0, 1.0))
        theta4 = -float(np.arccos(cos_theta4))
        theta3 = float(
            np.arctan2(h, r)
            - np.arctan2(L4 * np.sin(theta4), L3 + L4 * np.cos(theta4))
        )

        # Prefer a central slide position and avoid fully straight elbow poses.
        slide_cost = ((d2 - 0.5 * (D2_MIN + D2_MAX)) / (D2_MAX - D2_MIN)) ** 2
        singularity_cost = 0.015 / (abs(np.sin(theta4)) + 0.05)
        score = float(slide_cost + singularity_cost)
        candidates.append((score, np.array([theta1, d2, theta3, theta4], dtype=float)))

    if not candidates:
        reach = L3 + L4
        raise ValueError(
            f"Target ({x:.3f}, {y:.3f}, {z:.3f}) m is outside the robot workspace. "
            f"Horizontal radius={r:.3f} m; maximum two-link reach={reach:.3f} m."
        )

    candidates.sort(key=lambda item: item[0])
    q = candidates[0][1]

    # Verify the solution against the actual D-H forward-kinematics model.
    reached = forward_kinematics(q)[-1]
    error = float(np.linalg.norm(reached - np.array([x, y, z])))
    if error > 1e-6:
        raise RuntimeError(f"IK verification failed: position error is {error:.3e} m")
    return q


def to_degrees(q: np.ndarray | list[float]) -> list[float]:
    """Convert joint vector to [deg, m, deg, deg] for display."""
    t1, d2, t3, t4 = q
    return [float(np.degrees(t1)), float(d2), float(np.degrees(t3)), float(np.degrees(t4))]


# =============================================================================
# 2. PICKUP AND SHELF POSITIONS
# =============================================================================
# Each floor object is represented by its centre. Its centre is OBJECT_SIZE
# above the floor so that the marker visibly rests on z=0.
OBJECTS = {
    "Object 1": {
        "pick": (0.60, 0.00, OBJECT_SIZE),
        "color": "darkorange",
        "shelf": "Shelf 1",
    },
    "Object 2": {
        "pick": (0.48, 0.28, OBJECT_SIZE),
        "color": "mediumseagreen",
        "shelf": "Shelf 2",
    },
    "Object 3": {
        "pick": (0.48, -0.28, OBJECT_SIZE),
        "color": "mediumpurple",
        "shelf": "Shelf 3",
    },
}

# Shelf positions specify the centre of the object when it is released.
# The shelf surface is OBJECT_SIZE below this point.
SHELVES = {
    "Shelf 1": {"place": (0.50, 0.50, 0.30 + OBJECT_SIZE)},
    "Shelf 2": {"place": (-0.20, 0.65, 0.60 + OBJECT_SIZE)},
    "Shelf 3": {"place": (-0.55, -0.35, 0.90 + OBJECT_SIZE)},
}

# Mutable task state. Each object starts on the floor.
object_state: dict[str, str] = {name: "floor" for name in OBJECTS}
carrying: str | None = None

# A comfortable home pose; checked using the same forward-kinematics model.
HOME_Q = np.array([0.0, 0.25, np.radians(20.0), np.radians(-70.0)])
current_q = HOME_Q.copy()


# =============================================================================
# 3. 3D VISUALISATION
# =============================================================================
fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")
plt.subplots_adjust(bottom=0.20)


def _draw_shelf(name: str, position: tuple[float, float, float]) -> None:
    """Draw one square shelf top at its actual surface height."""
    x, y, object_centre_z = position
    z = object_centre_z - OBJECT_SIZE
    half = 0.14
    xs = [x - half, x + half, x + half, x - half, x - half]
    ys = [y - half, y - half, y + half, y + half, y - half]
    ax.plot(xs, ys, [z] * len(xs), color="saddlebrown", linewidth=3)
    ax.plot([x - half, x + half], [y, y], [z, z], color="peru", linewidth=1)
    ax.plot([x, x], [y - half, y + half], [z, z], color="peru", linewidth=1)
    ax.text(x, y, z + 0.035, name, color="saddlebrown", ha="center")


def _draw_objects(ee_position: np.ndarray) -> None:
    """Draw all objects at their floor, carried, or released positions."""
    for name, info in OBJECTS.items():
        state = object_state[name]
        if state == "floor":
            position = np.asarray(info["pick"], dtype=float)
        elif state == "placed":
            position = np.asarray(SHELVES[info["shelf"]]["place"], dtype=float)
        elif state == "carried":
            position = ee_position.copy()
        else:  # Defensive fallback for an unexpected state.
            continue

        ax.scatter(
            position[0], position[1], position[2],
            s=170, marker="s", color=info["color"],
            edgecolors="black", linewidths=0.8, depthshade=False,
            label=name,
        )
        if state == "carried":
            ax.text(position[0], position[1], position[2] + 0.07,
                    f"Gripping {name}", ha="center", color=info["color"])


def draw_robot(q: np.ndarray, title: str = "Robot ready") -> None:
    """Redraw robot, shelves, objects, and the end-effector/gripper marker."""
    ax.cla()
    pts = forward_kinematics(q)
    ee = pts[-1]

    # Links and joint centres.
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-", color="steelblue", linewidth=5,
            label="Robot links")
    ax.scatter(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2],
               s=48, color="black", depthshade=False, label="Joints")

    # Simple visual gripper: two red fingers beside the end-effector point.
    finger_gap = 0.045
    finger_length = 0.075
    for sign in (-1.0, 1.0):
        ax.plot(
            [ee[0] + sign * finger_gap, ee[0] + sign * finger_gap],
            [ee[1], ee[1]],
            [ee[2] - finger_length / 2, ee[2] + finger_length / 2],
            color="crimson", linewidth=3,
        )
    ax.scatter(*ee, s=65, color="red", depthshade=False, label="End effector")

    # Floor reference and shelves.
    floor_x = [-0.95, 0.95, 0.95, -0.95, -0.95]
    floor_y = [-0.95, -0.95, 0.95, 0.95, -0.95]
    ax.plot(floor_x, floor_y, [0.0] * 5, color="gray", linewidth=1, alpha=0.45)
    for shelf_name, shelf_info in SHELVES.items():
        _draw_shelf(shelf_name, shelf_info["place"])

    _draw_objects(ee)

    ax.set_title(title, pad=18)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_zlim(0.0, 1.25)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=25, azim=-55)
    ax.set_box_aspect((1, 1, 0.8))
    ax.legend(loc="upper left", fontsize=8)
    fig.canvas.draw_idle()


def _interpolate_joint_angles(q_start: np.ndarray, q_end: np.ndarray, s: float) -> np.ndarray:
    """Interpolate revolute joints along their shortest angular path."""
    target = np.asarray(q_end, dtype=float).copy()
    start = np.asarray(q_start, dtype=float)
    for index in (0, 2, 3):
        delta = (target[index] - start[index] + np.pi) % (2.0 * np.pi) - np.pi
        target[index] = start[index] + delta
    return start + float(s) * (target - start)


def animate_to(target_xyz: tuple[float, float, float], label: str,
               steps: int = STEPS) -> None:
    """Move the robot smoothly to a Cartesian target using inverse kinematics."""
    global current_q
    q_target = inverse_kinematics(*target_xyz)
    q_start = current_q.copy()

    for s in np.linspace(0.0, 1.0, max(2, int(steps))):
        q = _interpolate_joint_angles(q_start, q_target, float(s))
        current_q = q
        ee = forward_kinematics(q)[-1]
        draw_robot(q, f"{label}\nEnd effector: ({ee[0]:.2f}, {ee[1]:.2f}, {ee[2]:.2f}) m")
        plt.pause(FRAME_DELAY)

    current_q = q_target


# =============================================================================
# 4. PICK-AND-PLACE SEQUENCE
# =============================================================================
def reset_task() -> None:
    """Return all three objects to the floor and move the arm to home."""
    global current_q, carrying
    object_state.update({name: "floor" for name in OBJECTS})
    carrying = None
    current_q = HOME_Q.copy()
    draw_robot(current_q, "Home pose - all three objects on the floor")
    plt.pause(0.2)


def pick_and_place(object_name: str) -> None:
    """Pick one floor object, carry it to its assigned shelf, and release it."""
    global carrying
    if object_name not in OBJECTS:
        raise KeyError(f"Unknown object: {object_name}")
    if object_state[object_name] == "placed":
        draw_robot(current_q, f"{object_name} is already on its shelf")
        return
    if carrying is not None:
        raise RuntimeError(f"Robot is already carrying {carrying}")

    pick_x, pick_y, pick_z = OBJECTS[object_name]["pick"]
    shelf_name = OBJECTS[object_name]["shelf"]
    place_x, place_y, place_z = SHELVES[shelf_name]["place"]

    # 1. Approach above the object, then lower the end effector to its centre.
    animate_to((pick_x, pick_y, pick_z + HOVER_HEIGHT), f"Approaching {object_name}")
    animate_to((pick_x, pick_y, pick_z), f"Lowering to pick up {object_name}")

    # 2. Attach the object to the end effector. It now follows every robot frame.
    carrying = object_name
    object_state[object_name] = "carried"
    draw_robot(current_q, f"{object_name} picked up - object attached to gripper")
    plt.pause(0.25)

    # 3. Lift, transfer above the correct shelf, and lower onto the shelf.
    animate_to((pick_x, pick_y, pick_z + HOVER_HEIGHT), f"Lifting {object_name}")
    animate_to((place_x, place_y, place_z + HOVER_HEIGHT),
               f"Moving {object_name} above {shelf_name}")
    animate_to((place_x, place_y, place_z), f"Placing {object_name} on {shelf_name}")

    # 4. Release the object. It remains on the shelf while the robot retreats.
    object_state[object_name] = "placed"
    carrying = None
    draw_robot(current_q, f"{object_name} released on {shelf_name}")
    plt.pause(0.25)
    animate_to((place_x, place_y, place_z + HOVER_HEIGHT),
               f"Retreating from {shelf_name}")


def run_full_sequence() -> None:
    """Reset and complete all three floor-to-shelf transfers in order."""
    reset_task()
    for object_name in OBJECTS:
        pick_and_place(object_name)
    draw_robot(current_q, "Complete: all three objects placed on their shelves")


# =============================================================================
# 5. INTERACTIVE CONTROLS
# =============================================================================
def _make_pick_callback(object_name: str):
    def callback(_event) -> None:
        try:
            pick_and_place(object_name)
        except (ValueError, RuntimeError, KeyError) as exc:
            print(f"Could not complete {object_name}: {exc}")
    return callback


def _run_all_callback(_event) -> None:
    try:
        run_full_sequence()
    except (ValueError, RuntimeError, KeyError) as exc:
        print(f"Sequence stopped: {exc}")


def _reset_callback(_event) -> None:
    reset_task()


def create_buttons() -> list[Button]:
    """Create persistent Matplotlib buttons beneath the 3D axes."""
    buttons: list[Button] = []
    specs = [
        ("Run full sequence", _run_all_callback),
        ("Pick Object 1", _make_pick_callback("Object 1")),
        ("Pick Object 2", _make_pick_callback("Object 2")),
        ("Pick Object 3", _make_pick_callback("Object 3")),
        ("Reset", _reset_callback),
    ]
    left = 0.025
    width = 0.18
    gap = 0.015
    for index, (label, callback) in enumerate(specs):
        button_ax = plt.axes([left + index * (width + gap), 0.055, width, 0.075])
        button = Button(button_ax, label)
        button.on_clicked(callback)
        buttons.append(button)  # Keep references so the buttons remain active.
    return buttons


def validate_targets() -> None:
    """Check pickup, shelf, and hover points before opening the UI."""
    test_points: list[tuple[str, tuple[float, float, float]]] = []
    for object_name, info in OBJECTS.items():
        x, y, z = info["pick"]
        test_points.append((f"{object_name} pickup", (x, y, z)))
        test_points.append((f"{object_name} pickup hover", (x, y, z + HOVER_HEIGHT)))
        shelf = SHELVES[info["shelf"]]["place"]
        test_points.append((f"{object_name} shelf placement", shelf))
        test_points.append((f"{object_name} shelf hover",
                            (shelf[0], shelf[1], shelf[2] + HOVER_HEIGHT)))

    for label, point in test_points:
        q = inverse_kinematics(*point)
        error = np.linalg.norm(forward_kinematics(q)[-1] - np.asarray(point))
        if error > 1e-6:
            raise RuntimeError(f"{label} failed FK check: {error:.3e} m")
        print(f"OK  {label:28s} -> target {point}, FK error {error:.2e} m")


if __name__ == "__main__":
    validate_targets()
    draw_robot(current_q, "Home pose - press Run full sequence to start")
    _buttons = create_buttons()
    plt.show()
