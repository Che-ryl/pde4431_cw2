"""PDE4431 CW2 — interactive R-P-R-R robot and pick-and-place simulation.

Run: python -m pip install numpy matplotlib
     python kinematics.py

All distances are in metres; all internal angles are in radians.
The interface accepts revolute angles in degrees. The model is kinematic:
it does not simulate collisions, rigid-body dynamics or a physical grasp.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, TextBox

L0, L3, L4 = 0.30, 0.50, 0.40
D2_MIN, D2_MAX = 0.0, 0.50
OBJECT_SIZE, HOVER_HEIGHT = 0.04, 0.14
HOME_Q = np.array([0., 0.25, np.radians(20.), np.radians(-70.)])

# Relative singular-value thresholds for the normalized Jacobians.
# A near-singularity is a conditioning warning, not exact rank loss.
RANK_TOL = 1e-8
NEAR_SINGULAR_TOL = 0.05

OBJECTS = {
    "Object 1": {"pick": (.60, .00, OBJECT_SIZE), "color": "darkorange", "shelf": "Shelf 1"},
    "Object 2": {"pick": (.48, .28, OBJECT_SIZE), "color": "mediumseagreen", "shelf": "Shelf 2"},
    "Object 3": {"pick": (.48, -.28, OBJECT_SIZE), "color": "mediumpurple", "shelf": "Shelf 3"},
}
SHELVES = {
    "Shelf 1": {"place": (.50, .50, .34)},
    "Shelf 2": {"place": (-.20, .65, .64)},
    "Shelf 3": {"place": (-.55, -.35, .94)},
}


def dh_table(q):
    """Standard DH rows [theta, d, a, alpha]; q = [theta1,d2,theta3,theta4]."""
    t1, d2, t3, t4 = q
    return np.array([
        [t1, L0, 0., 0.],          # J1: revolute about z0
        [0., d2, 0., np.pi / 2],   # J2: prismatic along z1
        [t3, 0., L3, 0.],          # J3: revolute about horizontal z2
        [t4, 0., L4, 0.],          # J4: revolute about horizontal z3
    ])


def dh_matrix(theta, d, a, alpha):
    """Standard DH: RotZ(theta) TransZ(d) TransX(a) RotX(alpha)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st*ca, st*sa, a*ct],
        [st, ct*ca, -ct*sa, a*st],
        [0., sa, ca, d],
        [0., 0., 0., 1.],
    ])


def transforms(q):
    """Return T_00, T_01, T_02, T_03, T_04, in that order."""
    result = [np.eye(4)]
    for row in dh_table(q):
        result.append(result[-1] @ dh_matrix(*row))
    return np.array(result)


def forward_kinematics(q):
    """Return the five frame-origin positions including the end effector."""
    return transforms(q)[:, :3, 3]


def geometric_jacobian(q, T=None):
    """6x4 geometric Jacobian in base coordinates: [linear; angular] velocity.

    Columns are in the order [theta1, d2, theta3, theta4].
    Revolute columns use z_i-1 cross (p_ee - p_i-1) and z_i-1.
    The prismatic column uses z_i-1 for linear velocity and zero for angular.
    """
    if T is None:
        T = transforms(q)
    ee = T[-1, :3, 3]
    J = np.zeros((6, 4))
    for i in range(4):
        axis = T[i, :3, 2]
        if i == 1:  # J2 is prismatic.
            J[:3, i] = axis
        else:
            J[:3, i] = np.cross(axis, ee - T[i, :3, 3])
            J[3:, i] = axis
    return J


def position_jacobian(q):
    """3x4 Jacobian mapping joint rates to end-effector XYZ velocity."""
    return geometric_jacobian(q)[:3, :]


def jacobian_condition(J):
    """Compute numerical rank and reciprocal condition number from SVD."""
    sigma = np.linalg.svd(J, compute_uv=False)
    ratio = float(sigma[-1] / sigma[0]) if sigma[0] > 0 else 0.0
    rank = int(np.count_nonzero(sigma > RANK_TOL * sigma[0]))
    maximum_rank = min(J.shape)
    state = ("SINGULAR" if rank < maximum_rank else
             "NEAR SINGULAR" if ratio < NEAR_SINGULAR_TOL else "NORMAL")
    return {"rank": rank, "max_rank": maximum_rank,
            "rcond": ratio, "state": state}


def singularity_info(q, T=None):
    """Classify the XYZ task and the full geometric Jacobian separately.

    For conditioning, normalize translational output by arm reach and
    prismatic joint rate by the same length. This makes the threshold
    dimensionless without changing exact rank.
    """
    if T is None:
        T = transforms(q)
    J = geometric_jacobian(q, T).copy()
    length = L3 + L4
    J[:, 1] *= length
    J[:3, :] /= length
    return jacobian_condition(J[:3, :]), jacobian_condition(J)


def singularity_reason(q, T, position, pose):
    """Describe the geometry behind rank loss or near-rank loss."""
    if position["state"] == "SINGULAR":
        radius = np.hypot(*T[-1, :2, 3])
        if radius < 1e-7:
            return "End effector on base axis: tangential XYZ motion is lost."
        return "Both arm links horizontal: radial XYZ motion is lost."
    if pose["state"] == "SINGULAR":
        return "Upper arm horizontal: geometric Jacobian loses one rank."
    if "NEAR SINGULAR" in (position["state"], pose["state"]):
        return "Near rank loss: some velocity directions are poorly conditioned."
    return "No rank loss detected."


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def inverse_kinematics(x, y, z, previous=None):
    """Position IK; choose one of the redundant solutions near previous pose.

    Uses exact feasible slide intervals, both elbow branches, and verifies
    the resulting Cartesian position with the standard DH FK.
    """
    target = np.array([x, y, z], dtype=float)
    if not np.all(np.isfinite(target)):
        raise ValueError("Enter finite X, Y and Z coordinates.")
    x, y, z = target
    prev = HOME_Q if previous is None else np.asarray(previous, dtype=float)
    r = float(np.hypot(x, y))
    outer, inner = L3 + L4, abs(L3 - L4)
    if r > outer + 1e-10:
        raise ValueError("Unreachable target: horizontal reach exceeds 0.90 m.")
    hmax = np.sqrt(max(0., outer**2 - r**2))
    hmin = np.sqrt(max(0., inner**2 - r**2))
    # h = z - L0 - d2 must satisfy hmin <= |h| <= hmax.
    intervals = []
    for hlo, hhi in [(-hmax, -hmin), (hmin, hmax)]:
        lo = max(D2_MIN, z - L0 - hhi)
        hi = min(D2_MAX, z - L0 - hlo)
        if lo <= hi + 1e-10:
            lo = np.clip(lo, D2_MIN, D2_MAX)
            hi = np.clip(hi, D2_MIN, D2_MAX)
            intervals.append((min(lo, hi), max(lo, hi)))
    candidates = []
    yaw = np.arctan2(y, x) if r > 1e-10 else prev[0]
    # Both radial representations are valid for an unrestricted revolute arm.
    for t1, signed_r in [(yaw, r), (wrap(yaw + np.pi), -r)]:
        for lo, hi in intervals:
            slides = np.r_[np.linspace(lo, hi, 121), np.clip(prev[1], lo, hi)]
            for d2 in slides:
                h = z - L0 - d2
                c4 = (signed_r**2 + h**2 - L3**2 - L4**2)/(2*L3*L4)
                for t4 in [-np.arccos(np.clip(c4, -1., 1.)),
                            np.arccos(np.clip(c4, -1., 1.))]:
                    t3 = np.arctan2(h, signed_r) - np.arctan2(L4*np.sin(t4), L3+L4*np.cos(t4))
                    q = np.array([wrap(t1), d2, wrap(t3), wrap(t4)])
                    delta = wrap(q[[0, 2, 3]] - prev[[0, 2, 3]])
                    score = np.dot(delta, delta) + 4*(d2-prev[1])**2
                    candidates.append((score, q))
    if not candidates:
        raise ValueError("Unreachable target: outside arm reach and J2 travel.")
    q = min(candidates, key=lambda item: item[0])[1]
    if np.linalg.norm(forward_kinematics(q)[-1] - target) > 1e-6:
        raise ValueError("No verified IK solution for this target.")
    return q


def display_q(q):
    return np.array([np.degrees(q[0]), q[1], np.degrees(q[2]), np.degrees(q[3])])


def from_display(values):
    q = np.array(values, dtype=float)
    if not np.all(np.isfinite(q)):
        raise ValueError("Joint values must be finite.")
    if not D2_MIN <= q[1] <= D2_MAX:
        raise ValueError("J2 must be between 0 and 0.50 m.")
    if np.any(np.abs(q[[0, 2, 3]]) > 180):
        raise ValueError("Revolute input angles must be between -180 and 180 degrees.")
    q[[0, 2, 3]] = np.radians(q[[0, 2, 3]])
    return q


class NumericBox(TextBox):
    """A normal editable TextBox without stray programmatic-update cursors."""

    def show_value(self, value):
        # TextBox.set_val() renders a cursor and forces a full canvas draw.
        # Update just the text artist instead; RobotApp draws once per frame.
        if self.text != value:
            self.text_disp.set_text(value)
            self.cursor_index = len(value)
        if not self.capturekeystrokes:
            self.cursor.set_visible(False)

    def stop_typing(self):
        # Matplotlib otherwise redraws even an unfocused box on every click.
        if self.capturekeystrokes or self.cursor.get_visible():
            super().stop_typing()


class MotionCancelled(Exception):
    """Internal signal that Reset interrupted the current motion."""


class RobotApp:
    def __init__(self):
        self.q = HOME_Q.copy()
        self.object_state = {name: "floor" for name in OBJECTS}
        self.carrying = None
        self.busy = False
        self.cancel_requested = False
        self.syncing = False
        self.target = None
        self.fig = plt.figure(figsize=(13.5, 7.6), facecolor="#f5f7fa")
        if hasattr(self.fig.canvas.manager, "set_window_title"):
            self.fig.canvas.manager.set_window_title("PDE4431 CW2 | R-P-R-R Robot")
        self.ax = self.fig.add_axes([.015, .215, .60, .68], projection="3d")
        self.fig.text(.035, .955, "R-P-R-R  |  Robot kinematics", fontsize=18, weight="bold")
        self.fig.text(.035, .922, "J1 revolute  •  J2 prismatic  •  J3 revolute  •  J4 revolute",
                      fontsize=10, color="#475569")
        self.fig.text(.63, .944, "Forward kinematics", fontsize=14, weight="bold")
        self.fig.text(.63, .913, "Move sliders or type joint values, then apply.", fontsize=9)
        self.sliders, self.fk_boxes = [], []
        for i, (name, low, high, initial) in enumerate(zip(
                ["J1 θ1 (°)", "J2 d2 (m)", "J3 θ3 (°)", "J4 θ4 (°)"],
                [-180, 0, -180, -180], [180, .5, 180, 180], display_q(self.q))):
            ypos = .855-i*.057
            self.fig.text(.63, ypos+.013, name, fontsize=9, va="center")
            slider = Slider(self.fig.add_axes([.705, ypos, .165, .026]), "", low, high,
                            valinit=initial, valfmt="%.3f" if i==1 else "%.1f")
            slider.valtext.set_visible(False)
            # Hide the static initial-position guide, leaving only the handle.
            if hasattr(slider, "vline"):
                slider.vline.set_visible(False)
            slider.drawon = False  # RobotApp.update() redraws the whole window.
            slider.on_changed(self.slider_changed)
            self.sliders.append(slider)
            box = NumericBox(self.fig.add_axes([.885, ypos-.006, .09, .04]), "",
                          initial=self.format_joint(i, initial))
            self.fk_boxes.append(box)
        self.buttons = []
        self.button([.83, .625, .145, .045], "Apply FK", self.apply_fk)
        self.fig.text(.63, .585, "Inverse kinematics", fontsize=14, weight="bold")
        self.fig.text(.63, .555, "Enter target coordinates in metres.", fontsize=9)
        self.ik_boxes = []
        for i, (name, val) in enumerate(zip("XYZ", forward_kinematics(self.q)[-1])):
            x = .65+i*.113
            self.fig.text(x, .518, name, fontsize=10, weight="bold")
            self.ik_boxes.append(NumericBox(self.fig.add_axes([x, .472, .096, .04]), "",
                                         initial=f"{val:.4f}"))
        self.button([.83, .414, .145, .045], "Move to XYZ", self.apply_ik)
        self.fig.text(.63, .379, "Standard DH parameters", fontsize=13, weight="bold")
        self.fig.text(.63, .353, "Live values  •  angles in degrees, lengths in metres", fontsize=9)
        table_ax = self.fig.add_axes([.63, .18, .345, .16])
        table_ax.axis("off")
        self.table = table_ax.table(cellText=[[""]*6 for _ in range(4)],
                                    colLabels=["Joint", "Type", "θ (°)", "d (m)", "a (m)", "α (°)"],
                                    cellLoc="center", bbox=[0, 0, 1, 1],
                                    colWidths=[.13,.12,.20,.19,.18,.18])
        self.table.auto_set_font_size(False)
        self.table.set_fontsize(9)
        for (row, col), cell in self.table.get_celld().items():
            cell.set_edgecolor("#d0d9e5")
            cell.set_facecolor("#dbe5ef" if row == 0 else "white")
            if row == 0:
                cell.set_text_props(weight="bold")
        for row, col in [(1,2),(2,3),(3,2),(4,2)]:
            self.table[row,col].set_facecolor("#ffdeb3")
        self.xyz_text = self.fig.text(.035, .145, "", fontsize=12, weight="bold", color="#153a61")
        self.status = self.fig.text(.035, .106, "", fontsize=10, color="#475569")
        self.position_singularity = self.fig.text(.63, .155, "", fontsize=10, weight="bold")
        self.pose_singularity = self.fig.text(.63, .126, "", fontsize=10, weight="bold")
        self.singularity_detail = self.fig.text(.63, .099, "", fontsize=8.5, color="#475569")
        for i, (name, callback) in enumerate([
            ("Run sequence", self.run_all), ("Pick Object 1", lambda e: self.run_one("Object 1")),
            ("Pick Object 2", lambda e: self.run_one("Object 2")),
            ("Pick Object 3", lambda e: self.run_one("Object 3")), ("Reset", self.reset)]):
            self.button([.035+i*.19, .035, .17, .05], name, callback)
        self.create_scene()
        self.update("Ready — drag the 3D view to rotate it.")

    @staticmethod
    def format_joint(i, value):
        return f"{value:.6f}" if i == 1 else f"{value:.4f}"

    def button(self, rect, label, callback):
        button = Button(self.fig.add_axes(rect), label, color="#e2e8f0", hovercolor="#c6d8ed")
        button.label.set_fontsize(10)
        button.on_clicked(callback)
        self.buttons.append(button)

    def create_scene(self):
        ax = self.ax
        ax.set(xlim=(-1,1), ylim=(-1,1), zlim=(-.05,1.25),
               xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_box_aspect((2,2,1.30))
        ax.view_init(elev=24, azim=-55)
        # Lightweight 3D line artists. Keep the shelves and floor outlines static.
        ax.plot([-.98,.98,.98,-.98,-.98], [-.98,-.98,.98,.98,-.98],
                [0.]*5, color="#94a3b8", linewidth=1, alpha=.6)
        for name, info in SHELVES.items():
            x, y, z = info["place"]; z -= OBJECT_SIZE; h = .14
            ax.plot([x-h,x+h,x+h,x-h,x-h], [y-h,y-h,y+h,y+h,y-h],
                    [z]*5, color="#966134", linewidth=2)
            ax.text(x,y,z+.025,name,fontsize=8,color="#70431e")

        # Separate fixed column, prismatic segment and two revolute links.
        (self.column_line,) = ax.plot([],[],[], color="#2563eb", lw=4)
        (self.slide_line,) = ax.plot([],[],[], color="#f59e0b", lw=5)
        (self.arm_line,) = ax.plot([],[],[], color="#2563eb", lw=4)
        (self.revolute_markers,) = ax.plot([],[],[], "o", color="#1d4ed8",
                                          markeredgecolor="white", ms=8)
        (self.prismatic_marker,) = ax.plot([],[],[], "s", color="#f59e0b",
                                          markeredgecolor="white", ms=7)
        self.labels = [ax.text(0,0,0,label,fontsize=9,weight="bold",color=color,zorder=30)
                       for label,color in [("J1 (R)","#1d4ed8"),("J2 (P)","#b45309"),
                                           ("J3 (R)","#1d4ed8"),("J4 (R)","#1d4ed8")]]
        self.labels[1].set_horizontalalignment("right")
        (self.ee_marker,) = ax.plot([],[],[], "o", color="crimson", ms=6, label="End effector")
        (self.target_marker,) = ax.plot([],[],[], "x", color="#111827", ms=10, mew=2, label="IK target")
        (self.singularity_ring,) = ax.plot([],[],[], "o", linestyle="none",
                                          markerfacecolor="none", markeredgecolor="#dc2626",
                                          ms=15, mew=2, zorder=35)
        self.fingers = [ax.plot([],[],[],color="crimson",lw=3)[0] for _ in range(2)]
        self.obj_artists = {}
        for name, info in OBJECTS.items():
            self.obj_artists[name] = ax.plot([],[],[],marker="s",linestyle="none",
                                             color=info["color"], markeredgecolor="#333",
                                             ms=9,label=name)[0]
        ax.legend(loc="upper left", fontsize=8, framealpha=.85)

    @staticmethod
    def line(artist, points):
        pts = np.asarray(points).reshape(-1,3)
        artist.set_data_3d(pts[:,0],pts[:,1],pts[:,2])

    def update(self, message=None):
        T = transforms(self.q)
        p0, p1, p2, p3, ee = T[:, :3, 3]
        # Expand the vertical view only if necessary, not on every frame.
        zlo, zhi = self.ax.get_zlim()
        new_lo = min(zlo, float(np.min(T[:,2,3]))-.06)
        new_hi = max(zhi, float(np.max(T[:,2,3]))+.06)
        if (new_lo, new_hi) != (zlo, zhi):
            self.ax.set_zlim(new_lo, new_hi)
            self.ax.set_box_aspect((2,2,new_hi-new_lo))
        hinge = T[2,:3,2]
        # J1 at base, J2 from p1 to p2, J3 at shoulder, J4 at elbow.
        self.line(self.column_line, [p0,p1])
        self.line(self.slide_line, [p1,p2])
        self.line(self.arm_line, [p2,p3,ee])
        self.line(self.revolute_markers, [p0,p2,p3])
        self.line(self.prismatic_marker, [p1])
        for artist, pos in zip(self.labels, [
                p0+np.array([.11,0,.045]), (p1+p2)/2+np.array([-.09,0,0]),
                p2+np.array([.035,.03,.085]), p3+np.array([0,0,.075])]):
            artist.set_position_3d(pos)
        self.line(self.ee_marker,[ee])
        self.update_singularity(T, ee)
        self.line(self.target_marker,[] if self.target is None else [self.target])
        direction = T[-1,:3,0]
        for s, artist in zip([-1,1],self.fingers):
            self.line(artist,[ee+s*.043*hinge-.04*direction,ee+s*.043*hinge+.04*direction])
        for name, artist in self.obj_artists.items():
            state = self.object_state[name]
            pos = ee if state=="carried" else (SHELVES[OBJECTS[name]["shelf"]]["place"]
                   if state=="placed" else OBJECTS[name]["pick"])
            self.line(artist,[pos])
        for i, row in enumerate(dh_table(self.q), start=1):
            values = [f"J{i}", "P" if i==2 else "R", f"{np.degrees(row[0]):.2f}",
                      f"{row[1]:.4f}",f"{row[2]:.4f}",f"{np.degrees(row[3]):.2f}"]
            for j, value in enumerate(values):
                text = self.table[i,j].get_text()
                if text.get_text() != value:
                    text.set_text(value)
        self.xyz_text.set_text(f"End effector  X: {ee[0]:.4f} m    Y: {ee[1]:.4f} m    Z: {ee[2]:.4f} m")
        if message is not None:
            self.status.set_text(message)
            self.status.set_color("#475569")
        self.syncing = True
        try:
            for i, val in enumerate(display_q(self.q)):
                slider, box = self.sliders[i], self.fk_boxes[i]
                if abs(slider.val-val) > 1e-12:
                    slider.eventson = False
                    slider.set_val(val)
                    slider.eventson = True
                box.show_value(self.format_joint(i,val))
        finally:
            self.syncing = False
        self.fig.canvas.draw_idle()

    def update_singularity(self, T, ee):
        """Update live rank, conditioning and warning ring in the 3D view."""
        position, pose = singularity_info(self.q, T)
        colors = {"NORMAL": "#16794b", "NEAR SINGULAR": "#a05b06",
                  "SINGULAR": "#b91c1c"}
        for text, label, info in [
            (self.position_singularity, "XYZ", position),
            (self.pose_singularity, "Geometric", pose),
        ]:
            state = info["state"]
            text.set_text(f"{label}: {state}   |   Rank {info['rank']}/{info['max_rank']}"
                          f"   |   rcond {info['rcond']:.3f}")
            text.set_color(colors[state])
        self.singularity_detail.set_text(singularity_reason(self.q, T, position, pose))
        states = (position["state"], pose["state"])
        warning = "SINGULAR" if "SINGULAR" in states else (
            "NEAR SINGULAR" if "NEAR SINGULAR" in states else None)
        self.line(self.singularity_ring, [ee] if warning else [])
        if warning:
            self.singularity_ring.set_markeredgecolor(colors[warning])

    def error(self, exc):
        self.status.set_text(str(exc))
        self.status.set_color("#b91c1c")
        self.fig.canvas.draw_idle()

    def slider_changed(self, _):
        if self.syncing or self.busy:
            return
        self.target = None
        self.q = from_display([s.val for s in self.sliders])
        self.update("FK: joint sliders → end-effector position.")

    def apply_fk(self, _=None):
        if self.busy: return
        try:
            q = from_display([float(b.text) for b in self.fk_boxes])
            self.target = None
            self.q = q
            self.update("FK: entered joint values applied.")
        except ValueError as exc:
            self.error(exc)

    def apply_ik(self, _=None):
        if self.busy: return
        try:
            target = np.array([float(b.text) for b in self.ik_boxes])
            q = inverse_kinematics(*target, previous=self.q)
            self.target = target
            self.busy = True
            self.cancel_requested = False
            self.animate(q, "IK: moving to target.")
            error = np.linalg.norm(forward_kinematics(self.q)[-1]-target)
            self.update(f"IK target reached  |  position error: {error:.2e} m")
        except MotionCancelled:
            pass  # Reset already restored the entire scene.
        except (ValueError, RuntimeError) as exc:
            self.error(exc)
        finally:
            self.cancel_requested = False
            self.busy = False

    def check_cancelled(self):
        if self.cancel_requested:
            raise MotionCancelled()

    def animate(self, goal, message, steps=12):
        self.check_cancelled()
        start = self.q.copy()
        delta = np.asarray(goal)-start
        delta[[0,2,3]] = wrap(delta[[0,2,3]])
        for i in range(1, steps+1):
            self.check_cancelled()
            if not plt.fignum_exists(self.fig.number):
                raise RuntimeError("Window closed.")
            self.q = start + (i/steps)*delta
            self.q[[0,2,3]] = wrap(self.q[[0,2,3]])
            if i == steps:
                self.q = np.asarray(goal).copy()
            self.update(message)
            # The GUI processes button clicks here, including Reset.
            plt.pause(.01)
            # Check again even on the final frame so the cancelled sequence
            # cannot attach/release an object or advance to another movement.
            self.check_cancelled()

    def move(self, point, message):
        self.check_cancelled()
        self.target = np.asarray(point)
        self.animate(inverse_kinematics(*point, previous=self.q), message)

    def pick_and_place(self, name):
        self.check_cancelled()
        if self.object_state[name] == "placed":
            self.update(f"{name} is already placed.")
            return
        pick = np.array(OBJECTS[name]["pick"])
        shelf = OBJECTS[name]["shelf"]
        place = np.array(SHELVES[shelf]["place"])
        up = np.array([0.,0.,HOVER_HEIGHT])
        self.move(pick+up, f"Approaching {name}")
        self.move(pick, f"Picking {name}")
        self.object_state[name] = "carried"
        self.carrying = name
        self.update(f"{name} attached to end effector")
        self.move(pick+up, f"Lifting {name}")
        self.move(place+up, f"Transferring {name} to {shelf}")
        self.move(place, f"Placing {name}")
        self.object_state[name] = "placed"
        self.carrying = None
        self.move(place+up, f"{name} released on {shelf}")
        self.target = None
        self.update(f"{name} placed successfully.")

    def reset_state(self, message="Home pose — all objects on the floor."):
        self.q = HOME_Q.copy()
        self.target = None
        self.carrying = None
        self.object_state = {name:"floor" for name in OBJECTS}
        self.ax.set_zlim(-.05,1.25)
        self.ax.set_box_aspect((2,2,1.30))
        for box, xyz in zip(self.ik_boxes, forward_kinematics(self.q)[-1]):
            box.show_value(f"{xyz:.4f}")
        self.update(message)

    def reset(self, _=None):
        # Never ignore Reset while busy. Restore the scene at once and leave
        # busy=True until the interrupted callback has safely unwound.
        if self.busy:
            self.cancel_requested = True
            self.reset_state("Stopped and reset — all objects on the floor.")
        else:
            self.reset_state()

    def run_one(self, name):
        if self.busy: return
        self.busy = True
        self.cancel_requested = False
        try:
            self.pick_and_place(name)
        except MotionCancelled:
            pass  # Reset already restored the entire scene.
        except (ValueError, RuntimeError) as exc:
            self.error(exc)
        finally:
            self.cancel_requested = False
            self.busy = False

    def run_all(self, _=None):
        if self.busy: return
        self.busy = True
        self.cancel_requested = False
        try:
            self.reset_state()
            for name in OBJECTS:
                self.check_cancelled()
                self.pick_and_place(name)
            self.update("Complete — all three objects placed on their shelves.")
        except MotionCancelled:
            pass  # Reset already restored the entire scene.
        except (ValueError, RuntimeError) as exc:
            self.error(exc)
        finally:
            self.cancel_requested = False
            self.busy = False


def validate_targets():
    for info in OBJECTS.values():
        for point in [info["pick"], SHELVES[info["shelf"]]["place"]]:
            for target in [np.asarray(point), np.asarray(point)+[0,0,HOVER_HEIGHT]]:
                q = inverse_kinematics(*target)
                np.testing.assert_allclose(forward_kinematics(q)[-1], target, atol=1e-6)


if __name__ == "__main__":
    validate_targets()
    app = RobotApp()
    plt.show()
