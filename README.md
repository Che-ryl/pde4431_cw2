# PDE4431 CW2 – R-P-R-R Robot Manipulator

## Overview

This project simulates a four-degree-of-freedom R-P-R-R robot manipulator in Python. The robot can pick up three objects from the floor and place them on three shelves at different heights. An interactive 3D window displays the robot, forward and inverse kinematics controls, and a live standard Denavit–Hartenberg (DH) parameter table.

| Joint | Type | Movement |
| --- | --- | --- |
| J1 | Revolute | Base rotation |
| J2 | Prismatic | Vertical extension (0–0.50 m) |
| J3 | Revolute | Shoulder rotation |
| J4 | Revolute | Elbow rotation |

Youtube video link: https://youtu.be/4T3EOs6gJRs

## Standard D-H Parameters

The robot is modelled using the standard Denavit–Hartenberg convention. Each joint transformation is defined by four parameters:

- **θ (joint angle):** rotation about the preceding Z-axis.
- **d (link offset):** displacement along the preceding Z-axis.
- **a (link length):** distance along the current X-axis.
- **α (link twist):** rotation about the current X-axis.

The transformation for each joint is given by $A_i = R_z(\theta_i)T_z(d_i)T_x(a_i)R_x(\alpha_i)$.

| Joint | Type | θ (°) | d (m) | a (m) | α (°) | Joint range |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| J1 | R | **θ₁** | 0.30 | 0 | 0 | −180° to 180° |
| J2 | P | 0 | **d₂** | 0 | 90 | 0 to 0.50 m |
| J3 | R | **θ₃** | 0 | 0.50 | 0 | −180° to 180° |
| J4 | R | **θ₄** | 0 | 0.40 | 0 | −180° to 180° |

The listed ranges are the limits used by the simulation. The bold entries are the four independent joint variables. J1, J3 and J4 are revolute joints, so their angles change during motion. J2 is prismatic; its angle remains zero while its vertical displacement changes.

### Interpretation of the parameters

- **J1 – Base:** The fixed offset of 0.30 m represents the base column height. The zero twist keeps the first two joint axes vertical, allowing the base to rotate and the next joint to slide vertically.
- **J2 – Vertical slide:** The extension d₂ raises or lowers the shoulder. Its height above the floor is 0.30 + d₂ metres (0.30–0.80 m). The 90° twist reorients the next revolute axis horizontally.
- **J3 – Shoulder:** The 0.50 m upper arm pitches about the horizontal shoulder axis. Its zero twist keeps the next joint axis parallel to the shoulder axis.
- **J4 – Elbow:** The 0.40 m forearm rotates relative to the upper arm. Both arm links move in the same vertical plane, with the forearm inclination given by θ₃ + θ₄.

The overall transformation is $T_{04}=A_1A_2A_3A_4$. The first three entries of its final column give the end-effector position (X, Y, Z). The interface updates the DH table as the joints move.

## Screenshots

**Robot and kinematics interface**
<img width="2680" height="1514" alt="image" src="https://github.com/user-attachments/assets/cefa694a-62b7-41a9-8499-48bd94af05a0" />


**Pick-and-place operation**
<img width="2674" height="1540" alt="image" src="https://github.com/user-attachments/assets/1e296249-5310-4c76-a4c9-9b3f4d17bf17" />

**Completed sequence**
<img width="2638" height="1470" alt="image" src="https://github.com/user-attachments/assets/d3f6081b-2da0-41f5-b7dc-10a79e6b4101" />

## How the Code Works

- `dh_table()` and `dh_matrix()` define the standard DH parameters and transformation matrices.
- `forward_kinematics()` calculates the joint positions and end-effector coordinates by multiplying the DH matrices.
- `inverse_kinematics()` uses geometric equations for the revolute joints and searches feasible prismatic extensions, selecting a solution close to the current pose.
- `RobotApp` controls the interactive 3D interface and the pick-and-place sequence.

## Extra Features

- Animated pick-and-place for all three objects, individually or as a complete sequence.
- Geometric inverse kinematics verified using forward kinematics, with unreachable-target detection.
- Joint-space animation using interpolation and the shortest angular paths for revolute joints.
- Interactive forward kinematics sliders and numerical joint inputs.
- Inverse kinematics to a typed XYZ target, with position error displayed in metres.
- Live D-H table, joint values and end-effector coordinates synchronized with the animation.
- Real-time singularity detection using the position and geometric Jacobians.
- Reset button that cancels any active movement and restores all objects to the floor.
- Lightweight 3D stick visualization that reuses existing plot artists and avoids unnecessary redraws.
- Automated startup validation of all 12 pickup, placement and hover positions.

## Singularity Detection

The Jacobian relates joint rates to end-effector velocity. Since the current IK task controls XYZ position, the position Jacobian is 3 × 4 and normally has rank 3. The 6 × 4 geometric Jacobian includes angular velocity and normally has rank 4 for this robot.

Both ranks and their reciprocal condition numbers (rcond) are displayed live. Singular configurations are marked in red, with a warning ring at the end effector. Orange indicates a near-singularity (normalized rcond below 0.05); green indicates normal conditioning. The relative numerical rank tolerance is 10⁻⁸.

Try these joint inputs with **Apply FK**:

| J1 (°) | J2 (m) | J3 (°) | J4 (°) | Expected indication |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0.25 | 20 | −70 | Normal |
| 0 | 0.25 | 1 | 1 | Near singular |
| 0 | 0.25 | 0 | 0 | XYZ and geometric singularity |
| 0 | 0.25 | 90 | 0 | XYZ singularity (end effector on base axis) |
| 0 | 0.25 | 0 | 90 | Geometric singularity only (upper arm horizontal) |

The warning is diagnostic; it does not stop or prevent motion.

## How to Run

Install the required libraries:

```bash
python -m pip install numpy matplotlib
```

Run the simulation:

```bash
python kinematics.py
```

Use the FK sliders or joint inputs to move individual joints, or enter an XYZ target and select **Move to XYZ**. Select **Run sequence** to pick and place all three objects, or use the individual object buttons.

*The simulation is kinematic; physical grasping and collision detection are not modelled.*
