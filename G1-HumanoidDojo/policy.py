"""HumanoidDojo Main. One non-neural G1 policy, 50 Hz.

    p = Policy(instruction)              # new episode
    motors = p(observation, image)       # (43, 5), image is None unless requested
    request_next_image = p.need_rgb

Supply 43 measured joint angles followed by projected gravity as float32.
Images are RGB uint8, 480 x 640. No external robot file or world is loaded.
The language rules, geometry priors and visual marks were fitted offline.
This code controls a simulated robot. See README.md for scope and attribution.
"""

from dataclasses import dataclass
from itertools import islice, permutations
import re
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


LEG = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
skeleton_ARM = (
    'shoulder_pitch',
    'shoulder_roll',
    'shoulder_yaw',
    'elbow',
    'wrist_roll',
    'wrist_pitch',
    'wrist_yaw',
)
DIGITS = ('thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1')


def skeleton_pair(seq):
    return [s + '_' + n for s in ('left', 'right') for n in seq]


JOINTS = tuple(
    n + '_joint'
    for n in skeleton_pair(LEG)
    + ['waist_yaw', 'waist_roll', 'waist_pitch']
    + skeleton_pair(skeleton_ARM)
    + skeleton_pair(['hand_' + d for d in DIGITS])
)


# G1 link parameters in SI units. Each row contains a parent index, link name,
# local translation and quaternion, center of mass and inertia orientation,
# mass, principal moments, joint axis and limits. The pelvis starts at identity.
_BODY = """
-1 pelvis 0 0 0 1 0 0 0 0 0 -0.07605 1 0 -0.000399148 0 3.813 0.010549 0.0093089 0.0079184 0 0 1 0 0
0 left_hip_pitch 0 0.064452 -0.1027 1 0 0 0 0.002741 0.047791 -0.02606 0.954862 0.293964 0.0302556 0.030122 1.35 0.00181517 0.00153422 0.00116212 0 1 0 -144.99843 165.00039
1 left_hip_roll 0 0.052 -0.030465 0.996179 0 -0.0873386 0 0.029812 -0.001045 -0.087934 0.977808 -1.97119e-05 0.205576 -0.0403793 1.52 0.00254986 0.00241169 0.00148755 1 0 0 -30.00007 170.00231
2 left_hip_yaw 0.025001 0 -0.12412 1 0 0 0 -0.057709 -0.010981 -0.15078 0.600598 0.15832 0.223482 0.751181 1.702 0.00776166 0.00717575 0.00160139 0 0 1 -157.99884 157.99884
3 left_knee -0.078273 0.0021489 -0.17734 0.996179 0 0.0873386 0 0.005457 0.003964 -0.12074 0.923418 -0.0327699 0.0158246 0.382067 1.932 0.0113804 0.0112778 0.00146458 0 1 0 -5.0000308 165.00039
4 left_ankle_pitch 0 -9.4445e-05 -0.30001 1 0 0 0 -0.007269 0 0.011137 0.603053 0.369225 0.369225 0.603053 0.074 1.89e-05 1.40805e-05 6.9195e-06 0 1 0 -50.000308 30.00007
5 left_ankle_roll 0 0 -0.017558 1 0 0 0 0.026505 0 -0.016425 -0.000481092 0.728482 -0.000618967 0.685065 0.608 0.00167218 0.0016161 0.000217621 1 0 0 -15.000035 15.000035
0 right_hip_pitch 0 -0.064452 -0.1027 1 0 0 0 0.002741 -0.047791 -0.02606 0.954862 -0.293964 0.0302556 -0.030122 1.35 0.00181517 0.00153422 0.00116212 0 1 0 -144.99843 165.00039
7 right_hip_roll 0 -0.052 -0.030465 0.996179 0 -0.0873386 0 0.029812 0.001045 -0.087934 0.977808 1.97119e-05 0.205576 0.0403793 1.52 0.00254986 0.00241169 0.00148755 1 0 0 -170.00231 30.00007
8 right_hip_yaw 0.025001 0 -0.12412 1 0 0 0 -0.057709 0.010981 -0.15078 0.751181 0.223482 0.15832 0.600598 1.702 0.00776166 0.00717575 0.00160139 0 0 1 -157.99884 157.99884
9 right_knee -0.078273 -0.0021489 -0.17734 0.996179 0 0.0873386 0 0.005457 -0.003964 -0.12074 0.923439 0.0345276 0.0116333 -0.382012 1.932 0.011374 0.0112843 0.00146452 0 1 0 -5.0000308 165.00039
10 right_ankle_pitch 0 9.4445e-05 -0.30001 1 0 0 0 -0.007269 0 0.011137 0.603053 0.369225 0.369225 0.603053 0.074 1.89e-05 1.40805e-05 6.9195e-06 0 1 0 -50.000308 30.00007
11 right_ankle_roll 0 0 -0.017558 1 0 0 0 0.026505 0 -0.016425 0.000481092 0.728482 0.000618967 0.685065 0.608 0.00167218 0.0016161 0.000217621 1 0 0 -15.000035 15.000035
0 waist_yaw 0 0 0 1 0 0 0 0.003494 0.000233 0.018034 0.289697 0.591001 -0.337795 0.672821 0.214 0.000163531 0.000107714 0.000102205 0 0 1 -150.00035 150.00035
13 waist_roll -0.0039635 0 0.044 1 0 0 0 0 2.3e-05 0 0.5 0.5 -0.5 0.5 0.086 8.245e-06 7.079e-06 6.339e-06 1 0 0 -29.793805 29.793805
14 torso 0 0 0 1 0 0 0 0.00203158 0.000339683 0.184568 0.999803 -6.03319e-05 0.0198256 0.00131986 7.818 0.121847 0.109825 0.0273735 0 1 0 -29.793805 29.793805
15 left_shoulder_pitch 0.0039563 0.10022 0.24778 0.990264 0.139201 1.38722e-05 -9.86868e-05 0 0.035892 -0.011628 0.654152 0.0130458 -0.326267 0.68225 0.718 0.000465864 0.000432842 0.000406394 0 1 0 -176.99812 153.00265
16 left_shoulder_roll 0 0.038 -0.013831 0.990268 -0.139172 0 0 -0.000227 0.00727 -0.063243 0.701256 -0.0196223 -0.00710317 0.712604 0.643 0.000691311 0.000618011 0.000388977 1 0 0 -90.997157 129.00145
17 left_shoulder_yaw 0 0.00624 -0.1032 1 0 0 0 0.010773 -0.002949 -0.072009 0.716879 -0.0964829 -0.0679942 0.687134 0.734 0.00106187 0.00103217 0.000400661 0 0 1 -150.00035 150.00035
18 left_elbow 0.015783 0 -0.080518 1 0 0 0 0.064956 0.004454 -0.010062 0.541765 0.636132 0.388821 0.388129 0.6 0.000443035 0.000421612 0.000259353 0 1 0 -60.00014 120.00028
19 left_wrist_roll 0.1 0.00188791 -0.01 1 0 0 0 0.0171394 0.000537591 4.8864e-07 0.575338 0.411667 -0.574906 0.411094 0.085445 5.48211e-05 4.96646e-05 3.57798e-05 1 0 0 -112.99988 112.99988
20 left_wrist_pitch 0.038 0 0 1 0 0 0 0.0229999 -0.00111685 -0.00111658 0.249998 0.661363 0.293036 0.643608 0.48405 0.000430353 0.000429873 0.000164648 0 1 0 -92.500025 92.500025
21 left_wrist_yaw 0.046 0 0 1 0 0 0 0.0885506 0.00212216 -0.000374562 0.487149 0.493844 0.513241 0.505358 0.457415 0.00105989 0.000895419 0.000323842 0 0 1 -92.500025 92.500025
22 left_hand_thumb_0 0.067 0.003 0 1 0 0 0 -0.000884246 -0.00863407 0.000944293 0.462991 0.643965 -0.460173 0.398986 0.0862366 1.6546e-05 1.60058e-05 1.43741e-05 0 1 0 -60.00014 60.00014
23 left_hand_thumb_1 -0.0025 -0.0193 0 1 0 0 0 -0.000827888 -0.0354744 -0.0003809 0.685598 0.705471 -0.15207 0.0956069 0.0588507 1.28514e-05 1.22902e-05 5.9666e-06 0 0 1 -41.500021 60.00014
24 left_hand_thumb_2 0 -0.0458 0 1 0 0 0 -0.00171735 -0.0262819 0.000107789 0.703174 0.710977 -0.00017564 -0.00766553 0.0203063 4.61314e-06 3.86645e-06 1.53495e-06 0 0 1 0 100.00004
22 left_hand_middle_0 0.1192 0.0046 -0.0285 1 0 0 0 0.0354744 0.000827888 0.0003809 0.391313 0.552395 0.417187 0.606373 0.0588507 1.28514e-05 1.22902e-05 5.9666e-06 0 0 1 -90.00021 0
26 left_hand_middle_1 0.0458 0 0 1 0 0 0 0.0262819 0.00171735 -0.000107789 0.502612 0.491799 0.502639 0.502861 0.0203063 4.61314e-06 3.86645e-06 1.53495e-06 0 0 1 -100.00004 0
22 left_hand_index_0 0.1192 0.0046 0.0285 1 0 0 0 0.0354744 0.000827888 0.0003809 0.391313 0.552395 0.417187 0.606373 0.0588507 1.28514e-05 1.22902e-05 5.9666e-06 0 0 1 -90.00021 0
28 left_hand_index_1 0.0458 0 0 1 0 0 0 0.0262819 0.00171735 -0.000107789 0.502612 0.491799 0.502639 0.502861 0.0203063 4.61314e-06 3.86645e-06 1.53495e-06 0 0 1 -100.00004 0
15 right_shoulder_pitch 0.0039563 -0.10021 0.24778 0.990264 -0.139201 1.38722e-05 9.86868e-05 0 -0.035892 -0.011628 0.68225 -0.326267 0.0130458 0.654152 0.718 0.000465864 0.000432842 0.000406394 0 1 0 -176.99812 153.00265
30 right_shoulder_roll 0 -0.038 -0.013831 0.990268 0.139172 0 0 -0.000227 -0.00727 -0.063243 0.712604 -0.00710317 -0.0196223 0.701256 0.643 0.000691311 0.000618011 0.000388977 1 0 0 -129.00145 90.997157
31 right_shoulder_yaw 0 -0.00624 -0.1032 1 0 0 0 0.010773 0.002949 -0.072009 0.687134 -0.0679942 -0.0964829 0.716879 0.734 0.00106187 0.00103217 0.000400661 0 0 1 -150.00035 150.00035
32 right_elbow 0.015783 0 -0.080518 1 0 0 0 0.064956 -0.004454 -0.010062 0.388129 0.388821 0.636132 0.541765 0.6 0.000443035 0.000421612 0.000259353 0 1 0 -60.00014 120.00028
33 right_wrist_roll 0.1 -0.00188791 -0.01 1 0 0 0 0.0171394 -0.000537591 4.8864e-07 0.411667 0.575338 -0.411094 0.574906 0.085445 5.48211e-05 4.96646e-05 3.57798e-05 1 0 0 -112.99988 112.99988
34 right_wrist_pitch 0.038 0 0 1 0 0 0 0.0229999 0.00111685 -0.00111658 0.643608 0.293036 0.661363 0.249998 0.48405 0.000430353 0.000429873 0.000164648 0 1 0 -92.500025 92.500025
35 right_wrist_yaw 0.046 0 0 1 0 0 0 0.0885506 -0.00212216 -0.000374562 0.505358 0.513241 0.493844 0.487149 0.457415 0.00105989 0.000895419 0.000323842 0 0 1 -92.500025 92.500025
36 right_hand_thumb_0 0.067 -0.003 0 1 0 0 0 -0.000884246 0.00863407 0.000944293 0.643965 0.462991 -0.398986 0.460173 0.0862366 1.6546e-05 1.60058e-05 1.43741e-05 0 1 0 -60.00014 60.00014
37 right_hand_thumb_1 -0.0025 0.0193 0 1 0 0 0 -0.000827888 0.0354744 -0.0003809 0.705471 0.685598 -0.0956069 0.15207 0.0588507 1.28514e-05 1.22902e-05 5.9666e-06 0 0 1 -60.00014 41.500021
38 right_hand_thumb_2 0 0.0458 0 1 0 0 0 -0.00171735 0.0262819 0.000107789 0.710977 0.703174 0.00766553 0.00017564 0.0203063 4.61314e-06 3.86645e-06 1.53495e-06 0 0 1 -100.00004 0
36 right_hand_middle_0 0.1192 -0.0046 -0.0285 1 0 0 0 0.0354744 -0.000827888 0.0003809 0.606373 0.417187 0.552395 0.391313 0.0588507 1.28514e-05 1.22902e-05 5.9666e-06 0 0 1 0 90.00021
40 right_hand_middle_1 0.0458 0 0 1 0 0 0 0.0262819 -0.00171735 -0.000107789 0.502861 0.502639 0.491799 0.502612 0.0203063 4.61314e-06 3.86645e-06 1.53495e-06 0 0 1 0 100.00004
36 right_hand_index_0 0.1192 -0.0046 0.0285 1 0 0 0 0.0354744 -0.000827888 0.0003809 0.606373 0.417187 0.552395 0.391313 0.0588507 1.28514e-05 1.22902e-05 5.9666e-06 0 0 1 0 90.00021
42 right_hand_index_1 0.0458 0 0 1 0 0 0 0.0262819 -0.00171735 -0.000107789 0.502861 0.502639 0.491799 0.502612 0.0203063 4.61314e-06 3.86645e-06 1.53495e-06 0 0 1 0 100.00004
"""


def mechanics():
    """A private G1 dynamics model, with no scene, mesh, or environment state."""
    xml = ET.Element("mujoco")
    world = ET.SubElement(xml, "worldbody")
    links = []
    for row in _BODY.strip().splitlines():
        a = row.split()
        parent, label = int(a[0]), "g1_" + a[1]
        link = ET.SubElement(
            world if parent < 0 else links[parent],
            "body",
            name=label if parent < 0 else label + "_link",
            pos=" ".join(a[2:5]),
            quat=" ".join(a[5:9]),
        )
        links.append(link)
        ET.SubElement(
            link,
            "inertial",
            pos=" ".join(a[9:12]),
            quat=" ".join(a[12:16]),
            mass=a[16],
            diaginertia=" ".join(a[17:20]),
        )
        if parent < 0:
            ET.SubElement(link, "freejoint")
        else:
            ET.SubElement(
                link,
                "joint",
                name="g1_waist_pitch_joint" if a[1] == "torso" else label + "_joint",
                axis=" ".join(a[20:23]),
                range=" ".join(a[23:25]),
            )
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def indices(m):
    js = np.array([m.joint('g1_' + k).id for k in JOINTS])
    return m.jnt_qposadr[js], m.jnt_dofadr[js]


def tilt(gravity):
    """Yaw convention R_y(pitch) R_x(roll). Returns wxyz."""
    g = np.asarray(gravity)
    p = 0.5 * np.arctan2(g[..., 0], np.hypot(g[..., 1], g[..., 2]))
    r = 0.5 * np.arctan2(-g[..., 1], -g[..., 2])
    c, s = np.cos(p), np.sin(p)
    u, v = np.cos(r), np.sin(r)
    return np.stack([c * u, c * v, s * u, -s * v], -1)


# A non-neural locomotion and balance controller, 50 Hz in, explicit motor references out.
DT = 0.02


NEUTRAL = np.array(
    [-0.312, 0.0, 0.0, 0.669, -0.357, 0.0] * 2
    + [0.0] * 3
    + [0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0]
    + [0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0]
    + [0.0] * 14
)
KP = np.array(
    [1100, 1150, 500, 1100, 600, 420] * 2 + [480, 650, 720] + [200, 170, 120, 130, 22, 23, 20] * 2 + [0] * 14,
    dtype=float,
)
KD = np.array([20, 18, 9, 15, 6, 5] * 2 + [10, 12, 14] + [6, 6, 4, 4, 0.9, 1, 1] * 2 + [0] * 14, dtype=float)
balance_SIDES = np.array([1.0, -1.0])


def balance_yawmat(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def delta(R):
    return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def smooth(t):
    x = np.minimum(1, np.maximum(0, t))
    return x * x * (3 - 2 * x)


def balance_walk(
    x=0.0,
    y=0.0,
    turn=0.0,
    swing=30,
    transfer=24,
    height=0.035,
    step=0.12,
    stance=0.105,
    T=0.29,
    lead=0,
    maxturn=0.22,
    ramp=25,
    init=35,
    end=50,
):
    """Relative alternating steps. Exponential preview used only on our own foot plan."""
    N = int(np.ceil(max(abs(x) / step, abs(y) / (0.8 * step), abs(turn) / maxturn) - 1e-7))

    def place(i, t):
        a = t * turn
        return np.array(
            [
                t * x - np.sin(a) * balance_SIDES[i] * stance,
                t * y + np.cos(a) * balance_SIDES[i] * stance,
                0.035,
                a,
            ]
        )

    feet = np.stack([place(i, 0.0) for i in (0, 1)])
    frames = []
    load = 0.5

    def shift(value, length):
        nonlocal load
        prev = load
        for u in smooth(np.arange(1, length + 1) / length):
            load = prev + u * (value - prev)
            frames.append((feet.copy(), load))

    shift(0.5, init)
    if N:
        first = 0 if y + 0.15 * turn >= 0 else 1
        if lead:
            first = 1 - first
        for j in range(N + 1):
            f = (j + first) % 2
            # load is the fraction borne by the left foot.
            shift(float(f), transfer if j else max(ramp, transfer))
            initial = feet[f].copy()
            final = place(f, min(1, (j + 1) / N))
            for u in np.arange(1, swing + 1) / swing:
                feet[f] = initial + smooth((u - 0.10) / 0.80) * (final - initial)
                feet[f, 2] += height * (np.sin(u * np.pi) ** 2)
                frames.append((feet.copy(), load))
        shift(0.5, max(ramp, transfer))
    shift(0.5, end)
    feet = np.stack([a for a, _ in frames])
    loads = np.array([b for _, b in frames])
    zmp = feet[:, :, :2] + 0.032 * np.stack([np.cos(feet[:, :, 3]), np.sin(feet[:, :, 3])], 2)
    zmp = zmp[:, 1] + loads[:, None] * (zmp[:, 0] - zmp[:, 1])
    kernel = np.exp(-np.abs(np.arange(-100, 101)) * DT / T)
    kernel /= kernel.sum()

    def preview(z):
        return np.convolve(np.pad(z, 100, mode='edge'), kernel, mode='valid')

    com = np.column_stack([preview(z) for z in zmp.T])
    heading = preview(feet[:, :, 3].mean(1))
    return feet, loads, zmp, com, heading


class Balance:
    def __init__(self):
        self.m = m = mechanics()
        self.d = d = mj.MjData(m)
        self.qa, self.va = indices(m)
        self.lim = m.jnt_range[self.va - 5].copy()
        self.feet = np.array([m.body('g1_' + side + '_ankle_roll_link').id for side in ('left', 'right')])
        self.jac = np.empty((2, 6, m.nv))
        self.C = np.empty((3, m.nv))
        self.mat = np.zeros((14, 14))
        self.mat[0:3, 12:] = np.eye(3)[:, :2]
        self.mat[6:9, 12:] = np.eye(3)[:, :2]
        self.mat[-2:, 12:] = np.eye(2)
        self.mat[:12, :12] = 0
        self.q = NEUTRAL.copy()
        self.packet = np.zeros(219)
        self.motors = self.packet[:215].reshape(43, 5)
        self.motors[:, 2] = KP
        self.motors[:, 3] = KD
        self.prev = None
        self.pelvis = np.zeros(3)
        self.past = np.zeros(43)
        self.fb = np.zeros(2)
        self.heading = 0.0
        self.scale = 1.0
        self.biasgain = 1.0
        self.dqgain = 0.8
        self.feedback = 1.65
        self.velocity = 0.26
        self.since = np.zeros(2)

    def lower(self, feet, com, heading, alt, tilt):
        m, d = self.m, self.d
        q = self.q
        R = Rotation.from_euler('ZYX', [heading, tilt[0], tilt[1]])
        d.qpos[3:7] = R.as_quat()[[3, 0, 1, 2]]
        self.pelvis[2] = alt
        goals = [balance_yawmat(a) for a in feet[:, 3]]
        e = np.empty(14)
        for it in range(6):
            d.qpos[:3] = self.pelvis
            d.qpos[self.qa] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for h, idx in enumerate(self.feet):
                e[6 * h : 6 * h + 3] = feet[h, :3] - d.xpos[idx]
                e[6 * h + 3 : 6 * h + 6] = delta(goals[h] @ d.xmat[idx].reshape(3, 3).T)
            e[12:] = com - d.subtree_com[1, :2]
            if e @ e < 1e-10:
                break
            for h, idx in enumerate(self.feet):
                j = self.jac[h]
                mj.mj_jacBody(m, d, j[:3], j[3:], idx)
                self.mat[6 * h : 6 * h + 6, :12] = j[:, 6:18]
            mj.mj_jacSubtreeCom(m, d, self.C, 1)
            self.mat[-2:, :12] = self.C[:2, 6:18]
            M = self.mat
            step = M.T @ np.linalg.solve(M @ M.T + 0.000025 * np.eye(14), e)
            q[:12] = (q[:12] + step[:12].clip(-0.12, 0.12)).clip(*self.lim[:12].T)
            q[[3, 9]] = np.maximum(q[[3, 9]], 0.12)
            self.pelvis[:2] += step[12:].clip(-0.05, 0.05)
        self.ikerr = np.sqrt(e @ e)
        return R.as_matrix()

    def command(self, obs, feet, load, zmp, com, heading, alt=0.746, tilt=(0.0, 0.0), upper=None):
        m, d = self.m, self.d
        q = self.q
        if upper is not None:
            q[12:] = np.clip(upper, *self.lim[12:].T)
        self.load = load
        R = self.lower(feet, com, heading, alt, tilt)
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        tau = d.qfrc_bias.copy()
        weight = tau[2]
        acc = (com - zmp) / max(0.45, d.subtree_com[1, 2])
        F = weight * np.r_[acc, 1.0]
        offset = zmp - (load * feet[0, :2] + (1 - load) * feet[1, :2])
        for i, b in enumerate(self.feet):
            p = np.r_[feet[i, :2] + offset, 0.0]
            mj.mj_jac(m, d, self.jac[i, :3], None, p, b)
            tau -= self.jac[i, :3].T @ (F * (load if not i else 1 - load))
        dq = np.zeros(43) if self.prev is None else (q - self.prev) / DT
        self.prev = q.copy()
        self.past = dq.copy()
        mot = self.motors
        mot[:, 0] = (q + 0.45 * DT * dq).clip(*self.lim.T)
        mot[:, 1] = dq.clip(-5, 5) * self.dqgain
        mot[:, 4] = tau[self.va] * self.biasgain
        if obs is not None and self.feedback:
            error = obs[43:45] + R[2, :2]
            self.since += 0.27 * (error - self.since)
            push = (error + self.velocity * (error - self.since) / 0.054) * self.feedback * weight * 0.70
            push = push.clip([-24, -8.5], [24, 8.5])
            mot[4:6, 4] += load * push * [1.0, -1.0]
            mot[10:12, 4] += (1 - load) * push * [1.0, -1.0]
        mot[29:, 4] = 0.0
        return self.packet


# Map desired interactions to one 43-motor packet, using only the G1's own kinematics.
servo_ARM = np.r_[15:22, 22:29].reshape(2, 7)


servo_HAND = np.r_[29:43].reshape(2, 7)
servo_TUCKED = balance_SIDES[:, None] * np.array([0, 0.7, 0.7, -1.0, -1.5, -1.0, -1.5])
servo_PAD = np.array([[0.125, -0.067, 0.0], [0.125, 0.067, 0.0]])
CAGE = np.array([[0.126, -0.051, 0.0], [0.126, 0.051, 0.0]])
servo_STAND = tuple(z[0].copy() for z in balance_walk())
EYE = np.array([0.06, 0.0, 0.42])


def support(i=100):
    feet, l, z, c, h = servo_STAND
    u = smooth((i - 10) / 50)
    f = feet.copy()
    f[:, 1] += balance_SIDES * 0.012506 * (1 - u)
    return f, l, z, c, h, 0.757 - 0.011 * u


def rotvec(R):
    return Rotation.from_matrix(R).as_rotvec()


def servo_exp(w):
    return Rotation.from_rotvec(w).as_matrix()


def mix(a, b, t):
    return a + t * (b - a)


class Servo(Balance):
    def __init__(self):
        super().__init__()
        m = self.m
        self.wrist = np.array([m.body('g1_' + s + '_wrist_yaw_link').id for s in ('left', 'right')])
        self.torso = m.body('g1_torso_link').id
        self.physical = mj.MjData(m)
        self.feedback = 2.25514778
        self.velocity = 0.36978392
        self.motors[:29, 2] *= 1.23602536
        self.motors[:29, 3] *= 1.00301189
        self.dqgain *= 1.16749948
        self.upper_gains = np.array([[365, 300, 245, 265, 62, 64, 60], [7.0, 6.8, 5.4, 5.0, 1.5, 1.5, 1.5]])
        self.eye6 = np.eye(6)
        self.eye7 = np.eye(7)
        self.desired = np.zeros((2, 3))
        self.tooldist = np.zeros(2)
        self.tau_add = np.zeros(14)

    def measure(self, obs):
        # Define the floor and origin from the measured soles in double support.
        d = self.physical
        d.qpos[:3] = 0
        d.qpos[3:7] = tilt(obs[43:46])
        d.qpos[self.qa] = obs[:43]
        mj.mj_kinematics(self.m, d)
        base = -d.xpos[self.feet].mean(0)
        base[2] = 0.035 - d.xpos[self.feet, 2].min()
        d.xpos[:] += base
        d.qpos[:3] = base
        return d

    def eye(self, obs):
        d = self.measure(obs)
        R = d.xmat[self.torso].reshape(3, 3)
        return d.xpos[self.torso] + R @ EYE, R.copy()

    def tools(self, pad=servo_PAD, d=None):
        d = self.d if d is None else d
        R = d.xmat[self.wrist].reshape(2, 3, 3)
        return d.xpos[self.wrist] + (R @ pad[:, :, None])[..., 0], R

    def pose(self, q, feet=servo_STAND[0], com=servo_STAND[3], heading=0, alt=0.746, tilt=(0.0, 0.0)):
        self.q[12:] = q[12:]
        self.lower(feet, com, heading, alt, tilt)
        return self.q.copy()

    def aim(
        self,
        seed,
        target,
        R,
        active=(0, 1),
        pad=servo_PAD,
        alt=0.746,
        tilt=(0.0, 0.0),
        com=servo_STAND[3],
        iters=10,
        regular=0.0085,
        orient=0.11,
        feet=servo_STAND[0],
        heading=0.0,
    ):
        """Damped geometric projection. The 6x7 matrices are robot Jacobians."""
        q, d, m = self.q, self.d, self.m
        q[12:] = np.clip(seed[12:], *self.lim[12:].T)
        jac = self.jac
        # Wrist pose priority plus a small joint-centering term in the null space.
        for n in range(iters):
            self.lower(feet, com, heading, alt, tilt)
            any_err = False
            positions, rots = self.tools(pad)
            for h in active:
                limb = servo_ARM[h]
                ids = self.va[limb]
                e = target[h] - positions[h]
                w = rotvec(R[h] @ rots[h].T)
                self.tooldist[h] = np.linalg.norm(e)
                if e @ e < 1e-10 and w @ w < 1e-7:
                    continue
                any_err = True
                j = jac[h]
                mj.mj_jac(m, d, j[:3], j[3:], positions[h], self.wrist[h])
                a = j[:, ids].copy()
                a[3:] *= orient
                err = np.r_[e, w * orient]
                reg = regular + min(0.028, 0.10 * np.linalg.norm(e))
                lo = self.lim[limb, 0] + 0.005 - q[limb]
                hi = self.lim[limb, 1] - 0.005 - q[limb]
                block = np.zeros(7)
                for pass_index in range(4):
                    v = a.T @ np.linalg.solve(a @ a.T + reg**2 * self.eye6, err)
                    # Redistribute a saturated joint's residual over the remaining joints.
                    bound = (v > hi + 0.0001) | (v < lo - 0.0001)
                    if pass_index == 3 or not bound.any():
                        break
                    i = np.argmax(np.maximum(v - hi, lo - v))
                    dz = np.clip(v[i], lo[i], hi[i])
                    err -= a[:, i] * dz
                    a[:, i] = 0.0
                    block[i] = dz
                v += block
                v *= min(1.0, 0.20 / max(1e-8, np.abs(v).max()))
                q[limb] += np.clip(v, lo, hi)
            if not any_err:
                break
        self.lower(feet, com, heading, alt, tilt)
        self.desired = target.copy()
        return q.copy()

    def static(self, obs, q, alt=0.746, tilt=(0.0, 0.0), com=None, forces=None, pad=servo_PAD):
        feet, l, z, c, h = servo_STAND
        if com is None:
            com = c
        c = self.command(obs, feet, l, z, com, h, alt, tilt, q[12:])
        self.wrench(forces, pad)
        return c

    def wrench(self, forces, pad=servo_PAD, stiffness=1.0):
        self.motors[15:29, 2:4] = np.tile(self.upper_gains.T, (2, 1)) * [stiffness, np.sqrt(stiffness)]
        if forces is not None:
            positions, rots = self.tools(pad)
            for j, b in enumerate(self.wrist):
                jac = self.jac[j, :3]
                mj.mj_jac(self.m, self.d, jac, None, positions[j], b)
                self.motors[servo_ARM[j], 4] += forces[j] @ jac[:, self.va[servo_ARM[j]]]


# Camera geometry from the public training rigs.
def sight_axes(torso, pitch, fy=70):
    a = np.deg2rad(pitch)
    s, c = np.sin(a), np.cos(a)
    return torso @ np.array([[0, -s, c], [-1, 0, 0], [0, -c, -s]]), 240 / np.tan(np.deg2rad(fy / 2))


def sight_project(world, eye, rot, pitch=50, fy=70):
    A, f = sight_axes(rot, pitch, fy)
    h = (world - eye) @ A
    return np.array([319.5, 239.5]) + f * h[..., :2] / np.maximum(0.03, h[..., 2:])


def sight_unproject(u, v, z, eye, rot, pitch=50, fy=70):
    A, f = sight_axes(rot, pitch, fy)
    ray = np.stack([(u - 319.5) / f, (v - 239.5) / f, np.ones_like(u)], -1) @ A.T
    return eye + (ray * ((z - eye[..., 2:3]) / np.minimum(-0.04, ray[..., 2:])))


# Geometry from one 640 by 480 torso-mounted RGB exposure.
def heading(rgb, R, pitch, fy=70):
    # Vote in orientation space, modulo pi/2. An upright edge contributes no vote.
    m = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    l = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE, 0.8, 0.6, 2.0, 25.0).detect(m)[0]
    if l is None:
        return 0.0, 0.0
    l = l.reshape(-1, 2, 2)
    length = np.linalg.norm(l[:, 0] - l[:, 1], axis=1)
    keep = length >= 25
    if keep.sum() < 2:
        return 0.0, 0.0
    l, length = l[keep], length[keep]
    A, f = sight_axes(R, pitch, fy)
    rays = ((l - [319.5, 239.5]) / f) @ A[:, :2].T + A[:, 2]
    n = np.cross(rays[:, 0], rays[:, 1])
    v = np.abs(n[:, 2]) / np.maximum(0.0001, np.linalg.norm(n, axis=1))
    wt = length**1.6 * np.minimum(1.0, v * 7) ** 2
    a = np.arctan2(-n[:, 0], n[:, 1]) * 4
    score = wt @ np.exp(1j * a)
    coarse = np.angle(score)
    for _ in range(4):
        kernel = np.exp(10.0 * (np.cos(a - coarse) - 1))
        coarse = np.angle((wt * kernel) @ np.exp(1j * a))
    return float(coarse / 4), float(np.sum(wt * kernel) / max(1e-6, wt.sum()))


def alignment_plane(center, heading, shape, pixsize, slant=0.0):
    """Local pixel coordinates. Col points robot-right, row toward the robot.
    slant=0 for a horizontal support, pi/2 for a vertical front face.
    """
    c, s = np.cos(heading), np.sin(heading)
    axis_u = np.array([s, -c, 0.0])
    axis_v = np.array([-c * np.cos(slant), -s * np.cos(slant), -np.sin(slant)])
    h, w = shape[:2]
    origin = center - pixsize * (axis_u * (w // 2) + axis_v * (h // 2))
    return origin, axis_u * pixsize, axis_v * pixsize


def rectify(im, eye, R, pitch, origin, u, v, shape, interp=cv2.INTER_LINEAR):
    a, f = sight_axes(R, pitch)
    mx = a.T @ np.column_stack([u, v, origin - eye])
    mx[:2] *= f
    mx[:2] += np.outer([319.5, 239.5], mx[2])
    return cv2.warpPerspective(im, mx, (shape[1], shape[0]), flags=cv2.WARP_INVERSE_MAP | interp)


# Cross-view voting around a predicted interaction point.
# One detector grid pixel in metres. Matching uses local spatial contrast only.
M = 0.006


def boxsum(x, w):
    # aligned valid windows for an odd filter of side w
    s = cv2.integral(x, sdepth=cv2.CV_64F)
    return (s[w:, w:] - s[w:, :-w] - s[:-w, w:] + s[:-w, :-w]).astype(np.float32)


def blur(img, s):
    return cv2.GaussianBlur(img, (0, 0), s) if s else img


def filtering_features(im, mask=None):
    # A soft threshold stabilizes weak edges against texture noise. Keep polarity
    # and unsigned orientation in separate channels so lighting can change.
    x = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype('f')
    g = blur(x, 0.8)
    u = cv2.Sobel(g, -1, 1, 0, scale=0.125)
    v = cv2.Sobel(g, -1, 0, 1, scale=0.125)
    scale = np.sqrt(u * u + v * v + 7.0**2)
    k = 1.0 / scale
    if mask is not None:
        k *= cv2.erode(mask, np.ones((7, 7), np.uint8))
    u *= k
    v *= k
    pol = 0.78
    a = np.abs(u)
    b = np.abs(v)
    return np.stack([pol * u, pol * v, a - 0.56 * blur(a, 4.0), b - 0.56 * blur(b, 4.0)], -1)


def rectify_features(im, eye, r, pitch, center, a, shape, slant=0.0, metres=M):
    pl = alignment_plane(center, a, shape, metres, slant)
    patch = rectify(im, eye, r, pitch, *pl, shape)
    mask = rectify(np.ones(im.shape[:2], np.uint8), eye, r, pitch, *pl, shape, cv2.INTER_NEAREST)
    return filtering_features(patch, mask)


def scores(area, kernel):
    w = kernel.shape[0]
    energy = float((kernel * kernel).sum())
    q = area[:, :, 0] * area[:, :, 0]
    for c in range(1, area.shape[-1]):
        q += area[:, :, c] * area[:, :, c]
    norm = boxsum(q, w)
    return cv2.matchTemplate(area, kernel, cv2.TM_CCORR) / np.sqrt(
        max(0.01, energy) * np.maximum(1.0, norm + 0.066 * w * w)
    )


def peak(z, prior=0, subpixel=True):
    val = z - prior
    _, _, _, (x, y) = cv2.minMaxLoc(val)
    p = np.array([x, y], float)
    if subpixel and 0 < x < z.shape[1] - 1 and 0 < y < z.shape[0] - 1:
        i = np.array([val[y, x - 1], val[y - 1, x]])
        j = np.array([val[y, x + 1], val[y + 1, x]])
        p += np.clip((i - j) / (2 * np.minimum(-1e-8, i + j - 2 * val[y, x])), -0.5, 0.5)
    return p - (np.array(z.shape[::-1]) - 1) / 2, float(z[y, x])


def pair_xy(shift, ang, metres=M):
    c, s = np.cos(ang), np.sin(ang)
    return metres * np.array([s * shift[0] - c * shift[1], -c * shift[0] - s * shift[1]])


def match(im, eye, r, pitch, guess, ang, filt, extent=0.40, reg=0.08, metres=M):
    radius = int(np.ceil(extent / metres))
    n = radius * 2 + filt.shape[0]
    area = rectify_features(im, eye, r, pitch, guess, ang, (n, n), 0.0, metres)
    z = scores(area, filt)
    v = (np.arange(-radius, radius + 1) / radius) ** 2
    pos, quality = peak(z, reg * (v[:, None] + v))
    xy = pair_xy(pos, ang, metres)
    return guess + np.r_[xy, 0.0], quality


# Single-view cuboid hypotheses from gravity and predicted grasp span.
def lines(rgb, R, pitch):
    a, f = sight_axes(R, pitch)
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE, 0.8, 0.6, 2.0, 22.5)
    y = cv2.normalize(y, None, 5, 250, cv2.NORM_MINMAX)
    v = detector.detect(y)[0]
    if v is None:
        return None
    uv = v.reshape(-1, 2, 2).astype(float)
    length = np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1)
    k = np.argsort(-length)
    k = k[length[k] > 17.0][:125]
    if len(k) < 2:
        return None
    uv = uv[k]
    rays = ((uv - [319.5, 239.5]) / f) @ a[:, :2].T + a[:, 2]
    n = np.cross(rays[:, 0], rays[:, 1])
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=1)[:, None])
    w = abs(n[:, 2])
    vert = (w < 0.050) & (length[k] > 25.0)
    horiz = w > 0.06
    # local yaw of the surface normal, oriented towards front x.
    phi = (np.arctan2(n[:, 1], n[:, 0]) + np.pi / 2) % np.pi - np.pi / 2
    return uv, length[k], rays, vert, horiz, phi


def pairs(rgb, eye, R, pitch, center, yaw, width, height=None, depth=None, meta=False):
    raw = lines(rgb, R, pitch)
    if raw is None:
        return None
    uv, length, rays, vert, horiz, phi = raw
    if height is None:
        height = width * 0.88
    if depth is None:
        depth = width * 0.95
    fwd = np.array([np.cos(yaw), np.sin(yaw)])
    left = np.array([-fwd[1], fwd[0]])
    vi = np.flatnonzero(vert)[:26]
    if vi.size < 2:
        return None
    # Hypotheses have a left and a right vertical boundary.
    pts = rays[vi]
    centerRay = pts.mean(1)
    slope = (centerRay[:, :2] @ left) / np.maximum(0.04, centerRay[:, :2] @ fwd)
    angles = np.arctan2(centerRay[:, :2] @ left, centerRay[:, :2] @ fwd)
    indices = np.where((angles[:, None] - angles[None, :] > 0.13) & (angles[:, None] - angles[None, :] < 1.6))
    li, ri = [vi[ix] for ix in indices]
    if len(li) == 0:
        return None
    # Horizontal lines provide independent yaw measurements. Nearby projected
    # endpoints vote for the top or bottom of each pair.
    hi = np.flatnonzero(horiz & (abs(phi - yaw) < 0.55))[:30]
    anchors = uv[np.stack([li, ri], 1)]
    if len(hi):
        e = uv[hi]
        p = np.stack([e.min(1)[:, 0], e.max(1)[:, 0]], -1)
        u = anchors[:, :, :, 0]
        gap = np.min(abs(u[:, None] - p[None, :, :, None]), axis=3).sum(-1)
        y = anchors[:, :, :, 1]
        gap += np.min(abs(y[:, None, :, :, None] - e[None, :, None, None, :, 1]), axis=(3, 4)).sum(-1)
        best = np.argmin(gap, axis=1)
        closeness = gap[np.arange(len(best)), best]
        lateral = np.where(closeness < 70.0, phi[hi[best]], yaw)
    else:
        lateral = np.full(len(li), yaw)
        closeness = np.full(len(li), 200.0)
    # Incomplete or subdivided edges may have no measured horizontal side.
    yaw0 = np.full(len(li), yaw)
    h = np.concatenate([lateral, yaw0])
    closeness = np.r_[closeness, closeness + 28.0]
    ids = np.stack([np.tile(li, 2), np.tile(ri, 2)], 1)
    boxRays = rays[ids]
    fx = np.stack([np.cos(h), np.sin(h)], 1)
    fy = np.stack([-np.sin(h), np.cos(h)], 1)
    abscissa = np.einsum('nhdi,ni->nhd', boxRays[..., :2], fx)
    ordinate = np.einsum('nhdi,ni->nhd', boxRays[..., :2], fy)
    denom = np.maximum(0.015, abscissa)
    q = (ordinate / denom).mean(2)
    z = boxRays[..., 2] / denom
    dist = width / np.maximum(0.001, q[:, 0] - q[:, 1])
    xy = eye[:2] + fx * (dist[:, None] + depth * 0.5) + fy * (dist * q.mean(1))[:, None]
    high = z.max(2) * dist[:, None] + eye[2]
    low = z.min(2) * dist[:, None] + eye[2]
    midz = center[2]
    targetlo = midz - 0.5 * height
    targethi = midz + 0.5 * height
    # A clipped top is expected in close views. The lower edge is more reliable.
    crop = uv[ids, :, 1].min(2) < 6
    upper_err = np.where(crop, np.maximum(high - targethi, 0), abs(high - targethi))
    lower_err = np.abs(low - targetlo)
    overlap = np.maximum(0.0, np.minimum(high.min(1), targethi) - np.maximum(low.max(1), targetlo))
    th = np.clip(height, 0.14, 0.4)
    coverage = overlap / th
    lateral_err = np.abs((xy - center[:2]) @ left)
    forward_err = np.abs((xy - center[:2]) @ fwd)
    sizecost = np.minimum(0.5, lower_err).mean(1) + 0.7 * np.minimum(0.5, upper_err).mean(1)
    alignment = np.abs(np.diff(low, axis=1)[:, 0]) + 0.8 * np.abs(np.diff(high, axis=1)[:, 0]) * (~crop.any(1))
    score = (
        1.45 * coverage
        + 0.45 * np.exp(-closeness * 0.025)
        - np.minimum(sizecost / th, 1.8)
        - 0.9 * np.minimum(alignment / th, 2.0)
        - 0.63 * lateral_err
        - 0.48 * forward_err
        - 0.5 * abs(h - yaw)
    )
    score[abscissa.min((1, 2)) < 0.03] = -10
    score[(dist < 0.095) | (dist > 1.65)] = -10
    best = score.argmax()
    result = np.column_stack([score, xy, h, low.mean(1), high.mean(1), dist, coverage, closeness])
    if meta:
        return result[np.argsort(-score)]
    return result[best]


# Project and fit upright rectangular outlines to RGB edge evidence.
def silhouette_edges(rgb):
    # Robust to dark synthetic rendering and missing textures.
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 1.0)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=0.125)
    energy = cv2.magnitude(dx, dy)
    raw = energy / (energy + 4.0 + 0.36 * cv2.blur(energy, (23, 23)))
    soft = cv2.GaussianBlur(cv2.dilate(raw, np.ones((5, 5), 'uint8')), (11, 11), 2.2)
    fine = cv2.GaussianBlur(raw, (5, 5), 0.8)
    return 0.6 * soft + 0.4 * fine


def structure(rgb, e, r, pitch):
    info = lines(rgb, r, pitch)
    if info is None:
        return None
    uv, le, ray, vert, hor, phi = info
    f = sight_axes(r, pitch)
    return info, e, f, silhouette_edges(rgb)


def candidates(info, eye, prior, yaw, dim, ref=None):
    uv, le, ray, vert, hor, phi = info
    width, depth, lo, hi = dim
    horiz = hor & (abs(phi - yaw) < 0.42) & (le > 28.0)
    options = np.r_[yaw, yaw - 0.125, yaw + 0.125, phi[horiz][:10]]
    options = np.unique(np.round(options / 0.015)) * 0.015
    idx = np.flatnonzero(vert | horiz)[:32]
    cand = []
    if ref is not None:
        cand.append(ref[:12, [1, 2, 3]])
    # Either end of a long upright edge can anchor a corner. Both upper
    # and lower horizontal contours can also support a partial observation.
    for top, z in enumerate([lo, hi]):
        # Under perspective any horizontal line parallel to the observed face
        # has the same vanishing point irrespective of the unknown range.
        select = uv[idx, :, 1].argmin(1) if top else uv[idx, :, 1].argmax(1)
        rz = ray[idx, select]
        points = eye[:2] + (eye[2] - z) * rz[:, :2] / np.maximum(0.02, -rz[:, 2:])
        rr = options[:, None]
        fwd = np.column_stack([np.cos(rr), np.sin(rr)])
        side = np.column_stack([-np.sin(rr), np.cos(rr)])
        for sign in [1.0, -1.0]:
            shift = 0.5 * depth * fwd + 0.5 * sign * width * side
            xy = points[None] + shift[:, None]
            cand.append(np.column_stack([xy.reshape(-1, 2), np.repeat(options, len(idx))]))
        u = ray[horiz]
        p = eye[:2] + (eye[2] - z) * u[:, :, :2] / np.maximum(0.02, -u[:, :, 2:])
        h = phi[horiz]
        fwd = np.column_stack([np.cos(h), np.sin(h)])
        cand.append(np.column_stack([p.mean(1) + 0.5 * depth * fwd, h]))
        for p0 in (0, 1):
            cand.append(
                np.column_stack(
                    [
                        p[:, p0]
                        + 0.5 * depth * fwd
                        + np.array([-0.5, 0.5])[p0] * width * np.column_stack([-np.sin(h), np.cos(h)]),
                        h,
                    ]
                )
            )
    cand.append(np.array([[prior[0], prior[1], yaw]]))
    out = np.vstack(cand)
    dist = np.abs(out[:, :2] - prior[:2])
    out = out[(dist[:, 0] < 0.60) & (dist[:, 1] < 0.63)]
    return out


# front low-left, low-right, high-left, high-right, rear-high-left, rear-high-right
START = [0, 0, 1, 2, 2, 3, 4]


END = [1, 2, 3, 3, 4, 5, 5]
WEIGHT = np.array([1.15, 1.05, 1.05, 1.3, 0.43, 0.43, 0.38])


def silhouette_corners(centers, dim):
    width, depth, lo, hi = dim
    c, s = np.cos(centers[:, 2]), np.sin(centers[:, 2])
    x = 0.5 * depth * np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0])
    y = 0.5 * width * np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    p = np.empty((len(c), 6, 3))
    p[:, :, 0] = centers[:, 0, None] + c[:, None] * x - s[:, None] * y
    p[:, :, 1] = centers[:, 1, None] + s[:, None] * x + c[:, None] * y
    p[:, :, 2] = [lo, lo, hi, hi, hi, hi]
    return p


def assess(cand, eye, f, field, prior, yaw, dim, penalty=0.10):
    A, lenf = f
    p = silhouette_corners(cand, dim)
    v = (p - eye) @ A
    uv = (v[:, :, :2] / np.maximum(0.01, v[:, :, 2:])) * lenf + [319.5, 239.5]
    a, b = uv[:, START], uv[:, END]
    t = np.linspace(0.04, 0.96, 17)[None, None, :, None]
    sample = (a[:, :, None] + t * (b - a)[:, :, None]).astype('f')
    q = sample.reshape(len(cand), -1, 2)
    response = cv2.remap(field, q, None, cv2.INTER_LINEAR).reshape(sample.shape[:-1])
    inside = (
        (sample[:, :, :, 0] >= 1)
        & (sample[:, :, :, 0] <= 638)
        & (sample[:, :, :, 1] >= 1)
        & (sample[:, :, :, 1] <= 478)
    )
    active = inside.mean(2)
    score = (response.mean(2) @ WEIGHT) / np.maximum(2.8, active @ WEIGHT)
    coverage = np.minimum(1.0, active @ WEIGHT / 4.0)
    score *= 0.7 + 0.3 * coverage
    dxy = cand[:, :2] - prior[:2]
    score -= penalty * (np.sum(dxy * dxy, axis=1) + 0.4 * (cand[:, 2] - yaw) ** 2)
    score[v[:, :4, 2].min(1) < 0.08] = -1
    return score


def silhouette_estimate(st, prior, yaw, dim, ref=None, penalty=0.10):
    if st is None:
        return None
    info, eye, f, field = st
    cand = candidates(info, eye, prior, yaw, dim, ref)
    if not len(cand):
        return None

    def score(c):
        return assess(c, eye, f, field, prior, yaw, dim, penalty)

    # Local discrete refinements of distinct plausible cuboids.
    peaks = score(cand)
    around = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    for k, dist in ((10, 0.028), (7, 0.013), (5, 0.006), (4, 0.0025)):
        order = peaks.argsort()[::-1][: k * 8]
        best = cand[order]
        bins = np.round(best / np.array([dist, dist, dist * 3.8])).astype(int)
        keep = np.sort(np.unique(bins, axis=0, return_index=True)[1])[:k]
        cand = (best[keep, None] + around * np.array([dist, dist, dist * 3.3])).reshape(-1, 3)
        peaks = score(cand)
    j = np.argmax(peaks)
    return np.r_[peaks[j], cand[j]]


def dimensions(d):
    w = np.clip(d.span - 0.043, 0.14, 0.52)
    return np.array([w, 0.96 * w, d.target[2] - 0.50 * w, d.target[2] + 0.42 * w])


# The policy's motion arithmetic.
action_MIRROR = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])


def action_symmetric(row):
    return np.array([row, row * action_MIRROR])


def action_lateral(center, gap, ang=0.0):
    return center + balance_SIDES[:, None] * gap * balance_yawmat(ang)[:, 1]


def phase(n):
    return smooth(np.linspace(1.0 / n, 1.0, n))


def action_blend(R, Q, t):
    return servo_exp(t * rotvec(Q @ R.swapaxes(-2, -1))) @ R


def action_folded():
    q = NEUTRAL.copy()
    q[servo_ARM] = action_symmetric([0.38, 0.28, 0.0, 1.15, 0.0, 0.0, 0.0])
    q[servo_HAND] = servo_TUCKED
    return q


class Motion:
    def __init__(self, data):
        self.d = data
        self.b = b = Servo()
        self.base_gains = b.motors[:29, 2:4].copy()
        self.ob = np.zeros(46)
        self.need_rgb = False
        self.image = None
        self.steps = 0
        self.stage = 'settle'
        self.gen = self.run()
        self.tilt = np.zeros(2)
        self.alt = 0.746
        self.force = np.zeros((2, 3))
        self.pad = servo_PAD
        self.com = servo_STAND[3].copy()
        self.log = []
        self.finished = False
        self.last = None
        self.fault = None

    def __call__(self, obs, rgb=None):
        if obs.shape != (46,) or not np.isfinite(obs).all():
            raise ValueError('Expected robot measurements')
        if self.need_rgb and (rgb is None or rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3)):
            raise ValueError('Expected ego RGB')
        self.ob[:] = obs
        self.image = rgb if self.need_rgb else None
        self.need_rgb = False
        # Degenerate visual geometry must not create a second attempt. Keep
        # the preceding setpoints with zero reference speed and report the event.
        if self.fault is not None:
            self.steps += 1
            return self.last.copy()
        try:
            cmd = next(self.gen)
        except (ArithmeticError, IndexError, ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            if self.last is None:
                raise
            self.fault = (self.steps, self.stage, type(exc).__name__, str(exc)[:160])
            self.log.append(('numerical_hold', *self.fault))
            self.need_rgb = False
            self.stage = 'hold_after_fault'
            cmd = self.last.copy()
            cmd[1:215:5] = 0.0
        self.steps += 1
        self.last = cmd.copy()
        return self.last

    def run(self):
        yield from self.settle()
        yield from self.idle()

    def settle(self):
        self.stage = 'settle'
        q = action_folded()
        if abs(getattr(self.d, 'offset', 0.0)) > 1.0 and self.d.target[0] < 0.21:
            # Keep elbows in and wrists above a close surface on the turning side.
            q[servo_ARM] = action_symmetric([0.53, 0.096, 0.0, -0.749, 0.0, 0.0, 0.0])
        for i in range(100):
            yield self.b.command(self.ob, *support(i), upper=mix(NEUTRAL[12:], q[12:], smooth((i - 2) / 37)))

    def wait(self, n, expose=False):
        if expose:
            n += (-(self.steps + n)) % 10
        for k in range(n):
            if expose and k == n - 1:
                self.need_rgb = True
            yield self.b.static(self.ob, self.b.q, self.alt, self.tilt, self.com, self.force, self.pad)

    def idle(self):
        self.finished = True
        if self.stage == 'settle':
            self.stage = 'stand'
        while True:
            yield from self.wait(50)

    def walk_to(self, goal, turn, expose=False, carry=False):
        b = self.b
        self.stage = 'transport' if carry else 'approach'
        delta = np.asarray(goal, dtype=float).copy()
        if abs(turn) < 0.018:
            turn = 0.0
        if np.linalg.norm(delta) < 0.026 and abs(turn) < 0.04:
            if expose:
                yield from self.wait(10, True)
            return np.r_[0.0, 0.0, 0.0]
        delta = delta.clip(-2.5, 2.5)
        turn = float(np.clip(turn, -np.pi, np.pi))
        path = balance_walk(*delta, turn)
        self.log.append(('travel', self.steps, *delta, turn))
        b.motors[:29, 2:4] = self.base_gains
        for f, w, z, c, h in zip(*path):
            yield b.command(self.ob, f, w, z, c, h, self.alt, self.tilt)
        b.pelvis[:2] = balance_yawmat(-turn)[:2, :2] @ (b.pelvis[:2] - delta)
        if expose:
            yield from self.wait(20 - self.steps % 10, True)
        return np.r_[delta, turn]

    def joints(self, q, n, tilt=None, alt=None, com=None):
        b = self.b
        q0 = b.q.copy()
        h0 = self.alt
        t0 = self.tilt.copy()
        c0 = self.com.copy()
        f0 = self.force.copy()
        if tilt is None:
            tilt = t0
        if alt is None:
            alt = h0
        if com is None:
            com = c0
        sweep = (
            self.stage == 'reach'
            and n == 115
            and getattr(self, 'packaged', False)
            and 0.67 < self.d.target[2] < 0.91
        )
        if sweep:
            # Slide below the top plank first, then bring the open hand in.
            arc = np.asarray(
                getattr(
                    self,
                    'bow_motion',
                    (0.050494, 0.199079, -0.278694, -0.010843, 0.085621, -0.024441, -0.152067),
                )
            )
            h = self.d.active[0]
        for u in phase(n):
            self.tilt = mix(t0, np.asarray(tilt), u)
            self.alt = mix(h0, alt, u)
            self.com = mix(c0, com, u)
            self.force = (1 - u) * f0
            target = mix(q0, q, u)
            if sweep:
                target[servo_ARM[h]] += 16.0 * u * u * (1.0 - u) * (1.0 - u) * arc
            yield b.static(self.ob, target, self.alt, self.tilt, self.com, self.force, self.pad)

    def reach(
        self, pos, rot, n, active, grip=None, force=None, tilt=None, waist=None, alt=None, orient=0.11, com=None
    ):
        b = self.b
        q = b.q.copy()
        p0, r0 = b.tools(self.pad)
        grip0 = q[servo_HAND].copy()
        f0 = self.force.copy()
        t0 = self.tilt.copy()
        w0 = q[12:15].copy()
        c0 = self.com.copy()
        h0 = self.alt
        for u in phase(n):
            if tilt is not None:
                self.tilt = mix(t0, np.asarray(tilt), u)
            if waist is not None:
                q[12:15] = mix(w0, np.asarray(waist), u)
            if alt is not None:
                self.alt = mix(h0, alt, u)
            if com is not None:
                self.com = mix(c0, com, u)
            if grip is not None:
                q[servo_HAND] = mix(grip0, grip, u)
            if force is not None:
                self.force = mix(f0, force, u)
            q = b.aim(
                q,
                mix(p0, pos, u),
                action_blend(r0, rot, u),
                active,
                self.pad,
                self.alt,
                self.tilt,
                self.com,
                iters=3,
                orient=orient,
            )
            yield b.static(self.ob, q, self.alt, self.tilt, self.com, self.force, self.pad)

    def compact_start(self, active, q=None, high=False):
        if q is None:
            q = action_folded()
        pre = self.b.q.copy()
        side = action_symmetric([0.2, 1.56, 0.2, 1.26, 0.0, 0.0, 0.0])
        if high:
            side = action_symmetric([0.86, 2.13, -0.24, 1.99, 0.0, 0.0, 0.0])
        for h in active:
            pre[servo_ARM[h]] = side[h]
            pre[servo_HAND[h]] = q[servo_HAND[h]]
        self.stage = 'clear'
        if len(active) == 1 and (
            getattr(self, 'roll_to_basket', False)
            or getattr(self, 'writing_surface', False)
            or (getattr(self, 'packaged', False) and 0.67 < self.d.target[2] < 0.91)
        ):
            h = active[0]
            side = balance_SIDES[h]
            pre[servo_ARM[h]] = [0.871, 0.317 * side, 0.876 * side, -0.586, 0.0, 0.0, 0.0]
            if not getattr(self, 'raised_arm', False):
                yield from self.joints(pre, 59)
            self.raised_arm = False
            pre[servo_ARM[h]] = [-0.346, 0.323 * side, 0.812 * side, -0.902, 0.0, 0.0, 0.0]
            yield from self.joints(pre, 56)
            return
        yield from self.joints(pre, 102 if high else 78)

    def box(self, center, ang, half, inset=0.020, press=14.0, lift=0.24):
        b = self.b
        active = (0, 1)
        self.pad = servo_PAD
        q = action_folded()
        q[servo_ARM] = action_symmetric([-0.33, 0.42, -0.13, 0.26, -0.1, 0.0, 0.13])
        q[14] = 0.26
        yield from self.compact_start(active)
        self.stage = 'reach'
        B = balance_yawmat(ang)
        R = np.stack([B] * 2)
        spread = half + 0.085
        tilt = (0.12, 0.0)
        start = b.q.copy()
        desired = action_lateral(center, spread, ang)
        q = b.aim(q, desired, R, active=active, tilt=tilt, iters=20)
        b.q[:] = start
        yield from self.joints(q, 111, tilt=tilt)
        self.stage = 'grip'
        grasp = action_lateral(center, half - inset, ang)
        force = -balance_SIDES[:, None] * press * B[:, 1]
        yield from self.reach(grasp, R, 63, active, force=force)
        yield from self.wait(20)
        self.stage = 'lift'
        lifted = grasp + [-0.015, 0.0, lift]
        yield from self.reach(lifted, R, 83, active)
        self.stage = 'hold'
        yield from self.wait(100)


def perceive(d, im, eye, r, prior=None, box=False, extent=0.4):
    if prior is None:
        prior = d.target.copy()
    a, q = heading(im, r, d.pitch)
    ang = a if q > 0.24 else 0.0
    if box:
        edge = pairs(im, eye, r, d.pitch, prior, ang, d.span - 0.04)
        if edge is not None and edge[0] > 0.56:
            return np.r_[edge[1:3], prior[2]], edge[3], edge[0], 'sides'
        if extent > 0.25:
            st = structure(im, eye, r, d.pitch)
            dim = dimensions(d)
            rect = silhouette_estimate(st, prior, ang, dim)
            if rect is not None and rect[0] > 0.255:
                return np.r_[rect[1:3], prior[2]], rect[3], min(0.55, rect[0]), 'outline'
    if d.kernel is None:
        return prior.copy(), ang, 0.0, 'prior'
    point, quality = match(im, eye, r, d.pitch, prior, ang, d.kernel, extent=extent)
    return point, ang, quality, 'correlation'


# One-hand closing, hook and transport mechanics.
def palm_view(side, angle=0.5, yaw=0):
    return balance_yawmat(yaw) @ Rotation.from_euler('YX', [angle, balance_SIDES[side] * np.pi / 2]).as_matrix()


def neutral_arm(h, d, opened=0.0):
    q = action_folded()
    q[servo_ARM[h]] = d.pose[servo_ARM[h] - 12]
    q[servo_HAND[h]] = servo_TUCKED[h] * opened if np.ndim(opened) == 0 else opened
    return q


def xyz(point):
    return np.tile(point, (2, 1))


class Hands(Motion):
    def hand_pre(self, h, pose, R, above, tilt, alt, clear=True, high=False):
        self.pad = CAGE
        q = pose.copy()
        if clear:
            yield from self.compact_start((h,), q, high=high or above[2] > 1.21 or abs(self.d.offset) > 0.25)
        self.stage = 'reach'
        b = self.b
        start = b.q.copy()
        q = b.aim(q, xyz(above), np.stack([R, R]), (h,), CAGE, alt=alt, tilt=tilt, iters=30)
        b.q[:] = start
        yield from self.joints(q, 115, tilt, alt)
        yield from self.wait(10)

    def move_tool(self, h, point, R, n, grip=None, **kwargs):
        both = np.stack([R, R])
        fingers = self.b.q[servo_HAND].copy()
        if grip is not None:
            fingers[h] = grip
        yield from self.reach(xyz(point), both, n, (h,), grip=fingers, **kwargs)

    def upper(
        self,
        h,
        point,
        R,
        opened=0.0,
        rise=0.145,
        alt=0.746,
        lean=None,
        waist=None,
        displace=None,
        clear=True,
        high=False,
    ):
        z = point[2]
        if lean is None:
            lean = np.clip((1.0 - z) * 1.1, 0.0, 0.35)
        if waist is None:
            waist = [-balance_SIDES[h] * 0.16, 0.0, 0.13]
        q = neutral_arm(h, self.d, opened)
        q[12:15] = waist
        if displace is None:
            displace = np.array([-0.02, 0.0, rise])
        if high >= 2:
            raised = prelift_raised
            yield from raised(self, h, q, R, point + displace, (lean, 0.0), alt, kind=int(high))
        elif high:
            yield from self.hand_pre(h, q, R, point + displace, (lean, 0.0), alt, clear, high=True)
        else:
            yield from self.hand_pre(h, q, R, point + displace, (lean, 0.0), alt, clear)
        if getattr(self, 'track_kind', None):
            refine = detail_refine
            refine(self, h, point, R)
        self.stage = 'lower'
        yield from self.move_tool(h, point, R, 70)
        yield from self.wait(9)

    def grip(self, h, point, R, close=None, bias=(0.0, 0.0, 0.0), arc=(0.0, 0.0, 0.0), duration=50):
        self.stage = 'enclose'
        if close is None:
            close = servo_TUCKED[h]
        goal = point + np.asarray(bias)
        yield from self.move_tool(h, goal, servo_exp(np.array(arc)) @ R, duration, close)
        yield from self.wait(13)

    def lift_one(self, h, point, R, offset=(-0.024, 0.0, 0.16), duration=68):
        self.stage = 'lift'
        yield from self.move_tool(h, point + np.asarray(offset), R, duration)
        self.stage = 'hold'
        yield from self.wait(60)


# Triangulate scene edges from two allowed views.
def unit(a):
    return a / max(1e-9, np.linalg.norm(a))


@dataclass
class Exposure:
    rgb: np.ndarray
    eye: np.ndarray
    r: np.ndarray
    pitch: float

    def project(self, p):
        return sight_project(p, self.eye, self.r, self.pitch)

    def reproj(self, virtual, f, w, h):
        a, g = sight_axes(self.r, self.pitch)
        view = np.array([[g, 0.0, 319.5], [0.0, g, 239.5], [0.0, 0.0, 1.0]]) @ a.T
        basis = virtual @ np.array(
            [[1.0 / f, 0.0, -(w - 1) * 0.5 / f], [0.0, 1.0 / f, -(h - 1) * 0.5 / f], [0.0, 0.0, 1.0]]
        )
        return cv2.warpPerspective(
            self.rgb, view @ basis, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )


def stereo_expose(b, obs, image, pitch):
    eye, r = b.eye(obs)
    # Feet stay planted. De-yaw in their shared frame to compare two exposures.
    f = b.physical.xmat[b.feet].reshape(2, 3, 3).mean(0)
    c, s = unit(f[:2, 0])
    Q = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return Exposure(image, Q @ eye, Q @ r, pitch)


def rectify_pair(a, b, p, f=388.0, w=832, h=480):
    origin = 0.5 * (a.eye + b.eye)
    vx = b.eye - a.eye
    right = unit(vx)
    down = unit(np.cross(p - origin, right))
    forward = np.cross(right, down)
    R = np.stack([right, down, forward], 1)
    if down[2] > 0.0:
        return rectify_pair(b, a, p, f, w, h)
    raw = [x.reproj(R, f, w, h) for x in (a, b)]
    return raw, R, origin, float(np.linalg.norm(vx)), f


def sobel(x):
    y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    u = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=0.125)
    v = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=0.125)
    return u, v


def stereo_points(a, b, p, extent=0.32, debug=False):
    (left, right), R, origin, B, f = rectify_pair(a, b, p)
    t = R[:, 2] @ (p - origin)
    lo = max(0.24, t - extent - 0.05)
    hi = t + extent + 0.08
    h, w = left.shape[:2]
    if not np.isfinite(B + t) or B < 0.0001 or hi <= lo:
        if debug:
            return np.empty((0, 11)), left, right, np.zeros((h, w), 'f')
        return np.empty((0, 11))
    low = int(max(0.0, B * f / hi - 5))
    num = int(min(432, 16 * np.ceil((B * f / lo - low + 6) / 16)))
    if num < 16 or low + num + 5 >= w:
        if debug:
            return np.empty((0, 11)), left, right, np.zeros((h, w), 'f')
        return np.empty((0, 11))
    size = 5
    matcher = cv2.StereoSGBM_create(
        minDisparity=low,
        numDisparities=num,
        blockSize=size,
        P1=size * size * 8 * 3,
        P2=size * size * 32 * 3,
        disp12MaxDiff=2,
        preFilterCap=39,
        uniquenessRatio=8,
        speckleWindowSize=55,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disparity = matcher.compute(left, right).astype('f') / 16
    gy, gx = np.nonzero(disparity > low)
    disp = disparity[gy, gx]
    kx = np.rint(gx - disp).astype(np.int32).clip(0, w - 1)
    z = B * f / disp
    xyz = np.column_stack([gx - (w - 1) * 0.5 - 0.5 * disp, gy - (h - 1) * 0.5, np.full_like(gx, f, dtype='f')])
    xyzo = origin + (xyz * (z / f)[:, None]) @ R.T
    u, v = sobel(left)
    u2, v2 = sobel(right)
    du, dv = u[gy, gx], v[gy, gx]
    du2, dv2 = u2[gy, kx], v2[gy, kx]
    edge = np.sqrt(np.maximum(du * du2 + dv * dv2, 0))
    similar = np.abs(left[gy, gx].astype('i') - right[gy, kx]).sum(1) < 130
    good = (np.linalg.norm(p - xyzo, axis=1) < extent + 0.1) & similar
    for image, cols in [(left, gx), (right, kx)]:
        valid = cv2.erode((image.sum(2) > 1).astype(np.uint8), np.ones((7, 7), np.uint8))
        good &= valid[gy, cols].astype(bool)
    cloud = np.column_stack([xyzo, edge, left[gy, gx], du, dv, gx, gy])[good]
    if debug:
        return cloud, left, right, disparity
    return cloud


# A small camera motion.
def viewpoints(q, p, pitch, angle=0.259, slope=0.12):
    direction = np.arctan2(p[1], max(0.08, p[0]))
    dist = max(0.17, np.linalg.norm(p[:2]) - 0.06)
    down = np.arctan2(1.20 - p[2], dist)
    baseline = np.minimum(angle, 0.55 * dist)
    for sign in (-1, 1):
        t = q.copy()
        roll = sign * baseline
        yaw = direction + roll * (p[2] - 0.79) / dist
        tilt = (down - np.deg2rad(pitch)) * 1.35 + sign * slope
        t[12:15] = np.clip([yaw, roll, tilt], [-1.35, -0.42, -0.36], [1.35, 0.42, 0.38])
        yield t


class Scout(Hands):
    def scan(self, p, angle=0.259, slope=0.12):
        q = self.b.q.copy()
        shots = []
        self.stage = 'triangulate'
        for t in viewpoints(q, p, self.d.pitch, angle, slope):
            n = int(np.clip(88 * np.max(abs(q[12:15] - t[12:15])), 50, 105))
            yield from self.joints(t, n)
            yield from self.wait(20, True)
            shots.append(stereo_expose(self.b, self.ob, self.image, self.d.pitch))
        yield from self.joints(q, n)
        yield from self.wait(18)
        return shots


# Grasp-location estimates from contours triangulated inside this episode.
def edge_points(cloud):
    if len(cloud) < 20:
        return np.empty((0, 3))
    threshold = np.clip(np.percentile(cloud[:, 3], 63) * 0.36, 2.0, 6.0)
    return cloud[cloud[:, 3] > threshold, :3].astype(float)


def vertical(cloud, p, wide=0.062, meta=False):
    # Find a pair of line ridges spanning overlapping heights.
    q = edge_points(cloud)
    q = q[(abs(q - p) < [0.32, 0.32, 0.24]).all(1)]
    if len(q) < 20:
        return None
    w = 0.005
    m = 145
    i, j, z = np.rint((q - p) / w).astype('i').T + m // 2
    grid = np.zeros((m, m, (m + 1) // 2), np.uint8)
    grid[i, j, z // 2] = 1
    sm = cv2.dilate(grid, np.ones((5, 5), np.uint8)).sum(-1, dtype=np.float32)
    # Count distinct occupied heights. A flat tabletop cannot dominate a ridge.
    sm += 0.008 * cv2.boxFilter(grid.sum(-1, dtype=np.float32), -1, (3, 3), normalize=False)
    local = (cv2.dilate(sm, np.ones((7, 7), np.uint8)) == sm) & (sm > 5.1)
    _, _, _, centers = cv2.connectedComponentsWithStats(local.astype(np.uint8))
    centers = centers[1:, ::-1]
    if len(centers) < 2:
        return None
    pts = p[:2] + (centers - m // 2) * w
    line = []
    for v in pts:
        rr = q[np.sum((q[:, :2] - v) ** 2, axis=1) < 0.015**2]
        if len(rr) < 10:
            continue
        base = np.median(rr[:, :2], axis=0)
        lo, hi = np.percentile(rr[:, 2], [2, 98])
        if hi - lo < 0.045:
            continue
        coverage = len(np.unique(np.rint(rr[:, 2] / 0.012)))
        if coverage < 5:
            continue
        line.append([*base, lo, hi, coverage])
    if len(line) < 2:
        return None
    line = np.array(line)
    if len(line) > 80:
        line = line[np.argsort(-line[:, 4])[:80]]
    dist = cdist(line[:, :2], line[:, :2])
    a, b = np.where(np.triu((dist > 0.019) & (dist < 0.127)))
    if len(a) == 0:
        return None
    width = dist[a, b]
    center = (line[a, :2] + line[b, :2]) / 2
    radii = np.linalg.norm(center, axis=1)
    parallel = abs(np.sum((line[a, :2] - line[b, :2]) * center, axis=1)) / np.maximum(0.00001, radii * width)
    lo = np.maximum(line[a, 2], line[b, 2])
    hi = np.minimum(line[a, 3], line[b, 3])
    agree = np.minimum(line[a, 4], line[b, 4]) * 0.012
    mid = 0.45 * hi + 0.55 * lo
    dx = np.linalg.norm(center - p[:2], axis=1)
    height = hi - lo
    cost = np.minimum(0.14, height) * 5.6 + np.minimum(0.135, agree) * 3.3 - 0.38 * parallel
    cost -= abs(width - wide) * 4.5 + abs(mid - p[2]) * 1.55 + np.maximum(0.0, dx - 0.04) * 1.44
    cost -= np.maximum(0.0, np.maximum(lo - p[2], p[2] - hi)) * 1.5
    cost -= np.minimum(0.08, abs(line[a, 2] - line[b, 2]) + abs(line[a, 3] - line[b, 3])) * 2.0
    # In the height direction leave room for the finger pads on a narrow grip.
    zgoal = np.where(height > 0.075, np.clip(p[2], lo + 0.057, hi - 0.047) * 0.62 + 0.38 * mid, mid)
    result = np.column_stack([cost, center, zgoal, width, height, lo, hi, parallel])
    if meta:
        return result[np.argsort(-cost)]
    return result[cost.argmax()]


def shapes_components(x, res=0.008, merge=1):
    # Voxel connected components with a small closing radius to bridge weak edges.
    if not len(x):
        return
    k = np.floor((x - x.min(0)) / res).astype('i')
    occ = np.zeros(k.max(0) + 1, np.uint8)
    occ[tuple(k.T)] = 1
    if merge:
        from scipy.ndimage import maximum_filter

        occ = maximum_filter(occ, size=1 + merge)
    labels, n = label(occ, np.ones((3,) * x.shape[1], 'i'))
    group = labels[tuple(k.T)]
    for j in np.flatnonzero(np.bincount(group) > 22):
        yield x[group == j]


def horizontal(cloud, p, slim=0.0, direction=None, meta=False):
    x = edge_points(cloud)
    x = x[(abs(x - p) < [0.36, 0.36, 0.215]).all(1)]
    pool = []
    for q in shapes_components(x):
        if len(q) < 34:
            continue
        # Robust principal direction. Use only the horizontal axes.
        axis = np.linalg.eigh(np.cov(q[:, :2].T))[1][:, -1]
        if axis[1] < 0:
            axis = -axis
        ortho = np.array([axis[1], -axis[0]])
        rot = np.column_stack([ortho, axis])
        local = np.column_stack([(q[:, :2] - p[:2]) @ rot, q[:, 2] - p[2]])
        lo, hi = np.percentile(local, [2, 98], axis=0)
        width, length, height = hi - lo
        if length < 0.04 or width > 0.17 or height > 0.22:
            continue
        # If the prior is on a long handle, choose a nearby segment away from its ends.
        mid = 0.5 * (lo + hi)
        if length > 0.43:
            mid[1] = np.clip(0.0, lo[1] + 0.12, hi[1] - 0.12)
        around = local[abs(local[:, 1] - mid[1]) < 0.066]
        if len(around) < 16:
            continue
        mn, mx = np.percentile(around, [3.0, 97.0], axis=0)
        if length > 0.21 and mx[2] - mn[2] > 0.065:
            core = around[abs(around[:, 2] - np.median(around[:, 2])) < 0.035]
            if len(core) > 20:
                mn, mx = np.percentile(core, [3.0, 97.0], axis=0)
        span = mx - mn
        mid[0] = 0.5 * (mn[0] + mx[0])
        mid[2] = 0.5 * (mn[2] + mx[2])
        expected = 0.052 - 0.025 * slim
        # A surface or table rim tends to be long and to have only a single edge.
        cost = 1.0 + 0.35 * min(1.0, len(around) / 240) + min(0.17, length) * 1.7
        cost -= 4 * abs(span[0] - expected) + 3.0 * abs(span[2] - expected * 0.7)
        cost -= 2.25 * np.linalg.norm(mid[:2]) + 2.4 * abs(mid[2]) + 1.9 * max(0.0, length - 0.32)
        cost -= 0.42 * max(0.0, 1.0 - span[0] / 0.017) + 0.25 * max(0.0, 1.0 - span[2] / 0.012)
        if direction is not None:
            cost -= 0.24 * (1.0 - abs(direction @ axis))
        target = p + np.r_[rot @ mid[:2], mid[2]]
        pool.append([cost, *target, span[0], length, span[2], *axis, lo[2] + p[2], hi[2] + p[2]])
    if not pool:
        return None
    best = np.array(sorted(pool, key=lambda z: -z[0]))
    if meta:
        return best
    return best[0]


# Small colour predicates generated from training views at contact points.
def palette_features(rgb):
    # Differences scaled by intensity, plus brightness. Varying exposure changes
    # the first two coordinates less than raw hue in a shadow.
    r, g, b = np.moveaxis(np.asarray(rgb, 'f'), -1, 0)
    gain = 240.0 / (np.maximum(np.maximum(r, g), b) + 22.0)
    return np.stack([(r - g) * gain, (g - b) * gain, 0.32 * r + 0.48 * g + 0.20 * b], -1)


def response(rgb, colors):
    f = palette_features(rgb)
    out = np.zeros(f.shape[:-1], 'f')
    for x, y, b, r, w in colors:
        if w <= 0.005:
            continue
        uv = f[..., :2] - np.array([x, y], 'f')
        dist = (uv[..., 0] ** 2 + uv[..., 1] ** 2) / (r * r) + (f[..., 2] - b) ** 2 / (43.0 + r) ** 2
        out = np.maximum(out, w * np.maximum(0.0, 1.0 - dist * 0.26) ** 2)
    return out


def hue_points(cloud, colors, prior, min_z=-0.12, max_z=0.15, extent=0.29):
    if not len(cloud) or colors is None or np.max(colors[:, 4]) < 0.36:
        return []
    components = shapes_components
    z = cloud[:, 2] - prior[2]
    d = np.linalg.norm(cloud[:, :2] - prior[:2], axis=1)
    keep = (z > min_z) & (z < max_z) & (d < extent + 0.09)
    q = cloud[keep]
    if len(q) < 36:
        return []
    response0 = response(q[:, 4:7], colors)
    support = response0 > 0.24
    if support.sum() < 34:
        return []
    parts = []
    for group in components(q[support, :3], 0.010, 1):
        if len(group) < 34:
            continue
        lo, hi = np.percentile(group, [4, 96], axis=0)
        mid = 0.5 * (lo + hi)
        span = hi - lo
        if np.max(span) > 0.375:
            continue
        ratio = min(1.0, np.sqrt(len(group) / 570.0))
        delta = mid - prior
        dist = np.linalg.norm(delta[:2])
        score = ratio * np.exp(-0.50 * (dist / extent) ** 2 - 0.50 * (delta[2] / 0.115) ** 2)
        parts.append((score, mid, span, group))
    return sorted(parts, key=lambda x: -x[0])


# Localize isolated pieces on a contrasting tray and circular sections on a counter.
def smallparts_isolated(cloud, p, theta, round_item=False):
    # The surface of a workpiece is comparatively achromatic. Long planes
    # which include the workbench or tray walls are not grasp candidates.
    r, g, b = cloud[:, 4:7].T
    good = (r > b * 0.71) & (b > r * 0.62) & (g > b * 0.69) & (r > 0.70 * g) & (g > 0.68 * r) & (r > 38)
    limit = abs(cloud[:, 2] - p[2]) < 0.068
    xyz = cloud[good & limit, :3]
    if not len(xyz):
        return None
    c, s = np.cos(theta), np.sin(theta)
    B = np.array([[c, -s], [s, c]])
    cand = []
    if not round_item:
        # Two elevated ends lining up across the same bridge.
        high = xyz[(xyz[:, 2] > p[2] - 0.014) & (xyz[:, 2] < p[2] + 0.038)]
        ends = []
        for x in shapes_components(high, 0.006, 1):
            if len(x) < 45:
                continue
            lo, hi = np.percentile((x[:, :2] - p[:2]) @ B, [3, 97], axis=0)
            if hi[1] - lo[1] > 0.062:
                continue
            mid = 0.50 * (lo + hi)
            if 0.055 < hi[0] - lo[0] < 0.147:
                ends.append((mid, np.median(x[:, 2])))
            elif 0.186 < hi[0] - lo[0] < 0.291:
                for s in (-1, 1):
                    ends.append((mid + np.array([0.071 * s, 0.0]), np.median(x[:, 2])))
        for i, (pos, z) in enumerate(ends):
            for loc, y in ends[:i]:
                dx, dy = abs(pos - loc)
                if dx > 0.044 or abs(y - z) > 0.019 or not 0.13 < dy < 0.217:
                    continue
                mid = (loc + pos) * 0.5
                center = p[:2] + B @ mid
                if np.linalg.norm(mid) > 0.307:
                    continue
                fit = 1.29 - 3.0 * np.linalg.norm(mid) - 6.0 * dx - 5.0 * abs(dy - 0.19)
                cand.append([fit, *center, 0.5 * (z + y) - 0.020, 0.068, dy, 0.033, 0.0, 1.0])
    for x in shapes_components(xyz, 0.009, 1):
        if len(x) < 74:
            continue
        lo, hi = np.percentile((x[:, :2] - p[:2]) @ B, [3, 97], axis=0)
        u, v = hi - lo
        if not 0.025 < u < 0.159 or not 0.037 < v < 0.263:
            continue
        z = np.percentile(x[:, 2], 80)
        zlow = np.percentile(x[:, 2], 8)
        if z - zlow > 0.082:
            continue
        center = p[:2] + B @ (0.5 * (hi + lo))
        dist = np.linalg.norm(center - p[:2])
        if dist > 0.311:
            continue
        span = 0.087 if round_item else 0.160
        size = 0.087 if round_item else 0.071
        fit = 1.02 - 4.0 * abs(span - v) - 3.5 * abs(size - u) - 2.7 * dist - 4.0 * abs(z - p[2])
        fit += 0.15 * min(1.0, len(x) / 620.0)
        # Use the top of a flat part. In a stepped profile, target the
        # lower bridge between the ends, leaving room to cup both edges.
        if round_item:
            top = x[x[:, 2] > z - 0.004]
            if len(top) > 40:
                mid = np.median(top[:, :2], axis=0)
                center += np.clip(mid - center, -0.009, 0.009)
            z = np.percentile(x[:, 2], 94)
        if z - zlow > 0.023 and not round_item:
            z = np.percentile(x[:, 2], 46)
        cand.append([fit, *center, z - 0.006, u, v, z - zlow, len(x), 0.0])
    if not cand:
        return None
    return np.array(max(cand))


def cylinder(cloud, p, colors):
    if not len(cloud):
        return None
    # Look for a connected mass matching the learned hue. Find a plausible
    # axis from the opposite sides at each height, downweighting the handle.
    rgb = cloud[:, 4:7]
    confidence = response(rgb, colors)
    support = (confidence > 0.205) & (abs(cloud[:, 2] - p[2]) < 0.117)
    parts = []
    for x in shapes_components(cloud[support, :3], 0.008, 1):
        if len(x) < 198:
            continue
        lo, hi = np.percentile(x[:, 2], [3, 97])
        if not 0.072 < hi - lo < 0.223:
            continue
        size = np.ptp(x[:, :2], axis=0)
        if size.max() > 0.238 or size.min() < 0.027:
            continue
        center = np.median(x[:, :2], axis=0)
        rays = center / max(0.2, np.linalg.norm(center))
        right = np.r_[-rays[1], rays[0]]
        B = np.column_stack([rays, right])
        q = (x[:, :2] - center) @ B
        fore = np.percentile(q[:, 0], 3)
        rim = q[q[:, 0] < fore + 0.029, 1]
        if len(rim) < 26:
            continue
        line = np.mean(np.percentile(rim, [3, 97]))
        band = q[(abs(q[:, 1] - line) < 0.045), 0]
        if len(band) < 60:
            continue
        back = np.percentile(band, 98)
        depth = np.clip(back - fore, 0.075, 0.103)
        mid = center + B @ [fore + depth * 0.5 + 0.009, line - 0.002]
        dist = np.linalg.norm(mid - p[:2])
        score = 0.6 + 0.45 * min(1.0, len(x) / 1200.0) - 2.0 * dist - abs(hi - lo - 0.128) * 3.7
        parts.append([score, *mid, (lo + hi) * 0.5, depth, hi - lo, lo, hi, dist])
    return np.array(max(parts)) if parts else None


# Tool-frame adjustments for distinct contact geometries, from procedural pick trials.
# offset, wrist change, thumb spread & opposition, flexion, closing sweep, approach
EDGE = (
    0.002696,
    -0.025419,
    0.039348,
    0.390605,
    0.201683,
    0.107362,
    0.019572,
    -0.043638,
    0.689698,
    0.927781,
    0.016934,
    0.00635,
    -0.005444,
    0.034704,
    -0.034069,
    0.012196,
)


CUP = (
    -0.003686,
    0.017182,
    -0.022082,
    0.196045,
    0.019413,
    -0.149363,
    0.212168,
    -0.262142,
    0.367149,
    0.592918,
    -0.003194,
    0.004857,
    0.012012,
    0.153984,
    0.014324,
    -0.025902,
)
PLATE = (
    0.026861,
    -0.013336,
    -0.011905,
    -0.03894,
    0.001561,
    0.076258,
    -0.083888,
    0.135309,
    0.660253,
    1.147091,
    -0.012091,
    0.009377,
    0.000019,
    0.152427,
    -0.046835,
    0.053403,
)
RIDGE = (
    -0.010874,
    -0.000497,
    -0.016161,
    0.120127,
    0.171148,
    -0.006286,
    0.072098,
    0.244561,
    0.8851,
    1.249814,
    -0.001969,
    -0.001954,
    -0.000964,
    0.13724,
    -0.03674,
    0.05357,
)
SHAFT = (
    0.01572,
    0.008885,
    -0.00685,
    0.003754,
    0.016437,
    0.023063,
    0.159642,
    -0.009732,
    0.444775,
    0.840813,
    0.00333,
    -0.003487,
    0.005483,
    0.135682,
    -0.01492,
    -0.005464,
)


# Calibrated for approach error after visual alignment in procedural practice.
SHORT = (
    0.0,
    -0.013336,
    -0.017,
    -0.03894,
    0.001561,
    0.076258,
    -0.083888,
    0.135309,
    0.660253,
    1.147091,
    -0.012091,
    0.009377,
    0.000019,
    0.152427,
    -0.046835,
    0.053403,
)


NIB = (
    -0.004972,
    -0.015695,
    0.002225,
    0.067929,
    -0.038804,
    0.125759,
    -0.312121,
    -0.394988,
    1.04,
    0.756136,
    0.008154,
    -0.013734,
    0.004636,
    -0.196495,
    -0.049711,
    -0.057084,
)
LOOP = (
    -0.046727,
    0.020863,
    -0.009676,
    -0.052917,
    0.092977,
    -0.203815,
    0.261001,
    0.408722,
    1.04,
    1.30437,
    -0.038259,
    -0.012135,
    0.01392,
    -0.047752,
    -0.043534,
    -0.05078,
)
BAR = (
    -0.021221,
    -0.006515,
    -0.0356,
    -0.273771,
    0.146281,
    0.27277,
    0.241281,
    0.398517,
    0.363543,
    0.990524,
    0.02474,
    0.004329,
    -0.006185,
    0.321635,
    -0.016601,
    -0.040007,
)
BOOK = (
    0.022716,
    0.002884,
    0.006705,
    -0.424818,
    -0.010899,
    0.11387,
    -0.231682,
    -0.265565,
    0.90982,
    0.539378,
    0.008938,
    0.012143,
    -0.007717,
    -0.043176,
    -0.082714,
    -0.065139,
)
digits_PAD = (
    0.033049,
    -0.018855,
    -0.06024,
    -0.124257,
    0.089255,
    -0.080377,
    0.065761,
    -0.317185,
    0.529138,
    1.102444,
    0.002378,
    -0.019935,
    0.007619,
    -0.029596,
    -0.018244,
    -0.012833,
)
PINION = (
    0.02055,
    0.012461,
    0.009951,
    0.236027,
    -0.039447,
    0.014622,
    0.417817,
    -0.480667,
    0.862465,
    0.997072,
    0.017073,
    -0.004606,
    -0.005418,
    -0.133572,
    -0.001039,
    -0.011007,
    0.712352,
    0.0,
    0.887254,
    -0.099951,
    1.1454,
    0.852597,
    1.46851,
)
PLUSH = (
    -0.008765,
    0.003414,
    -0.018138,
    -0.418713,
    0.054671,
    -0.322634,
    -0.179144,
    -0.059453,
    0.469554,
    1.015963,
    0.005028,
    -0.01371,
    -0.010411,
    -0.036063,
    -0.01967,
    -0.026595,
    0.163442,
    0.058709,
    0.160223,
    -0.073394,
    1.138218,
    1.239295,
    1.424766,
)
PUMP = (
    0.012277,
    -0.012897,
    -0.038687,
    0.186885,
    0.047941,
    0.143496,
    0.419456,
    -0.039811,
    0.085235,
    0.727175,
    -0.002672,
    -0.010424,
    0.007399,
    0.123342,
    -0.051862,
    0.006445,
    0.289472,
    0.326234,
    0.147844,
    0.743193,
)
ROASTER = (
    0.027981,
    0.032406,
    0.033861,
    -0.179676,
    -0.055543,
    0.16771,
    0.085053,
    -0.936856,
    0.656485,
    0.865544,
    -0.010703,
    0.011086,
    0.005544,
    0.375105,
    0.036531,
    -0.087262,
    0.141263,
    0.212353,
    0.169699,
    0.754657,
)
HANDLEBAR = (
    -0.019631,
    0.015976,
    -0.002273,
    -0.255354,
    -0.143667,
    0.188555,
    0.311675,
    -0.8589,
    1.04,
    1.014761,
    0.017097,
    -0.001829,
    -0.003013,
    -0.026989,
    -0.054434,
    -0.046998,
)


def digits_padded(d, h):
    return (
        len(d.active) == 1
        and 0.55 < d.target[2] < 0.722
        and d.effects
        and d.effects[0].move > 0.82
        and d.effects[0].released > 0.5
        and d.hand[h, 2, 2] > 0.80
    )


def digits_flat_bin(d, h):
    return (
        abs(d.hand[h, 2, 1]) > 0.76
        and d.rel[0] < 0.407
        and d.hand[h, 2, 0] < -0.35
        and d.grasp.reshape(2, 7)[h, 1] * balance_SIDES[h] < 0.0
    )


def digits_raised_rail(d, h):
    if len(d.active) != 1 or not d.effects or abs(d.hand[h, 2, 2]) < 0.78:
        return False
    a = d.effects[0]
    return (
        a.released > 0.5
        and 0.30 < a.move < 0.60
        and a.net[2] > 0.18
        and a.net[1] * balance_SIDES[h] > 0.27
        and d.target[2] > 0.885
    )


ARCH = (
    0.01171,
    -0.018319,
    -0.009658,
    -0.297137,
    -0.030071,
    0.030323,
    -0.235509,
    0.033076,
    0.63093,
    1.332582,
    -0.010662,
    0.009043,
    0.000552,
    0.247809,
    -0.012739,
    0.037973,
    0.091404,
    0.163389,
    0.0,
    0.084401,
    0.822489,
    1.159279,
    1.386604,
)
MUG = (
    0.025952,
    -0.001205,
    -0.022631,
    0.178936,
    0.081113,
    0.008555,
    0.556777,
    -0.587552,
    0.201871,
    0.491408,
    0.006304,
    0.010266,
    0.009809,
    0.213149,
    -0.108988,
    -0.05191,
)
FOLD = (
    0.015465,
    0.008322,
    -0.005506,
    -0.095114,
    0.044754,
    -0.053899,
    0.020263,
    0.203027,
    0.761311,
    0.891679,
    0.002592,
    0.004409,
    0.004959,
    0.081807,
    -0.007609,
    -0.016562,
)
SODA = (-0.008, 0.013, 0.005, -0.081, -0.022, 0.0, 0.0, 0.0, 0.712, 1.0, -0.003, 0.004, 0.0, 0.0, -0.02, 0.0)
PACK = (
    -0.025955,
    -0.004128,
    0.03204,
    0.529366,
    -0.155902,
    -0.05331,
    0.233582,
    -0.092259,
    0.560182,
    0.880287,
    0.008742,
    0.000651,
    0.005743,
    -0.048872,
    -0.027064,
    0.024524,
)
FACING = (
    0.013,
    -0.033,
    0.014,
    -0.325,
    0.023,
    -0.015,
    0.012,
    0.0,
    0.763,
    0.954,
    0.002,
    0.021,
    0.003,
    0.0,
    -0.075,
    0.0,
)


def profile(g, h, p):
    d = g.d
    on_rim = dish_on_rim
    bottle = bands_bottle
    if bottle(d, h) and d.pitch == 35:
        if d.target[2] > 0.9:
            return SODA[:3] + (-0.368, 0.121, 0.01) + SODA[6:]
        return SODA
    if getattr(g, 'packaged', False):
        if d.target[2] <= 0.91:
            return FACING
        a = getattr(g, 'pack_direction', 0.0)
        if 0.043 < a < 0.87:
            # The leading corner on the right is closer. Enter with the palm on
            # the other side to avoid disturbing the package with the wrist.
            return (-0.034, 0.002, 0.044, -1.03, *PACK[4:10], 0.007, 0.0, *PACK[12:14], -0.025, 0.055)
        return PACK
    if on_rim(d, h):
        return FOLD
    q = d.grasp.reshape(2, 7)[h] * balance_SIDES[h]
    r = d.hand[h]
    stats = g.geometric
    technique, HANDLE, SLEEVE, BRIDGE, HUB = (
        suspension_technique,
        suspension_HANDLE,
        suspension_SLEEVE,
        suspension_BRIDGE,
        suspension_HUB,
    )
    axis_style = spans_axis_style
    if axis_style(d, h) == 4:
        return PUMP
    if axis_style(d, h) == 2:
        return ROASTER
    if axis_style(d, h) == 3:
        return HANDLEBAR
    if axis_style(d, h) == 1:
        return NIB
    if digits_padded(d, h):
        return PLUSH if r[2, 0] < -0.395 else digits_PAD
    pr = technique(d, h)
    if pr is HUB:
        return PINION
    if pr is HANDLE:
        return MUG
    if pr is SLEEVE:
        return BOOK
    if pr is BRIDGE:
        return ARCH
    if digits_flat_bin(d, h):
        shape = detail_shape
        if shape(d, h) == 'block':
            return PLATE
        if stats is not None and len(stats) == 9 and stats[8] == 1.0:
            return RIDGE
        if (
            stats is not None
            and len(stats) == 9
            and stats[4] < 0.103
            and 0.112 < stats[5] < 0.176
            and stats[6] < 0.021
        ):
            return SHORT
        return PLATE
    if stats is not None and len(stats) > 9 and r[2, 1] * balance_SIDES[h] > 0.76:
        if stats[4] < 0.038 and stats[5] > 0.096 and stats[6] < 0.038 and r[2, 0] < -0.31:
            return NIB
        if (
            0.096 < stats[4] < 0.177
            and 0.094 < stats[5] < 0.202
            and 0.028 < stats[6] < 0.089
            and r[2, 0] > -0.38
            and q[1] < 0.125
        ):
            return LOOP
    if digits_raised_rail(d, h):
        return EDGE
    if abs(r[2, 2]) > 0.78:
        if np.mean(abs(q[3:])) < 0.57:
            return CUP
        if stats is not None and len(stats) == 10 and r[2, 0] > -0.32 and abs(r[2, 1]) < 0.17:
            return EDGE
    if abs(r[2, 1]) > 0.83 and r[2, 0] > -0.25 and q[1] < -0.08:
        return SHAFT
    return None


def digits_adjust(g, h, p, r, values):
    u = balance_SIDES[h]
    x, y, z, a, b, c, sp, base, curve, middle, slide, dy, dz, twist, stride, sides = values[:16]
    r = balance_yawmat(-u * a) @ r @ servo_exp(np.array([-u * b, 0.0, -u * c]))
    fingers = servo_TUCKED[h].copy()
    fingers[1] = u * curve
    fingers[3::2] *= middle
    fingers[4::2] *= middle**0.5
    opening = np.zeros(7)
    opening[:2] = [sp * u, base * u]
    p = p + np.array([x, -u * y, z])
    bias = np.array([slide, -u * dy, dz])
    arc = np.array([0.0, twist, 0.0])
    reach = [stride, -u * sides, min(0.15, max(0.08, 1.282 - p[2]))]
    high = 2 if values in (BAR, BOOK, digits_PAD) else (values in (CUP, EDGE, SHORT, NIB, LOOP, MUG))
    if len(values) == 23:
        u1, v1, w1, th1, th2, fl1, fl2 = values[16:]
        opening[2:] = np.r_[u1, -v1, -w1, -v1, -w1] * u
        fingers[:] = np.r_[th1, curve, th2, -fl1, -fl2, -fl1, -fl2] * u
        high = 2 if values is PLUSH else 7
    if digits_raised_rail(g.d, h):
        high = 10
    options = dict(opened=opening, displace=reach, high=high)
    if len(values) >= 20 and len(values) != 23:
        lean, hip, tilt, alt = values[16:20]
        options.update(lean=lean, waist=[hip, 0.0, tilt], alt=alt, high=False)
    return p, r, bias, arc, fingers, options


# Line supports.
def supported(cloud, p, orientation, slim, meta=False):
    x = edge_points(cloud)
    x = x[(abs(x - p) < [0.375, 0.375, 0.15]).all(1)]
    if len(x) < 65:
        return None
    # Vote for elevated vertical ends from which an occluded segment can be inferred.
    res = 0.009
    g = 96
    i, j, k = np.rint((x - p) / res).astype('i').T + g // 2
    grid = np.zeros((g, g, 40), np.uint8)
    grid[i, j, k - 28] = 1
    count = cv2.dilate(grid, np.ones((3, 3), np.uint8)).sum(-1, dtype='f')
    sm = count + 0.25 * cv2.GaussianBlur(count, (5, 5), 0.95)
    pick = (cv2.dilate(sm, np.ones((7, 7), np.uint8)) == sm) & (count > 4)
    _, _, _, centers = cv2.connectedComponentsWithStats(pick.astype(np.uint8))
    centers = p[:2] + (centers[1:, ::-1] - 0.5 * g) * res
    posts = []
    for v in centers:
        q = x[np.linalg.norm(x[:, :2] - v, axis=1) < 0.024]
        if len(q) < 15:
            continue
        top = np.percentile(q[:, 2], 96)
        if top < np.min(q[:, 2]) + 0.038:
            continue
        c = np.median(q[q[:, 2] > top - 0.042, :2], axis=0)
        posts.append([*c, top])
    pool = []
    # Look for plausible connected grips. The top of both posts should agree.
    for i, u in enumerate(posts):
        for v in posts[:i]:
            axis = np.subtract(u[:2], v[:2])
            length = np.linalg.norm(axis)
            if not 0.11 < length < 0.51:
                continue
            axis /= length
            dz = abs(u[2] - v[2])
            if dz > 0.038:
                continue
            mid = 0.5 * (np.array(u) + v)
            mid[2] -= 0.011
            if abs(mid[2] - p[2]) > 0.09:
                continue
            rel = x - mid
            side = abs(rel[:, :2] @ np.array([-axis[1], axis[0]]))
            along = abs(rel[:, :2] @ axis)
            bridge = (along < 0.39 * length) & (side < 0.026)
            top = np.count_nonzero(bridge & (abs(rel[:, 2]) < 0.026))
            gap = np.count_nonzero(bridge & (rel[:, 2] < -0.034) & (rel[:, 2] > -0.095))
            score = 1.16 + min(0.24, top / 150.0) - 0.48 * min(1.0, gap / 65.0)
            score -= abs(mid[2] - p[2]) * 6.0 + dz * 7.0 + np.linalg.norm(mid[:2] - p[:2]) * 2.1
            score -= 0.37 * (1 - abs(orientation @ axis))
            if abs(axis[0]) < 0.35 and top < 14:
                score -= 0.34
            pool.append([score, *mid, 0.023, length, 0.023, *axis])
    if not pool:
        return None
    a = np.array(sorted(pool, key=lambda t: -t[0]))
    if meta:
        return a
    return a[0]


def ridges(cloud, p, orientation, slim, head, meta=False):
    # Search in 1-D for a run of contour points with common height and depth.
    x = edge_points(cloud)
    x = x[(abs(x - p) < [0.35, 0.35, 0.116]).all(1)]
    if len(x) < 55:
        return None
    pool = []
    step = 0.008
    nx = 138
    nz = 40
    phi = np.arctan2(orientation[1], orientation[0])
    angles = [phi]
    for rot in [head, head + np.pi / 2]:
        difference = abs(np.cos(rot - phi))
        if difference > 0.62 and difference < 0.9999:
            angles.append(rot)
    for a in angles:
        ax = np.array([np.cos(a), np.sin(a)])
        oth = np.array([ax[1], -ax[0]])
        basis = np.column_stack([oth, ax])
        local = np.column_stack([(x[:, :2] - p[:2]) @ basis, x[:, 2] - p[2]])
        i, j, k = np.rint(local.T / step).astype('i')
        grid = np.zeros((nx, nz, nx), np.uint8)
        grid[i + nx // 2, k + nz // 2, j + nx // 2] = 1
        sm = cv2.dilate(grid, np.ones((5, 5), np.uint8)).sum(-1, dtype='f')
        mm = cv2.dilate(sm, np.ones((6, 6), np.uint8))
        peak = (sm == mm) & (sm > 10)
        _, _, _, centers = cv2.connectedComponentsWithStats(peak.astype(np.uint8))
        centers = (centers[1:, ::-1] - [nx // 2, nz // 2]) * step
        for v in centers:
            line = local[(abs(local[:, 0] - v[0]) < 0.026) & (abs(local[:, 2] - v[1]) < 0.022)]
            if len(line) < 60:
                continue
            ordered = line[np.argsort(line[:, 1])]
            for q in np.split(ordered, np.flatnonzero(np.diff(ordered[:, 1]) > 0.024) + 1):
                if len(q) < 54:
                    continue
                lo, hi = np.percentile(q, [1, 99], axis=0)
                width, length, height = hi - lo
                if length < 0.075 or length > 0.555:
                    continue
                mid = (lo + hi) * 0.5
                if length > 0.37:
                    mid[1] = np.clip(0.0, lo[1] + 0.14, hi[1] - 0.14)
                rel = local - mid
                near = abs(rel[:, 1]) < min(0.066, length * 0.36)
                core = rel[near & (abs(rel[:, 0]) < 0.031) & (abs(rel[:, 2]) < 0.031)]
                if len(core) < 28:
                    continue
                # Strong support on the axis, weaker on both sides. Penalize planes.
                flanks = near & (abs(rel[:, 0]) > 0.036) & (abs(rel[:, 0]) < 0.08) & (abs(rel[:, 2]) < 0.023)
                conn = np.count_nonzero(flanks) / len(core)
                coverage = len(np.unique(np.rint(q[:, 1] / 0.008))) * 0.008
                if coverage < 0.68 * length:
                    continue
                r = np.percentile(core, [3, 97], axis=0)
                across, _, high = r[1] - r[0]
                mid[[0, 2]] += r[:, [0, 2]].mean(0)
                delta = p + np.r_[basis @ mid[:2], mid[2]]
                # A free segment should have fewer features above its centre.
                kk = near & (abs(rel[:, 0]) < 0.031)
                blocked = np.count_nonzero(kk & (rel[:, 2] > 0.022) & (rel[:, 2] < 0.07)) / len(core)
                thin = min(high, across)
                score = 0.98 + 0.34 * min(1.0, coverage / 0.16) - 0.25 * min(2.0, conn)
                score -= 0.46 * min(1.0, blocked * 3.0) + 0.39 * max(0.0, 1.0 - thin / 0.013)
                score -= 2.1 * np.linalg.norm(mid[:2]) + 4.7 * abs(mid[2]) + 1.7 * max(0.0, length - 0.28)
                score -= 0.22 * max(0.0, (across - 0.042) / 0.025) + 0.17 * (1.0 - abs(orientation @ ax))
                pool.append([score, *delta, across, length, high, *ax])
    if not pool:
        return None
    out = np.array(sorted(pool, key=lambda t: -t[0]))
    if meta:
        return out
    return out[0]


# Estimate a visible rectangular footprint around tall, isolated contact edges.
def prism(cloud, p, yaw, meta=False):
    q = edge_points(cloud)
    x = q[(abs(q - p) < [0.32, 0.32, 0.18]).all(1)]
    x = x[(x[:, 2] > p[2] - 0.079) & (x[:, 2] < p[2] + 0.125)]
    if len(x) < 45:
        return None
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    left = np.array([-axis[1], axis[0]])
    B = np.column_stack([axis, left])
    out = []
    # Project across height to join edges of a continuous silhouette.
    for cluster in shapes_components(x[:, :2], res=0.009, merge=2):
        if len(cluster) < 100:
            continue
        a = (cluster - p[:2]) @ B
        lo, hi = np.percentile(a, [2, 98], axis=0)
        sz = hi - lo
        if max(sz) < 0.094 or max(sz) > 0.19 or min(sz) > 0.103:
            continue
        i = np.argmin(sz)
        mid = 0.5 * (lo + hi)
        if sz[i] < 0.05:
            near = p[:2] @ B[:, i]
            mid[i] += np.sign(near) * (0.057 - sz[i]) * 0.5
        ctr = p[:2] + B @ mid
        delta = (q[:, :2] - ctr) @ B
        keep = (abs(delta) < np.maximum(sz * 0.5, 0.024) + 0.012).all(1) & (abs(q[:, 2] - p[2]) < 0.19)
        region = q[keep, 2]
        if len(region) < 40:
            continue
        base, top = np.percentile(region, [2, 98])
        h = top - base
        if not 0.108 < h < 0.34:
            continue
        levels = len(np.unique(np.rint(region / 0.012)))
        zgoal = 0.72 * (0.52 * base + 0.48 * top) + 0.28 * p[2]
        score = min(0.22, h) * 3.0 + min(1.0, levels * 0.068) * 0.43
        score -= abs(max(sz) - 0.127) * 4.0 + abs(min(sz) - 0.063) * 2.0
        score -= np.linalg.norm(mid) * 1.5 + abs(zgoal - p[2]) * 2.0
        out.append([score, *ctr, zgoal, max(sz), h, base, top, min(sz), float(i)])
    if not out:
        return None
    ordered = np.array(sorted(out, key=lambda u: -u[0]))
    return ordered if meta else ordered[0]


# Association between a weak prompt-conditioned visual estimate and local contour geometry.
def locate_geometry(cloud, d, p, theta):
    h = d.active[0]
    U = d.hand[h]
    grip = d.grasp.reshape(2, 7)[h] * balance_SIDES[h]
    slim = np.clip((grip[1] + 0.22) * 2.0, 0.0, 1.0)
    upright = abs(U[2, 2]) > 0.75
    if digits_flat_bin(d, h):
        pick = smallparts_isolated(cloud, p, theta - d.offset, abs(grip[3] - grip[5]) > 0.28)
        if pick is not None and pick[0] > 0.31:
            return pick[1:4].copy(), pick[0], 'part', pick
    if upright:
        bottle, band = bands_bottle, bands_band
        if bottle(d, h):
            narrow = band(cloud, p)
            if narrow is not None:
                return narrow
        if np.mean(abs(grip[3:])) < 0.57:
            cup = cylinder(cloud, p, d.colors)
            if cup is not None and cup[0] > 0.26:
                return cup[1:4].copy(), cup[0], 'cylinder', cup
        box = None if bottle(d, h) else prism(cloud, p, theta - d.offset)
        if box is not None and box[0] > 0.40 and box[4] > 0.109 and box[4] > box[8] * 1.32:
            point = box[1:4].copy()
            point[0] += 0.004
            return point, box[0], 'prism', box
        det = vertical(cloud, p, wide=0.067 - 0.038 * slim)
        if det is None:
            return None
        score, point = det[0], det[1:4].copy()
        if score < 0.145:
            return None
        # The contour of a rounded object lies slightly in front of its axis.
        point[:2] += point[:2] / max(0.1, np.linalg.norm(point[:2])) * 0.005
        return point, score, 'upright', det
    direction = (balance_yawmat(theta) @ U[:, 2])[:2]
    det = horizontal(cloud, p, slim, direction)
    kind = 'crossbar'
    if slim > 0.56:
        head = theta - d.offset
        rail = ridges(cloud, p, direction, slim, head)
        post = supported(cloud, p, direction, slim)
        value = det[0] if det is not None else -0.2
        if rail is not None and rail[0] > 0.51 and rail[0] > value - 0.015 and (rail[6] < 0.053):
            det = rail
            value = rail[0]
            kind = 'rod'
        if (
            post is not None
            and post[5] > 0.151
            and post[0] > 0.41
            and (post[0] > value + 0.02 or p[2] > 1.08 and abs(post[3] - p[2]) < 0.045)
        ):
            det = post
            kind = 'arch'
    if det is None:
        return None
    score, point = det[0], det[1:4].copy()
    if score < 0.30:
        return None
    if det[6] < 0.060 and det[4] < 0.087:
        point[:2] += point[:2] / max(0.1, np.linalg.norm(point[:2])) * 0.003
        point[2] += 0.0018
    return point, score - 0.28, kind, det


class Locate(Scout):
    def look(self, prior=None, box=False, extent=0.4):
        eye, r = self.b.eye(self.ob)
        point, ang, score, method = perceive(self.d, self.image, eye, r, prior, box, extent)
        self.log.append((method, self.steps, *point, ang, score))
        return point, ang, score

    def find_grip(self, p, theta, score, near=False):
        d = self.d
        if not near:
            strength = np.clip((score - 0.15) / 0.16, 0.0, 1.0)
            center = mix(d.target, p, 0.12 + 0.88 * strength)
        else:
            center = p.copy()
        pieces = digits_flat_bin(d, d.active[0])
        if pieces and not near:
            center = d.target + 0.45 * np.clip(p - d.target, -0.07, 0.07)
        shot = stereo_expose(self.b, self.ob, self.image, d.pitch)
        shots = yield from self.scan(center)
        bottle = bands_bottle
        carton, drink = grocery_carton, grocery_drink
        if getattr(self, 'packaged', False):
            if near and d.target[2] > 0.91:
                stripes = wirebar_stripes
                rails = [
                    (s - 0.54 * abs(w - 0.516), *p[:2], a)
                    for v in shots
                    for s, p, a, w, c in stripes(v, 1.16)
                    if not c
                    and s > 0.451
                    and 0.454 < w < 0.625
                    and -0.89 < p[1] < -0.468
                    and 0.292 < p[0] < 0.711
                    and -1.22 < a < -0.612
                ]
                if not rails:
                    # Where the top line breaks at the front edge, fit the
                    # inner horizontal rib, correcting the lower projection.
                    rails = [
                        (s - 0.76 * abs(w - 0.399), p[0] + 0.039, p[1] - 0.094, a)
                        for v in shots
                        for s, p, a, w, c in stripes(v, 1.16)
                        if not c
                        and s > 0.451
                        and 0.368 < w < 0.437
                        and -0.79 < p[1] < -0.415
                        and 0.312 < p[0] < 0.664
                        and -1.565 < a < -1.24
                    ]
                rail = getattr(self, 'box_rail', None)
                if rails and (rail is None or rail[0][0] > 0.474 or abs(rail[1][1]) > 0.51):
                    quality, x, y, a = max(rails)
                    # With both ends visible, the handle midpoint is more
                    # reliable than the furthest tip of a cropped basket.
                    self.box_rail = (np.r_[x + 0.041, y], np.r_[-np.sin(a), np.cos(a)])
                    self.rail_refined = True
                    self.log.append(('basket_bar', self.steps, x, y, a, quality))
            unit = carton(shots, d, center)
            if unit is not None:
                if d.target[2] > 0.91:
                    if near:
                        display = grocery_display
                        ax = [p[2] for v in shots if (p := display(v, 1.11, center, True)) is not None]
                        if ax:
                            self.pack_direction = float(np.median(ax))
                            self.log.append(('lid_axis', self.steps, self.pack_direction))
                    unit[:2] += 0.036 * balance_yawmat(theta)[:2, 0]
                self.log.append(('print', self.steps, *unit))
                return unit, np.r_[0.87, unit, 0.14, 0.21, 0.058, 0.0, 0.0]
        if bottle(d, d.active[0]) and d.target[2] > 0.9 and d.pitch == 35:
            tip = drink([shot, *shots], d, center)
            if tip is not None:
                ray = tip[:2] / np.linalg.norm(tip[:2])
                tip[:2] -= 0.014 * ray
                self.log.append(('cap', self.steps, *tip))
                return tip, np.r_[0.87, tip, 0.081, 0.207, 0.05, 0.0, 0.0]
        cloud = stereo_points(*shots, center, extent=0.39 if not near else 0.27)
        axis_style, locate = spans_axis_style, spans_locate
        way = axis_style(d, d.active[0])
        on_rim, measure = dish_on_rim, dish_measure
        if on_rim(d, d.active[0]):
            estimate = center.copy() if near else d.target.copy()
            estimate[2] = d.rel[2]
            result = measure(shots, estimate)
            if result is not None:
                score, bowl, radius, scatter = result
                if score > 0.095:
                    point = bowl - [0.678 * np.clip(radius, 0.085, 0.112), 0.0, 0.011]
                    self.log.append(('bowl', self.steps, *bowl, radius, scatter, score))
                    return point, np.r_[score, *point, 0.062, 2 * radius, 0.044, 0.0, 1.0]
        shape = locate(shots, center, way)
        if way == 2 and (shape is None or shape[0] < 0.72):
            # The stove front has many horizontal handles below the pan.
            # Scan the plane at grip height for a second consistent pair.
            choices = []
            for u in [0.53, 0.653] if near else [0.66, 0.816, 0.953]:
                for v in (-0.262, -0.093, 0.072, 0.229):
                    guess = np.r_[u, v, d.rel[2] + 0.028]
                    result = locate(shots, guess, way)
                    if result is None:
                        continue
                    w, pt, f = result
                    if 0.959 < pt[2] < 1.047 and w > 0.813 and f < 0.013:
                        choices.append((w - 7 * abs(pt[2] - guess[2]) - 14 * f, pt, f))
            if choices:
                conf, pt, err = max(choices, key=lambda r: r[0])
                if conf > 0.666:
                    self.log.append(('shaft', self.steps, *pt, conf, err))
                    return pt, np.r_[conf, *pt, 0.037, 0.174, 0.031, 0.0, 1.0]
        if shape is not None:
            conf, shaft, err = shape
            if np.linalg.norm(shaft[:2] - center[:2]) < (0.137 if near else 0.251) and (
                way == 1 or conf > 0.72
            ):
                self.log.append(('shaft', self.steps, *shaft, conf, err))
                if way == 1:
                    # Correct the projected cap midpoint for its half-visible diameter.
                    shaft[2] += 0.0029
                    return shaft, np.r_[conf, *shaft, 0.019, 0.142, 0.019, 0.0, 1.0, 0.0, 1.0]
                if way == 4:
                    shaft[2] += 0.004
                    return shaft, np.r_[conf, *shaft, 0.072, 0.156, 0.072, 0.0, 1.0]
                if way == 2:
                    return shaft, np.r_[conf, *shaft, 0.037, 0.174, 0.031, 0.0, 1.0]
        if pieces:
            focus = detail_focus
            tight = focus(self, shots, center, near)
            if tight is not None and self.log[-1][0] != 'stereo_block':
                return tight
        det = locate_geometry(cloud, d, center, theta)
        if pieces and (det is None or det[2] != 'part' or det[3][5] < 0.113):
            # A cluster from the wrong tray can have good stereo support
            # but span only the diameter of a wheel. Ask for a long face.
            workpiece = detail_shape
            if workpiece(d, d.active[0]) == 'block':
                fuse = bed_fuse
                fit = fuse([shot, *shots], 'block', d.rel[2] + 0.016, center)
                if fit is not None:
                    score2, q, w, l, n, phi, err, pair = fit
                    if n >= 2 and l > 0.129 and (not near or np.linalg.norm(q[:2] - center[:2]) < 0.16):
                        q[2] = np.clip(q[2], d.rel[2] + 0.016, d.rel[2] + 0.031)
                        self.log.append(('block_face', self.steps, *q, score2, w, l, phi, n))
                        return q, np.r_[score2, *q, w, l, 0.018, n, 0.0]
        if det is None:
            self.log.append(('weak', self.steps, *center))
            return p, None
        q, s, kind, stats = det
        dist = np.linalg.norm(q[:2] - p[:2])
        safe = dist < (0.16 if near else 0.32) or (score < 0.21 and not near)
        if s < 0.27 and dist > 0.16 and score > 0.34:
            safe = False
        if abs(q[2] - p[2]) > 0.105 and score > 0.40:
            safe = False
        if d.target[2] > 1.07 and abs(q[2] - d.target[2]) > 0.066:
            safe = False
        if kind == 'stripe' and s > 0.56 and not near and np.linalg.norm(q - d.target) < 0.326:
            safe = True
        if kind == 'stripe' and near and d.pitch == 35 and d.target[2] < 0.9:
            tip = drink([shot, *shots], d, center)
            if tip is not None and np.linalg.norm(tip[:2] - q[:2]) < 0.037:
                dx, dy, dz, c = getattr(self, 'cap_motion', (-0.008, 0.0, 0.002, 0.97))
                alternative = tip + np.r_[dx, dy, dz]
                self.log.append(('cap_axis', self.steps, *q, *alternative))
                q = q + c * (alternative - q)
        if kind == 'part':
            safe = s > 0.49 or np.linalg.norm(q - center) < 0.163
        if (
            kind == 'prism'
            and not near
            and s > 0.45
            and digits_raised_rail(d, d.active[0])
            and np.linalg.norm(q - d.target) < 0.39
        ):
            safe = True
        if getattr(self, 'writing_surface', False) and kind == 'crossbar':
            safe = False
        self.log.append((kind, self.steps, *q, float(s), float(bool(safe)), *stats[4:9]))
        return (q, stats) if safe else (p, None)

    def exposed_strip(self, center, retry=0):
        d = self.d
        self.geometric = None
        self.stage = 'inspect'
        yaw, slope = [(0.21, 0.013), (0.31, -0.018), (0.166, 0.07)][retry]
        shots = yield from self.scan(center, yaw, slope)
        cloud = stereo_points(*shots, center, extent=0.255)
        color = hue_points(cloud, d.colors, center, -0.044, 0.109, 0.141)
        axis = d.hand[d.active[0], :, 2]
        pool = []
        for weight, position, size, group in color:
            if size.max() < 0.035 or size[2] > 0.112:
                continue
            pool.append((weight, position.copy(), size))
        base = center.copy()
        det = horizontal(cloud, center, 0.7, axis[:2])
        if det is not None:
            self.log.append(('line', self.steps, *det[1:4], det[0], *det[4:7]))
        if pool:
            w, q, span = pool[0]
            self.log.append(('inside', self.steps, *q, w, *span))
            base = q.copy()
            base[2] = np.clip(q[2] - 0.009, center[2] - 0.02, center[2] + 0.041)
        elif det is not None and np.linalg.norm(det[1:4] - center) < 0.122 and abs(det[3] - center[2]) < 0.052:
            base = det[1:4].copy()
        else:
            q = cloud[(np.abs(cloud[:, :3] - center) < np.r_[0.111, 0.103, 0.054]).all(1)]
            if len(q) > 34:
                base[:2] = np.median(q[:, :2], axis=0)
                base[2] = np.percentile(q[:, 2], 83) - 0.016
        self.log.append(('strip', self.steps, *base))
        return base

    def align_for_reach(self):
        d = self.d
        h = d.active[0]
        padded = digits_padded
        if padded(d, h):
            aim = softbody_aim
            self.geometric = None
            self.reach_x = 0.531
            return (yield from aim(self))
        if getattr(d, 'exposed', False):
            return (yield from self.exposed_strip(d.target))
        if digits_flat_bin(d, h):
            shape = detail_shape
            pose_near, correct = bed_pose_near, bed_correct
            kind = shape(d, h)
            shot = stereo_expose(self.b, self.ob, self.image, d.pitch)
            plan = pose_near(self, kind, h, shot, d.target)
            if plan is not None and kind != 'block':
                return (yield from correct(self, h, kind, plan))
        p, ang, s = self.look()
        axis_style = spans_axis_style
        basket = grocery_basket
        if axis_style(d, h) == 3 and p[2] > 1.08:
            narrow_bar = grocery_narrow_bar
            first = stereo_expose(self.b, self.ob, self.image, d.pitch)
            obj = basket(first, 1.16)
            if obj is None:
                obj = narrow_bar(first)
            if obj is not None:
                center, axis = obj
                phi = float(np.arctan2(axis[1], axis[0]))
                turn = np.clip(phi + 0.39, -0.707, 0.94)
                # Intercept an interior point on the bar, away from both posts.
                point = center + 0.146 * axis
                goal = point - balance_yawmat(turn)[:2, :2] @ np.r_[0.541, -0.148]
                self.log.append(('handle_fit', self.steps, *center, phi, *point))
                actual = yield from self.walk_to(goal, turn, True)
                self.geometric = None
                self.pick_turn = actual[2] - ang
                point = balance_yawmat(-actual[2])[:2, :2] @ (point - actual[:2])
                return np.r_[point, 1.152]
        package = getattr(self, 'packaged', False) and d.target[2] > 0.91
        container = basket(stereo_expose(self.b, self.ob, self.image, d.pitch), 1.16) if package else None
        theta = np.clip(ang * d.axis_quality + d.offset, -1.6, 1.6)
        p, det = yield from self.find_grip(p, theta, s)
        if det is None and s < min(0.29, d.confidence * 0.47):
            self.stage = 'inspect'
            old = self.b.q.copy()
            query = old.copy()
            query[12] = np.clip(np.arctan2(d.target[1], max(0.12, d.target[0])), -0.6, 0.6)
            query[14] = -0.14
            yield from self.joints(query, 48)
            yield from self.wait(22, True)
            pt, a2, s2 = self.look()
            if s2 > s:
                p, ang, s = pt, a2, s2
            theta = np.clip(ang * d.axis_quality + d.offset, -1.6, 1.6)
            yield from self.joints(old, 48)
            yield from self.wait(22)
        if det is not None and len(det) == 10:
            theta += np.clip(-0.36 * np.arctan2(d.hand[h, 1, 0], d.hand[h, 0, 0]), -0.24, 0.24)
        x = 0.444 - 0.07 * max(0.0, p[2] - 0.95) - 0.35 * max(0.0, 0.72 - p[2])
        if d.target[2] > 1.07:
            x = 0.481
            if det is None:
                p[:2] = 0.5 * (p[:2] + d.target[:2])
                p[0] = min(p[0], d.target[0] + 0.104)
        axis_style = spans_axis_style
        grasp = axis_style(d, h)
        if grasp == 3 and p[2] > 1.08:
            x = 0.541
            theta = np.clip(theta - 0.148, -0.88, 0.98)
        if grasp == 2:
            x = np.clip(d.rel[0] + 0.003, 0.525, 0.578)
        if grasp == 4:
            x = np.clip(d.rel[0] - 0.111, 0.421, 0.471)
        if digits_flat_bin(d, h):
            x = 0.422
        y = balance_SIDES[h] * np.clip(abs(d.rel[1]), 0.148, 0.208)
        goal = np.array([x, y, p[2]])
        step = p[:2] - balance_yawmat(theta)[:2, :2] @ goal[:2]
        if (getattr(self, 'roll_to_basket', False) and (step[0] > 0.14 or step[1] < -0.07)) or getattr(
            self, 'writing_surface', False
        ):
            pre = self.b.q.copy()
            pre[servo_ARM[h]] = [0.854, 0.31 * balance_SIDES[h], 0.94 * balance_SIDES[h], -0.42, 0.0, 0.0, 0.0]
            self.stage = 'guard'
            yield from self.joints(pre, 65)
            pre[servo_ARM[h]] = [
                -0.227,
                0.392 * balance_SIDES[h],
                1.19 * balance_SIDES[h],
                -0.883,
                0.0,
                0.0,
                0.0,
            ]
            yield from self.joints(pre, 58)
            self.raised_arm = True
        walkout = yield from self.walk_to(step, theta, True)
        if container is not None:
            pos, axis = container
            local = balance_yawmat(-walkout[2])[:2, :2]
            self.box_rail = (local @ (pos - walkout[:2]), local @ axis)
            self.log.append(('side_rail', self.steps, *self.box_rail[0], *self.box_rail[1]))
        guess = goal.copy()
        guess[:2] = balance_yawmat(-walkout[2])[:2, :2] @ (p[:2] - walkout[:2])
        if d.effects and not d.effects[0].released and d.effects[0].move < 0.325:
            sticker = stripes_sticker
            unproject = sight_unproject
            view = stereo_expose(self.b, self.ob, self.image, d.pitch)
            label = sticker(view)
            if label is not None:
                centre = unproject(*label[1], d.rel[2] + 0.065, view.eye, view.r, view.pitch)
                self.printed = centre
                self.log.append(('label', self.steps, *centre, label[0]))
        if getattr(self, 'leaning_file', False):
            locate = bindings_grip_locate
            self.spine = locate(stereo_expose(self.b, self.ob, self.image, d.pitch))
        close, angle, confidence = self.look(guess, extent=0.165)
        rel = float(walkout[2] - ang)
        adjust = (-angle - rel + np.pi / 4) % (np.pi / 2) - np.pi / 4
        self.pick_turn = rel + np.clip(0.44 * adjust, -0.075, 0.075)
        if det is None and np.linalg.norm(close[:2] - guess[:2]) < 0.116 and confidence > 0.145:
            guess[:2] += 0.84 * (close[:2] - guess[:2])
        pg, fine = yield from self.find_grip(guess, angle + d.offset, confidence, True)
        if fine is not None:
            if (
                det is None
                or (self.log[-1][0] == 'bowl' and np.linalg.norm(pg - guess) < 0.167)
                or np.linalg.norm(pg - guess) < (0.043 if d.target[2] > 1.07 else 0.070)
                or (self.log[-1][0].startswith('stereo_') and np.linalg.norm(pg - guess) < 0.13)
                or (grasp in (2, 4) and self.log[-1][0] == 'shaft' and np.linalg.norm(pg - guess) < 0.145)
            ):
                guess = pg
                det = fine
        guess[:2] = goal[:2] + np.clip(guess[:2] - goal[:2], [-0.074, -0.072], [0.043, 0.072])
        self.geometric = det
        return guess


# In-hand checks from the robot's own encoders and intermittent ego images.
def sample(image):
    pixels = image[10:341:5, 55:585:6].astype(np.float32)
    return pixels / (pixels.max(2, keepdims=True) + 2.0)


class Watch:
    def __init__(self, span):
        self.span = span
        self.clear = 0
        self.template = None
        self.cover = 1.0
        self.previous = 1.0
        self.edge = None
        self.drift = 0.0
        self.log = []
        self.alarm = False
        self.lost = False
        self.ref = None
        self.collapse = 0.0
        self.hooked = False
        self.unloaded = 0

    def look(self, rgb):
        x = sample(rgb)
        if self.template is None:
            # Sample the visible face in several regions, independent of its colour.
            self.template = np.median(
                x[:31, :87].reshape(31, 3, 29, 3)[:30].reshape(3, 10, 3, 29, 3), axis=(1, 3)
            ).reshape(-1, 3)
        match = np.zeros(x.shape[:2], bool)
        for color in self.template:
            match |= np.square(x - color).sum(2) < 0.037
        self.previous = self.cover
        self.cover = float(match[:32].mean())
        # Robust position of the bottom of a broad face in the image.
        rows = match.mean(1)
        ix = np.flatnonzero((rows[3:] + rows[2:-1] + rows[1:-2] + rows[:-3]) > 2.3)
        if len(ix) and self.cover > 0.52:
            lo = int(ix[-1] + 3) * 5 + 10
            if self.edge is None:
                self.edge = lo
            self.drift = lo - self.edge

    def update(self, k, servo, pad, obs, rgb):
        measured = servo.tools(pad, servo.measure(obs))[0]
        gap = np.linalg.norm(measured[0] - measured[1]) - self.span
        flex = np.linalg.norm(obs[servo_HAND] - servo.q[servo_HAND])
        if self.ref is None:
            self.ref = gap
        self.collapse = 0.74 * self.collapse + 0.26 * (self.ref - gap)
        self.clear = (self.clear + 1) if gap < -0.014 and flex < 0.112 else 0
        if rgb is not None:
            self.look(rgb)
            self.log.append((k, float(gap), float(flex), self.cover, self.drift))
        # When the fingers hook over an edge, they can open under load
        # without the distance between the wrists changing appreciably.
        if not self.hooked and np.min(np.linalg.norm(obs[servo_HAND] - servo.q[servo_HAND], axis=1)) > 0.31:
            self.hooked = True
        self.unloaded = self.unloaded + 1 if self.hooked and flex < 0.065 else 0
        if self.unloaded >= 2 and not self.lost:
            self.lost = k
        if not self.alarm and (self.collapse > 0.013 or (self.drift > 45 and self.collapse > 0.007)):
            self.alarm = k
        if not self.lost and (
            self.clear >= 5
            or (self.clear >= 2 and self.cover < 0.38)
            or (self.cover < 0.18 and self.previous < 0.18 and gap < -0.009)
        ):
            self.lost = k
        return bool(self.lost)


# Walk with a two-hand clamp or a single grasp, and pull or push a mobile fixture.
def rollouts(delta, theta, sway=0.97, step=0.109, swing=30, transfer=24, lead=0, **gait):
    feet, loads, zmp, com, heads = balance_walk(
        *delta, theta, step=step, swing=swing, transfer=transfer, lead=lead, **gait
    )
    # A moving tool should not trace every excursion of the pelvis.
    straight = gaussian_filter1d(com, (swing + transfer) * 0.69, axis=0, mode='nearest')
    stage = np.linspace(0, 1, len(feet))
    straight -= (1.0 - stage[:, None]) * (straight[0] - servo_STAND[3]) + stage[:, None] * (
        straight[-1] - delta - balance_yawmat(theta)[:2, :2] @ servo_STAND[3]
    )
    center = mix(com, straight, sway)
    return zip(feet, loads, zmp, com, heads, center)


def brake(delta, turn, sway, i, options):
    """Close the stance after the next safely reachable footprint."""
    stride = options.get('step', 0.109)
    arc = options.get('maxturn', 0.22)
    n = int(np.ceil(max(abs(delta[0]) / stride, abs(delta[1]) / (0.8 * stride), abs(turn) / arc) - 1.0e-7))
    swing = options.get('swing', 30)
    transfer = options.get('transfer', 24)
    offset = options.get('init', 35) + max(options.get('ramp', 25), transfer) - transfer
    some = max(1, int(np.ceil((i + 15 - offset) / (swing + transfer))))
    ratio = min(1.0, some / max(1, n))
    delta = ratio * delta
    turn = ratio * turn
    return delta, turn, islice(rollouts(delta, turn, sway, **options), i, None)


class Loaded(Locate):
    def loaded(self, active, goal, turn=0.0, stiffness=1.0, sway=0.97, mass=0.0, pause=26, **kwargs):
        self.stage = 'transport'
        b = self.b
        delta = np.array(goal, dtype=float)
        turn = float(turn)
        if np.linalg.norm(delta) < 0.012 and abs(turn) < 0.016:
            return
        self.log.append(('loaded', self.steps, *delta, turn))
        p, r = b.tools(self.pad)
        p = p.copy()
        r = r.copy()
        f = self.force.copy()
        q = b.q.copy()
        # Small backward shift to keep the contact load over the support foot.
        trim = -np.clip(mass * 0.44 / 36.0, 0.0, 0.035)
        extra = self.com - servo_STAND[3]
        start = b.pelvis.copy()
        watched = getattr(self, 'watch', None)
        path = rollouts(delta, turn, sway, **kwargs)
        i = -1
        braking = None
        while True:
            i += 1
            if watched is not None and braking is None:
                old = watched.alarm
                lost = watched.update(self.steps, b, self.pad, self.ob, self.image)
                if watched.alarm and not old:
                    self.log.append(('slip', self.steps, float(watched.collapse), watched.cover, watched.drift))
                if lost:
                    braking = i
                    delta, turn, path = brake(delta, turn, sway, i, kwargs)
                    self.log.append(('dropped', self.steps, *delta, turn))
                    self.stage = 'brake'
            frame = next(path, None)
            if frame is None:
                break
            if watched is not None and (braking is None or i - braking < 31):
                period = 10 if watched.alarm else 30
                if (self.steps + 1) % period == 0:
                    self.need_rgb = True
                if braking is not None and self.image is not None:
                    watched.look(self.image)
            feet, l, z, c, h, center = frame
            Y = balance_yawmat(h)
            ref = center - Y[:2, :2] @ servo_STAND[3]
            target = p @ Y.T
            target[:, :2] += ref
            R = Y @ r
            actual = c + Y[:2, :2] @ (extra + np.r_[trim * smooth(i / 42), 0.0])
            if braking is not None:
                relax = smooth((i - braking) / 23.0)
                actual -= Y[:2, :2] @ (extra + np.r_[trim * smooth(i / 42), 0.0]) * relax
                f = self.force * (1.0 - relax)
            q = b.aim(
                q,
                target,
                R,
                active,
                self.pad,
                self.alt,
                self.tilt,
                actual,
                iters=2,
                regular=0.013,
                orient=0.093,
                feet=feet,
                heading=h,
            )
            motion = b.command(self.ob, feet, l, z, actual, h, self.alt, self.tilt)
            b.wrench(f @ Y.T, self.pad, stiffness=stiffness)
            yield motion
        b.pelvis[:2] = balance_yawmat(-turn)[:2, :2] @ (b.pelvis[:2] - delta)
        if braking is not None:
            self.com = servo_STAND[3].copy()
            self.force[:] = 0.0
            self.log.append(('stopped', self.steps, watched.cover))
            self.stage = 'stop'
            yield from self.wait(37)
            yield from self.joints(action_folded(), 121, tilt=(0.0, 0.0), alt=0.746)
            self.stopped = np.r_[delta, turn]
            yield from self.wait(62)
            return
        self.com += np.r_[trim, 0.0]
        yield from self.wait(pause)

    def grip_bar(self, p, active, span, thick=False):
        self.pad = CAGE
        b = self.b
        close = servo_TUCKED * 0.96
        rot = self.d.hand.copy()
        if len(active) > 1:
            goal = action_lateral(p, span)
            for h in active:
                rot[h] = palm_view(h, 0.175)
        else:
            goal = xyz(p)
        if thick:
            goal[:, 0] -= 0.016
        tilt = np.clip((1.0 - p[2]) * 0.92, 0.05, 0.23)
        q = action_folded()
        q[12:15] = [0.0, 0.0, 0.124]
        for h in active:
            q[servo_ARM[h]] = self.d.pose[servo_ARM[h] - 12]
            q[servo_HAND[h]] = close[h] * 0.12
        yield from self.compact_start(active, q)
        self.stage = 'reach'
        pre = b.q.copy()
        above = goal + [-0.034, 0.0, 0.096]
        q = b.aim(q, above, rot, active, CAGE, tilt=[tilt, 0.0], iters=28)
        b.q[:] = pre
        yield from self.joints(q, 89, tilt=[tilt, 0.0])
        self.stage = 'lower'
        yield from self.reach(goal, rot, 62, active)
        self.stage = 'enclose'
        yield from self.reach(goal, rot, 55, active, grip=close)
        yield from self.wait(15)
        self.log.append(('closed', self.steps, *self.ob[servo_HAND[active[0]]]))
        return goal, rot

    def free_bar(self, active):
        self.stage = 'release'
        b = self.b
        p, r = b.tools(self.pad)
        fingers = b.q[servo_HAND].copy()
        for h in active:
            fingers[h] = 0.0
        yield from self.reach(p.copy(), r.copy(), 50, active, grip=fingers)
        yield from self.reach(p + [-0.074, 0.0, 0.124], r.copy(), 64, active)
        yield from self.wait(15)

    def push_mobile(self, a, p, stiffness=None, sway=0.96, **kwargs):
        active = self.d.active
        if len(active) == 2 and a.sweep[0] < -0.23 and abs(a.sweep[1]) > 0.63:
            if not getattr(self, 'edge_tow', False):
                hook = swivel_hook
                yield from hook(self, a, p, **getattr(self, 'tow_motion', {}))
                return
            edges = carrier_edges
            yield from edges(
                self,
                a,
                p,
                z=0.080373,
                x=0.357574,
                dx=0.048692,
                press=22.429035,
                inset=0.02606,
                bend=-0.051046,
                curl=0.56475,
                swing=0.920866,
                stiff=0.935966,
                advance=0.096264,
                yaw=1.176548,
                step=0.103387,
                period=24,
                together=19,
                lead=0,
                mass=0.179093,
                forward=1.137,
                side=0.917,
            )
            return
        span = np.clip(a.spread * 0.5, 0.129, 0.182)
        thick = a.spread < 0.27
        goal, rot = yield from self.grip_bar(p, active, span, thick)
        if abs(a.sweep[1]) > abs(a.sweep[0]) * 0.58:
            kwargs.setdefault('step', 0.060)
            if stiffness is None:
                stiffness = 0.50
        if stiffness is None:
            stiffness = 0.16
        yield from self.loaded(active, a.sweep[:2], a.base[2], stiffness=stiffness, sway=sway, **kwargs)
        yield from self.free_bar(active)


# Find protruding horizontal or vertical handles and raised rims in an RGB-derived cloud.
def planar(action):
    return action.level_motion > 0.14 and action.level_fraction > 0.655


def frame(yaw):
    s, c = np.sin(yaw), np.cos(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def handle(cloud, p, yaw, d, meta=False):
    a = d.effects[0]
    h = d.active[0]
    vertical = abs(d.hand[h, 2, 2]) > 0.75
    along = 2 if vertical else 1
    other = 1 if vertical else 2
    B = frame(yaw)
    # Emphasize elevation for horizontal bars and lateral match for upright bars.
    q = (cloud[cloud[:, 3] > 1.55, :3] - p) @ B
    if not len(q):
        return None
    x = q[(abs(q) < [0.435, 0.463, 0.265]).all(1)]
    if len(x) < 28:
        return None
    out = []
    # A vertical pair of rails is often the boundary between two leaves.
    # A long horizontal rail might be intended for a two-handed push.
    mobile = a.level_motion > 0.79 and a.level_fraction > 0.655
    expected = 0.25 if vertical else (0.54 if mobile else 0.16)

    def decide(pts):
        lo, hi = np.percentile(pts, [2, 98], axis=0)
        span = hi - lo
        if not (0.053 < span[along] < 1.0):
            return
        if not mobile and span[along] > 0.51:
            return
        if span[0] > 0.14 or span[other] > 0.155:
            return
        if span[along] < 1.17 * span[other]:
            return
        mid = 0.5 * (lo + hi)
        if abs(mid[2]) > 0.170:
            return
        near = pts[abs(pts[:, along] - mid[along]) < max(0.035, span[along] * 0.32)]
        if len(near) < 15:
            return
        low, high = np.percentile(near, [3, 97], axis=0)
        band = high - low
        if band[other] > 0.090 or band[0] > 0.112:
            return
        mid[other] = 0.5 * (high[other] + low[other])
        mid[0] = low[0] + np.clip(0.5 * band[0], 0.005, 0.020)
        fill = len(np.unique(np.rint(pts[:, along] / 0.011))) * 0.011
        if fill < 0.52 * span[along]:
            return
        # Reject table lips and cabinet frames which usually have no space behind.
        local = q - mid
        ahead = np.count_nonzero(
            (abs(local[:, along]) < span[along] * 0.32)
            & (abs(local[:, other]) < 0.035)
            & (local[:, 0] < -0.018)
            & (local[:, 0] > -0.104)
        )
        form = np.exp(-abs(np.log(max(0.001, span[along]) / expected)))
        score = 1.15 + 0.74 * form + 0.22 * min(1.0, len(near) / 145)
        score -= 6.7 * abs(band[other] - 0.024) + 2.5 * max(0.0, band[0] - 0.04)
        score -= (4.0 if vertical else 9.0) * abs(mid[2])
        score -= 0.88 * abs(mid[0]) + (1.0 if mobile else 1.8) * abs(mid[1])
        score -= 0.40 * min(1.0, ahead / len(near))
        if vertical:
            # On paired leaves the handle is usually on the working hand's side.
            v = p @ B + mid
            if v[1] * (1 - 2 * h) < -0.012:
                score -= 0.24
            mid[2] = np.clip(0.35 * mid[2], lo[2] + 0.045, hi[2] - 0.045)
        elif mobile:
            if len(d.active) == 1:
                fraction = np.clip(0.5 * d.rel[1], -0.34 * span[1], 0.34 * span[1])
                mid[1] += fraction
        out.append([score, *(p + B @ mid), span[along], band[other], band[0], fill])

    for group in shapes_components(x, 0.007, 1):
        if len(group) > 34:
            decide(group)
    # Additional votes from the surface facing the robot, sliced in the local
    # cross-section. This separates a handle from its mount.
    r = 0.007
    indices = np.rint(x[:, [0, other, along]] / r).astype('i') + 74
    occ = np.zeros((149, 149, 149), np.uint8)
    occ[tuple(indices.T)] = 1
    support = cv2.dilate(occ, np.ones((5, 5), np.uint8)).sum(-1, dtype='f')
    smooth = cv2.GaussianBlur(support, (5, 5), 0.9)
    keep = (cv2.dilate(smooth, np.ones((9, 9), np.uint8)) == smooth) & (support > 11)
    ii = np.argwhere(keep)
    for i, j in ii[np.argsort(-support[keep])[:12]]:
        line = x[(abs(x[:, 0] - (i - 74) * r) < 0.023) & (abs(x[:, other] - (j - 74) * r) < 0.028)]
        if len(line) < 40:
            continue
        order = line[np.argsort(line[:, along])]
        for sub in np.split(order, np.flatnonzero(np.diff(order[:, along]) > 0.032) + 1):
            if len(sub) > 37:
                decide(sub)
    if not out:
        return None
    ranking = np.array(sorted(out, key=lambda a: -a[0]))
    if not mobile and len(ranking) > 1:
        # When the evidence shows adjacent, similar grips, use the sign of
        # the learned transverse motion or hand choice to pick a side.
        local = ranking[:, 1:4] @ B
        side = 1 - 2 * h
        if vertical and abs(a.sweep[1]) > 0.10:
            side = np.sign(a.sweep[1])
        for i in range(len(ranking)):
            delta = local - local[i]
            neighbour = (
                (abs(delta[:, 0]) < 0.066)
                & (abs(delta[:, 2]) < 0.044)
                & (abs(ranking[:, 4] - ranking[i, 4]) < 0.135)
                & (np.abs(delta[:, 1]) > (0.052 if vertical else 0.21))
                & (np.abs(delta[:, 1]) < (0.27 if vertical else 0.65))
            )
            if neighbour.any():
                ranking[i, 0] += 0.55 * np.sign(-side * delta[neighbour, 1].mean())
        ranking = ranking[np.argsort(-ranking[:, 0])]
    if meta:
        return ranking
    head = yaw
    if vertical:
        dx, dy, dz = (ranking[:, 1:4] - ranking[0, 1:4]).T
        pi = (
            (abs(dx) < 0.124)
            & (abs(dz) < 0.095)
            & (abs(dy) > 0.055)
            & (abs(dy) < 0.235)
            & (abs(ranking[:, 4] - ranking[0, 4]) < 0.14)
        )
        if pi.any():
            head = np.clip(np.median(np.arctan(-dx[pi] / dy[pi])), -0.60, 0.60)
    elif mobile:
        normal, credibility = front_normal(cloud, ranking[0, 1:4], yaw)
        if credibility > 23 and abs(normal - yaw) < 0.35:
            head = 0.8 * normal + 0.2 * yaw
    return np.r_[ranking[0], head]


def rings(cloud, p, yaw):
    B = frame(yaw)
    x = (edge_points(cloud) - p) @ B
    x = x[(abs(x) < [0.315, 0.416, 0.425]).all(1)]
    pool = []
    for group in shapes_components(x, 0.009, 1):
        if len(group) < 120:
            continue
        lo, hi = np.percentile(group, [1, 99], axis=0)
        span = hi - lo
        if abs(span[1] - span[2]) > 0.121 or span[0] > 0.18 or span[1] < 0.255:
            continue
        mid = (lo + hi) * 0.5
        v = group[:, 1:] - mid[1:]
        ang = np.arctan2(v[:, 1], v[:, 0])
        rad = np.linalg.norm(v, axis=1)
        radius = np.percentile(rad, 81)
        if radius > 0.319:
            continue
        fill = np.unique(np.rint(ang * 7.0)).size
        if fill < 22:
            continue
        point = mid + np.r_[min(0.0, 0.019 - 0.5 * span[0]), -0.578 * radius, 0.79 * radius]
        score = 1.33 - 2 * np.linalg.norm(point) - 4 * np.std(rad) + fill * 0.011
        pool.append([score, *(p + B @ point), radius, *span])
    return np.array(max(pool, key=lambda v: v[0])) if pool else None


def tool(cloud, d, p, yaw):
    h = d.active[0]
    a = d.effects[0]
    if a.level_motion < 0.79 and a.sweep[0] < -0.08 and abs(a.sweep[1]) > 0.072 and abs(d.hand[h, 2, 2]) < 0.77:
        ring = rings(cloud, p, yaw)
        if ring is not None and ring[0] > 0.47:
            return ring, 'rim'
    found = handle(cloud, p, yaw, d)
    if (
        found is not None
        and a.level_motion > 0.79
        and a.sweep[0] < -0.1
        and len(d.active) > 1
        and found[4] < 0.365
    ):
        # A foreshortened sliver is often one end of an oblique horizontal rail.
        # Reslice parallel to the reconstructed face before moving toward it.
        axis = found[-1]
        other = handle(cloud, p, axis, d)
        if other is not None and abs(other[3] - found[3]) < 0.056 and other[4] > 0.34:
            found = other
    return found, 'bar'


def front_normal(cloud, p, prior):
    """Vote for a planar face using separated vertical strips of reconstructed edges."""
    q = cloud[cloud[:, 3] > 1.43, :3] - p
    q = q[(abs(q) < [0.24, 0.48, 0.425]).all(1)]
    if len(q) < 74:
        return prior, 0.0
    q = q[:: max(1, len(q) // 8000)]
    angles = np.arange(-0.66, 0.665, 0.022)
    x, y = q[:, :2].T
    scores = []
    for ang in angles:
        c, s = np.cos(ang), np.sin(ang)
        i = np.rint((x * c + y * s) / 0.014).astype(np.int32) + 15
        j = np.rint((y * c - x * s) / 0.024).astype(np.int32) + 28
        keep = (i >= 9) & (i <= 28)
        count = np.bincount(64 * i[keep] + j[keep], minlength=64 * 32).reshape(32, 64)
        count = count[:-1] + count[1:]
        # A long surface is better supported than a short edge at a wrong yaw.
        width = np.sqrt(count.clip(0, 4)).sum(1)
        scores.append(max(width) - min(3.0, 6.0 * abs(ang - prior)))
    best = np.argmax(scores)
    if scores[best] < 14:
        return prior, 0.0
    return angles[best], scores[best]


# Transfer horizontal motion to a grip without seeing joint type, axis or object state.
def elbow_basis(R, amount):
    return Rotation.from_rotvec([0.0, amount, 0.0]).as_matrix() @ R


class Articulated(Loaded):
    def probe_panel(self, p, yaw, near=False):
        d = self.d
        a = d.effects[0]
        h = d.active[0]
        round_front = (
            near
            and a.level_motion < 0.79
            and a.sweep[0] < -0.08
            and abs(a.sweep[1]) > 0.072
            and abs(d.hand[h, 2, 2]) < 0.77
            and p[2] < 0.76
        )
        if round_front:
            expose = stereo_expose
            initial = expose(self.b, self.ob, self.image, d.pitch)
        shots = yield from self.scan(p)
        if round_front:
            estimate = porthole_estimate
            center, grade, angle = estimate([initial, *shots], p)
            if grade > 10.4 and np.linalg.norm(center - p) < 0.135:
                self.panel_shape = 'rim'
                self.log.append(('contour', self.steps, *center, grade, angle))
                return center, 1.4
        q = stereo_points(*shots, p, extent=0.36 if near else 0.55)
        if getattr(self, 'reflective_frame', False):
            upright = doorrail_upright
            rod = glass_rod
            candidates = upright(stereo_points(*shots, p, extent=0.57), p, yaw, d, True)
            post = rod(candidates, p)
            if post is not None:
                self.normal = 0.0
                self.log.append(('rail_front', self.steps, *post[1:4], post[0]))
                return post[1:4], post[0]
        detection, method = tool(q, d, p, yaw)
        a = d.effects[0]
        h = d.active[0]
        if (
            a.level_motion < 0.79
            and a.sweep[0] < -0.1
            and abs(a.sweep[1]) > 0.093
            and abs(d.hand[h, 2, 2]) > 0.75
        ):
            upright = doorrail_upright
            post = upright(q, p, yaw, d)
            # A long post, or a pair of short ones, can survive partial clipping.
            if (
                post is not None
                and not getattr(d, 'paired', False)
                and (post[0] > 1.22 or detection is None or detection[0] < 1.11)
            ):
                if abs(d.offset) > 0.68 and post[4] > 0.50:
                    # A transparent panel sometimes exposes the stacks behind it.
                    # If its edge wins the vote, try a grip slightly inboard.
                    post[1:3] += balance_yawmat(post[-1])[:2, :2] @ np.r_[-0.041, 0.069 * balance_SIDES[h]]
                if (
                    detection is None
                    or detection[0] < 1.1
                    or post[4] > 0.35
                    or detection[4] < 0.145
                    or abs(d.offset) > 0.68
                ):
                    detection, method = post, 'bar'
        if detection is None:
            self.log.append(('lost', self.steps, *p))
            return p, 0.0
        if (
            near
            and getattr(self, 'panel_shape', None) == 'rim'
            and (method == 'bar' or (method == 'rim' and abs(detection[4] - self.rim_radius) > 0.023))
            and abs(d.hand[h, 2, 2]) < 0.77
            and abs(detection[2] - p[1]) > 0.043
        ):
            # The two raised arms can obscure one side of a round door. Keep
            # the earlier arc instead of switching to a short vertical edge.
            if method == 'rim' and detection[2] > p[1]:
                # If part of the circle is out of view, keep the height but
                # discount the apparent lateral shift and plane depth.
                p = p + np.clip(
                    (detection[1:4] - p) * [0.04, 0.18, 0.6], [-0.009, -0.026, -0.018], [0.009, 0.026, 0.018]
                )
            self.obscured_rim = True
            self.log.append(('tracked_rim', self.steps, *p))
            return p.copy(), 0.86
        self.panel_shape = method
        if method == 'rim':
            self.rim_radius = detection[4]
        if method == 'bar':
            self.normal = float(detection[-1])
            if d.effects[0].level_motion > 0.79 and d.effects[0].sweep[0] < -0.1 and len(d.active) == 2:
                self.short_visible = detection[4] < 0.365
        self.log.append((method, self.steps, *detection[1:4], detection[0], *detection[4:]))
        return detection[1:4], detection[0]

    def approach_panel(self, a):
        d = self.d
        h = d.active[0]
        p, head, s = self.look()
        if a.net[0] < -0.57 and abs(a.sweep[1]) > 0.087 and a.sweep[0] < 0.0 and len(d.effects) > 1:
            steer, approach = glass_steer, glass_approach
            expose = stereo_expose
            frame = expose(self.b, self.ob, self.image, d.pitch)
            broad, side_start = glass_broad, glass_side_start
            pose = steer(frame, head, d)
            if pose is None and abs(head) > 0.455:
                pose = side_start(head)
            self.long_swing = pose is not None or broad(frame, head)
            if pose is not None:
                self.reflective_frame = True
                try:
                    return (yield from approach(self, pose))
                finally:
                    self.reflective_frame = False
        # Larger ranges are uncertain when only a thin door edge is visible.
        center = mix(d.target, p, np.clip((s - 0.17) / 0.39, 0.24, 0.84))
        if center[0] > 0.90 and s < 0.36:
            center[0] = 0.93
            lateral = -0.78 * head if abs(head) < 0.55 else 0.0
            center[1] = 0.33 * (center[1] - d.target[1]) + d.target[1] - lateral
        self.normal = head
        self.panel_shape = None
        self.obscured_rim = False
        jamb_pose = None
        if a.sweep[0] > 0.36 and a.level_motion < 0.79:
            jamb = gate_jamb
            expose = stereo_expose
            jamb_pose = jamb(expose(self.b, self.ob, self.image, d.pitch))
        measured, score = yield from self.probe_panel(center, head)
        if score > 0.60:
            if self.panel_shape == 'rim' and measured[2] < 0.611 and abs(d.hand[h, 2, 2]) < 0.77:
                # On a partly occluded washer the lower portion of the rim
                # can win the first arc vote. Stand a little off the hinge.
                measured[1] -= balance_SIDES[h] * np.clip(
                    (0.636 - measured[2]) * getattr(self, 'pivot_motion', 1.83), 0.0, 0.084
                )
            if getattr(self, 'short_visible', False):
                measured[1] = 0.36 * measured[1] + 0.64 * center[1]
            center = measured
        else:
            alt = center.copy()
            alt[0] = max(0.34, center[0] - (0.24 if center[0] > 0.75 else -0.18))
            pt, conf = yield from self.probe_panel(alt, head)
            if conf > score and conf > 0.46:
                center, score = pt, conf
        # Approach with the hand in front of its own shoulder.
        head = self.normal
        theta = np.clip(head + 0.4 * np.clip(d.offset, -0.28, 0.28), -0.66, 0.66)
        if jamb_pose is not None:
            door, face, count = jamb_pose
            if abs(face - theta) > 0.18 or np.linalg.norm(door - center) > 0.115:
                self.log.append(('threshold', self.steps, *door, face, count))
                theta = np.clip(face + 0.036, -1.19, 1.19)
                head = face
                center = door
        if getattr(d, 'paired', False):
            theta = np.clip(theta, -0.065, 0.065)
            if np.linalg.norm(center[:2] - d.target[:2]) > 0.082:
                center = d.target.copy()
            else:
                center = 0.65 * d.target + 0.35 * center
        retract = a.sweep[0] < 0.0
        x = 0.485 if retract else 0.442
        if retract and center[2] < 0.76 and abs(a.sweep[1]) > 0.087:
            x = 0.476
        if len(d.active) == 2:
            y = 0.0
        else:
            y = balance_SIDES[h] * np.clip(abs(d.rel[1]), 0.157, 0.202)
        goal = np.r_[x, y, center[2]]
        distance = center[:2] - balance_yawmat(theta)[:2, :2] @ goal[:2]
        if (
            retract
            and center[2] < 0.76
            and abs(a.sweep[1]) > 0.087
            and (theta > 0.22 or (theta > 0.0 and distance[1] < -0.194))
        ):
            self.stage = 'narrow'
            ready = self.b.q.copy()
            ready[servo_ARM] = action_symmetric([0.28, 0.091, 0.0, -0.455, 0.0, 0.0, 0.0])
            yield from self.joints(ready, 62)
        travelled = yield from self.walk_to(distance, theta, True)
        guess = goal.copy()
        guess[:2] = balance_yawmat(-travelled[2])[:2, :2] @ (center[:2] - travelled[:2])
        fine, lev = yield from self.probe_panel(guess, head - theta, True)
        if (
            a.level_motion > 0.79
            and a.sweep[0] < -0.1
            and len(d.active) == 2
            and lev > 1.23
            and not getattr(self, 'short_visible', False)
        ):
            if np.linalg.norm(fine - guess) < 0.263:
                if abs(fine[1]) > 0.048:
                    correction = np.r_[fine[0] - 0.478, fine[1]]
                    offset = yield from self.walk_to(correction, 0.0)
                    fine[:2] -= offset[:2]
                guess = fine
        elif lev > 0.72 and np.linalg.norm(fine - guess) < 0.135:
            if a.level_motion > 0.79:
                fine[1] = mix(guess[1], fine[1], 0.18)
            guess = fine
        if retract and guess[2] < 0.76 and abs(a.sweep[1]) > 0.087:
            guess += np.r_[0.001, 0.003, -0.004]
        guess[:2] = goal[:2] + np.minimum([0.044, 0.066], np.maximum([-0.062, -0.066], guess[:2] - goal[:2]))
        self.geometric = None
        return guess

    def unclasp(self, h, p, r, n=44, withdraw=(-0.075, 0.0, 0.08)):
        self.stage = 'release'
        yield from self.move_tool(h, p, r, n, np.zeros(7))
        yield from self.wait(16)
        yield from self.move_tool(h, p + np.asarray(withdraw), r, 53)

    def hook(
        self,
        h,
        p,
        U,
        init=0.23,
        insert=0.43,
        approach=0.04,
        pre=-0.017,
        depth=0.0,
        rise=0.004,
        slide=-0.004,
        lean=None,
        roll=0.0,
        yaw=0.0,
        tilt=0.0,
        reach=-0.085,
    ):
        # Offset the knuckles so the distal pads enter the gap behind the grip.
        side = balance_SIDES[h]
        R = balance_yawmat(yaw) @ elbow_basis(U, tilt) @ servo_exp(np.r_[roll, 0.0, 0.0])
        axis = -side * R[:, 1]
        away = -axis.copy()
        away[0] = 0.0
        away /= max(0.3, np.linalg.norm(away))
        z = p[2]
        if lean is None:
            lean = np.clip((1.0 - z) * 1.25, 0.06, 0.36)
        q = neutral_arm(h, self.d, init)
        q[12:15] = [-side * 0.16, 0.0, 0.13]
        point = p + depth * np.r_[1.0, 0.0, 0.0] + rise * away
        above = p + approach * away + [reach, 0.0, 0.0]
        yield from self.hand_pre(h, q, R, above, (lean, 0.0), 0.746)
        self.stage = 'lower'
        yield from self.move_tool(h, p + approach * away + [pre, 0.0, 0.0], R, 50, grip=servo_TUCKED[h] * init)
        yield from self.move_tool(h, point, R, 44, grip=servo_TUCKED[h] * insert)
        self.stage = 'enclose'
        point = point + slide * away
        if getattr(self, 'panel_shape', None) == 'rim' and p[2] < 0.76:
            steps, delay, thumb, curl, dz, across = getattr(
                self, 'latch_motion', (32, 2, 0.14, 0.8, 0.01, 0.008)
            )
            closed = servo_TUCKED[h].copy()
            closed[:3] *= thumb
            closed[3:] *= curl
            point = point + [0.0, across, dz]
            yield from self.move_tool(h, point, R, int(steps), grip=closed)
            yield from self.wait(int(delay))
        else:
            yield from self.move_tool(h, point, R, 43, grip=servo_TUCKED[h])
            yield from self.wait(16)
        return h, point, R

    def touch_bar(self, a, p):
        d = self.d
        h = d.active[0]
        U = d.hand[h].copy()
        if a.sweep[0] < -0.06:
            settings = {}
            side = balance_SIDES[h]
            if abs(a.sweep[1]) < 0.087:
                settings = dict(
                    init=0.38386,
                    insert=0.38742,
                    approach=0.06498,
                    pre=-0.01501,
                    depth=-0.02389,
                    rise=0.01069,
                    slide=0.00719,
                    roll=0.19151 * side,
                    yaw=-0.0759 * side,
                    tilt=-0.15407,
                )
            elif abs(U[2, 2]) > 0.75:
                settings = dict(
                    init=0.23605,
                    insert=0.3823,
                    approach=0.03641,
                    pre=-0.03631,
                    depth=-0.01694,
                    rise=-0.00303,
                    slide=-0.01599,
                    roll=-0.04129 * side,
                    yaw=0.21083 * side - np.clip(np.arctan2(U[1, 0], U[0, 0]), -0.2, 0.2),
                    tilt=0.09421,
                )
            elif p[2] < 0.76:
                settings = dict(
                    init=0.112907,
                    insert=0.219266,
                    approach=0.081489,
                    pre=0.003576,
                    depth=-0.002918,
                    rise=0.01865,
                    slide=0.000899,
                    roll=-0.336729,
                    yaw=0.2168,
                    tilt=0.172303,
                    reach=-0.116938,
                )
            if getattr(self, 'obscured_rim', False):
                settings.update(depth=-0.008, rise=0.017, slide=-0.006)
            if getattr(self, 'panel_shape', None) == 'rim' and p[2] < 0.76:
                settings.update(depth=-0.006, rise=0.0215)
            out = yield from self.hook(h, p, U, **settings)
            self.log.append(('closed', self.steps, *self.ob[servo_HAND[h]]))
            return out
        post = abs(U[2, 2]) > 0.75
        thin = abs(U[2, 2]) < 0.39
        if post:
            offset = [-0.098, -balance_SIDES[h] * 0.014, 0.0]
        elif thin:
            offset = [-0.058, 0.0, 0.086]
        else:
            offset = [-0.085, 0.0, 0.088]
        tilt = np.clip((1.0 - p[2]) * 1.3, 0.07, 0.38)
        yield from self.upper(h, p, U, lean=tilt, displace=offset)
        yield from self.grip(h, p, U)
        self.log.append(('closed', self.steps, *self.ob[servo_HAND[h]]))
        return h, p, U

    def slide(
        self,
        a,
        h,
        p,
        U,
        total=None,
        speed=122.0,
        tilt=0.068,
        ang=0.15,
        z=0.006,
        dx=0.0,
        dz=0.0,
        time=44.0,
        pitch=0.0,
        withdraw=0.109,
        retreat=-0.03,
    ):
        self.stage = 'pull'
        if total is None:
            total = np.clip(a.level_motion, 0.135, 0.292)
        dest = p + np.r_[-total, np.clip(a.sweep[1], -0.026, 0.026), z]
        R = elbow_basis(U, ang)
        yield from self.move_tool(h, dest, R, int(speed), tilt=[tilt, 0.0])
        yield from self.wait(23)
        self.stage = 'release'
        dest = dest + [dx, 0.0, dz]
        R = elbow_basis(R, pitch)
        yield from self.move_tool(h, dest, R, int(time), np.zeros(7))
        yield from self.wait(16)
        yield from self.move_tool(h, dest + [retreat, 0.0, withdraw], R, 53)

    def traverse(self, h, p0, U, curve, twist, n, tilt=None, waist=None, orient=0.097):
        b = self.b
        q = b.q.copy()
        w0 = q[12:15].copy()
        t0 = self.tilt.copy()
        for z in phase(n):
            if tilt is not None:
                self.tilt = mix(t0, np.array(tilt), z)
            if waist is not None:
                q[12:15] = mix(w0, np.array(waist), z)
            point = curve(z)
            R = twist(z) @ U
            q = b.aim(
                q,
                xyz(point),
                np.stack([R, R]),
                (h,),
                self.pad,
                self.alt,
                self.tilt,
                self.com,
                iters=3,
                orient=orient,
            )
            yield b.static(self.ob, q, self.alt, self.tilt, self.com, self.force, self.pad)
        return point, R

    def swing(
        self,
        a,
        h,
        p,
        U,
        rate=0.70,
        rmin=0.237,
        speed=124.0,
        leanout=0.018,
        twistout=0.28,
        angle2=None,
        zend=0.0,
        horiz=0.0,
        liftout=0.032,
        moveback=-0.06,
        span=None,
        stand_off=0.0,
        angle_start=0.0,
    ):
        self.stage = 'swing'
        # Resolve a tangent and a radius from the observed horizontal sweep.
        dx, dy = a.sweep[:2]
        s = np.sign(dy)
        angle = float(np.clip(2 * np.arctan2(abs(dy), max(0.08, -dx)), 1.08, 1.77))
        radius = np.clip((dx * dx + dy * dy) / (2 * max(0.08, abs(dy))), rmin, 0.41)
        if angle2 is not None:
            angle = angle2
        if span is not None:
            radius = span

        def arc(u):
            t = angle * u
            return (
                p
                + np.r_[
                    -radius * np.sin(t) + stand_off * (1 - np.cos(t)),
                    s * (radius * (1 - np.cos(t)) + stand_off * np.sin(t) + horiz * u),
                    zend * u,
                ]
            )

        def twist(u):
            return balance_yawmat(-s * angle * u * rate)

        dest, R = yield from self.traverse(
            h, p, U, arc, twist, int(speed), tilt=[leanout, 0.0], waist=[s * twistout, 0.0, 0.0]
        )
        yield from self.wait(18)
        yield from self.unclasp(h, dest, R, withdraw=(moveback, 0.0, liftout))

    def follow(self, h):
        # Approach the open edge from outside the swing. The back of the
        # hooked hand should clear the appliance when the door is ajar.
        x, y, z, aim, finish, speed, alpha, pitch, lean = getattr(
            self, 'sweep_motion', (0.431, -0.219, 0.526, 0.237, 0.152, 117, 1.19, 0.566, 0.346)
        )
        self.stage = 'free_edge'
        curl = servo_TUCKED[h] * 0.92
        R = balance_yawmat(alpha) @ Rotation.from_rotvec([0.0, pitch, 0.0]).as_matrix()
        high = [0.286, -0.284, 0.789]
        yield from self.move_tool(
            h, np.asarray(high), R, 72, grip=curl, tilt=[0.129, 0.0], waist=[0.034, 0.0, 0.108]
        )
        corner = np.array([x, y, z])
        yield from self.move_tool(h, corner, R, 76, tilt=[lean, 0.0], waist=[0.023, 0.0, 0.186])
        self.stage = 'sweep_panel'
        # Moving tangentially keeps the forearm in the open gap.
        def arc(u):
            return corner + np.r_[(aim - x) * u**1.53, (finish - y) * u, 0.024 * u]

        def twist(u):
            return balance_yawmat(0.317 * u)

        tip, S = yield from self.traverse(
            h, corner, R, arc, twist, int(speed), tilt=[0.192, 0.0], waist=[0.128, 0.0, 0.154]
        )
        yield from self.wait(41)
        yield from self.move_tool(h, tip + [0.054, -0.185, 0.152], S, 62, tilt=[0.13, 0.0])
        yield from self.wait(84, True)

    def direct(self, a, h, p, U):
        if a.sweep[0] > 0.36 and a.level_motion < 0.79:
            enter = gate_enter
            yield from enter(self, a, h, p, U)
            return
        self.stage = 'push'
        yield from self.move_tool(h, p + [0.078, 0.0, -0.028], U, 40, tilt=[0.24, 0.0])
        s = -balance_SIDES[h]
        yield from self.loaded(
            (h,), a.sweep[:2] * [0.94, 1.41], a.base[2], stiffness=0.30, sway=0.90, step=0.09
        )
        point, R = self.b.tools(self.pad)
        yield from self.unclasp(h, point[h].copy(), R[h].copy(), withdraw=(-0.103, 0.0, 0.074))
        self.stage = 'withdraw'
        narrow = action_folded()
        narrow[servo_ARM] = action_symmetric([0.25, 0.098, 0.0, -0.645, 0.0, 0.0, 0.0])
        yield from self.joints(narrow, 95, tilt=[0.026, 0.0])
        # Continue pressing the middle of the leaf with the other forearm.
        h = 1 - h
        self.stage = 'push'
        guard = np.r_[0.488, 0.318 * s, 0.972]
        orient = balance_yawmat(0.26 * s)
        yield from self.move_tool(h, guard, orient, 101, tilt=[0.095, 0.0])
        yield from self.wait(10)
        yield from self.loaded((h,), [0.36, 0.024 * s], stiffness=0.21, step=0.084, sway=0.98)
        yield from self.move_tool(h, np.r_[0.38, 0.128 * s, 0.94], np.eye(3), 64)
        yield from self.joints(narrow, 69, tilt=[0.0, 0.0])
        self.stage = 'cross'
        yield from self.walk_to([0.32, 0.0], 0.0)
        yield from self.wait(95)

    def horizontal(self, a):
        p = yield from self.approach_panel(a)
        self.panel = p.copy()
        if a.level_motion > 0.79 and a.level_fraction > 0.655:
            yield from self.push_mobile(a, p)
            return
        h, p, r = yield from self.touch_bar(a, p)
        if a.sweep[0] > 0.0:
            yield from self.direct(a, h, p, r)
        elif abs(a.sweep[1]) < 0.087:
            yield from self.slide(
                a,
                h,
                p,
                r,
                total=0.24375,
                speed=131,
                tilt=0.11638,
                ang=-0.06523,
                z=-0.01063,
                dx=-0.0419,
                dz=0.08959,
                time=41,
                pitch=0.02304,
                withdraw=0.06139,
                retreat=-0.04781,
            )
        else:
            if abs(self.d.hand[h, 2, 2]) < 0.75 and p[2] < 0.76:
                # The handle can slip rapidly once the wrist reaches its limit.
                # Stop short, with the wrist still following the hinge tangent.
                yield from self.swing(
                    a,
                    h,
                    p,
                    r,
                    span=0.398,
                    leanout=0.211,
                    twistout=0.08,
                    liftout=0.129102,
                    moveback=-0.04056,
                    speed=43,
                    rate=0.81,
                    zend=-0.005,
                    horiz=0.009,
                    stand_off=0.012673,
                    angle2=0.849,
                )
                yield from self.follow(h)
            elif a.net[0] < -0.57 and not getattr(self, 'long_swing', True):
                yield from self.swing(
                    a,
                    h,
                    p,
                    r,
                    rate=1.158302,
                    span=0.492982,
                    speed=36.767554,
                    leanout=0.137003,
                    twistout=0.286468,
                    angle2=2.019181,
                    zend=0.135996,
                    horiz=0.17851,
                    liftout=-0.02067,
                    moveback=-0.14825,
                    stand_off=0.079037,
                )
            elif a.net[0] < -0.57:
                yield from self.swing(
                    a,
                    h,
                    p,
                    r,
                    span=1.013352,
                    stand_off=0.072662,
                    angle2=1.515692,
                    rate=0.112953,
                    speed=37.757195,
                    leanout=-0.032663,
                    twistout=0.286994,
                    zend=-0.080074,
                    horiz=0.2529,
                    liftout=0.015028,
                    moveback=0.05542,
                )
            else:
                yield from self.swing(
                    a,
                    h,
                    p,
                    r,
                    span=0.493301,
                    stand_off=0.095904,
                    angle2=2.136866,
                    rate=1.010963,
                    speed=35.224063,
                    leanout=0.137409,
                    twistout=0.191633,
                    zend=-0.028028,
                    horiz=0.177716,
                    moveback=0.022891,
                    liftout=0.106523,
                )


# Clear the source support before sweeping a wide load around a corner.
def curve_step(vec, turn, side=0.074, forward=0.143):
    x, y = vec
    angles = np.linspace(0.0, turn, 14)
    c, s = np.cos(angles), np.sin(angles)
    n = max(0.1, np.max(abs(c * x + s * y)) / forward, np.max(abs(-s * x + c * y)) / side)
    return float(np.clip(max(abs(x), abs(y) / 0.8) / n, 0.024, 0.185))


def routing_sidestep(goal, turn, back):
    # Translate in the final heading. A swinging load otherwise sweeps across
    # the receiver on its way to the end of a long sideways walk.
    first = min(0.265, max(0.13, -0.53 * back))
    r = np.clip(turn, -0.34, 0.34)
    if turn * goal[1] < 0.0:
        r *= 0.0
    yield np.r_[-first, 0.0, r]
    if abs(turn - r) > 0.41:
        yield np.r_[-first, 0.0, turn]
    yield np.r_[goal, turn]


def routing_route(goal, turn, back, wide):
    """All positions are relative to the feet at pickup."""
    x, y = goal
    distance = np.linalg.norm(goal)
    if distance < 0.61 and abs(turn) < 0.94:
        yield np.r_[x, y, turn]
        return
    # Width of a swept arm/box; leave a shelf before a major turn.
    reserve = np.clip(-back * 0.83, 0.208, 0.364) if wide else np.clip(-back * 0.7, 0.105, 0.302)
    if abs(turn) > 1.7:
        reserve = max(reserve, 0.298 if wide else 0.19)
    if abs(y) < 0.46 and x < -0.32 and abs(turn) < 0.83:
        yield np.r_[x, y, turn]
        return
    r = np.clip(turn, -0.50, 0.50)
    if turn * y < -0.07 and abs(turn) < 2.3:
        r *= 0.10
    if x > -0.15 and abs(y) > 0.26 and back > -0.14 and abs(turn) < 0.74 and not wide:
        yield np.r_[np.clip(x * 0.30, -0.09, 0.0), y * 0.68, r * 0.55]
        yield np.r_[x, y, turn]
        return
    if abs(turn) > 1.65 or abs(y) > 0.53 or back < -0.275:
        yield np.r_[-reserve, 0.0, r]
        x2 = x + reserve
        bearing = np.arctan2(y, x2)
        if abs(turn) > 1.7 and np.hypot(x2, y) > 0.42:
            bearing += 2 * np.pi * np.rint((turn - bearing) / (2 * np.pi))
            heading = np.clip(bearing, -3.1, 3.1)
            heading = np.clip(0.78 * heading + 0.22 * turn, min(turn, 0.0) - 0.70, max(turn, 0.0) + 0.70)
            if abs(heading - r) > 0.44:
                # Rotate while making progress, but leave room for the elbows.
                frac = np.clip(0.29 / np.hypot(x2, y), 0.08, 0.63)
                yield np.r_[-reserve + frac * x2, frac * y, heading]
        elif abs(y) > 1.1 and abs(turn) < 1.75:
            heading = np.clip(bearing, -1.44, 1.44)
            frac = 0.31
            u = -reserve + min(0.142, frac * x2)
            yield np.r_[u, frac * y, heading]
    yield np.r_[x, y, turn]


# Estimate nearby support surfaces from egocentric exposures before loading the arms.
def survey_survey(g, goal, angle=0.273, spread=0.043):
    p = np.asarray(goal)
    direction = np.arctan2(p[1], p[0])
    yaw = np.clip(direction, -2.23, 2.23)
    q = g.b.q.copy()
    pitch = np.deg2rad(g.d.pitch)
    dist = max(0.28, np.linalg.norm(p[:2]))
    desired = np.arctan2(1.18 - p[2], dist)
    angle = min(angle, 0.41 * dist)
    shots = []
    g.stage = 'survey'
    first = q.copy()
    for sign in (-1, 1):
        t = q.copy()
        roll = sign * angle
        dyaw = 0.26 * roll / max(0.72, dist)
        tilt = (desired - pitch) * 1.16 + sign * spread
        t[12:15] = [yaw + dyaw, roll, np.clip(tilt, -0.435, 0.26)]
        n = int(np.clip(80 * np.max(abs(first[12:15] - t[12:15])), 61, 161))
        yield from g.joints(t, n)
        yield from g.wait(20, True)
        shots.append(stereo_expose(g.b, g.ob, g.image, g.d.pitch))
        first = t
    n = int(np.clip(80 * np.max(abs(first[12:15] - q[12:15])), 61, 161))
    for out in g.joints(q, n):
        yield out
        pitched = abs(g.ob[43]) > 0.06
        if abs(first[12]) < (1.18 if pitched else 1.89) or abs(g.b.q[12]) < (0.84 if pitched else 1.32):
            continue
        # If a wrist is pinned against a shelf, unwind the push before
        # bringing the torso round. Otherwise keep the original smooth path.
        h = 0 if first[12] < 0.0 else 1
        idx = 15 + h * 7
        err = np.max(abs(g.ob[idx : idx + 7] - g.b.q[idx : idx + 7]))
        if err < (0.095 if pitched else 0.138) or abs(q[idx + 3] - 1.15) > 0.1:
            continue
        g.log.append(('unpin', g.steps, h, err, g.b.q[12]))
        t = g.b.q.copy()
        t[12] += 0.115 * np.sign(t[12])
        t[idx + 1] = 0.058 * balance_SIDES[h]
        t[idx] = 0.327
        yield from g.joints(t, 24)
        t[12:15] = q[12:15]
        yield from g.joints(t, n)
        yield from g.joints(q, 23)
        break
    yield from g.wait(18)
    if getattr(g, 'dining_views', None) is not None:
        g.dining_views.extend(shots)
    return shots


def destination_cloud(shots, target):
    # Seek surfaces up to a metre off the first estimate.
    pair = stereo_points(*shots, target, extent=np.clip(0.64 * np.linalg.norm(target[:2]), 0.44, 1.4))
    return pair


def survey_basis(angle):
    s, c = np.sin(angle), np.cos(angle)
    return np.array([[c, -s], [s, c]])


def frontiers(q, proposed, yaw, z, broad=True):
    # A receiving surface usually starts with a roughly horizontal edge
    # whose near side is clear and whose far side provides some support.
    h = q[:, 2]
    rad = np.linalg.norm(q[:, :2], axis=1)
    diff = np.linalg.norm(q[:, :2] - proposed[:2], axis=1)
    near = (
        (abs(h - z) < (0.196 if broad else 0.156))
        & (rad > max(0.37, np.linalg.norm(proposed[:2]) * 0.31))
        & (diff < 1.6)
    )
    pts = q[near]
    mask = pts[:, 3] > 1.24
    if mask.sum() < 42:
        return []
    if len(pts) > 28000:
        pts = pts[:: len(pts) // 23500 + 1]
        mask = pts[:, 3] > 1.24
    # Score line segments in a range of view-relative orientations.
    rays = np.arctan2(proposed[1], proposed[0])
    dif = np.arctan2(np.sin(yaw - rays), np.cos(yaw - rays))
    bias = rays + 0.53 * np.clip(dif, -1.1, 1.1)
    angles = bias + np.arange(-27, 28) * 0.038
    candidates = []
    for a in angles:
        R = survey_basis(a)
        coord = pts[:, :2] @ R
        gx, gy = proposed[:2] @ R
        x, y = coord.T
        u = np.rint((x - gx) * 22.0).astype('i') + 34
        v = np.rint((y - gy) * 19.0).astype('i') + 32
        filter0 = mask & (u > 0) & (u < 47) & (v > 0) & (v < 64)
        if filter0.sum() < 32:
            continue
        freq = np.bincount(64 * u[filter0] + v[filter0], minlength=48 * 64).reshape(48, 64)
        mass = freq[:-1] + freq[1:]
        spread = np.minimum(1.0, mass / 5.0)
        score = (spread * np.exp(-0.5 * (np.arange(64) - 32.0) ** 2 / 18.0**2)).sum(1)
        for j in np.argsort(-score)[:3]:
            if score[j] < 2.8:
                continue
            edge = mask & ((u == j) | (u == j + 1))
            lip = np.median(x[edge])
            if lip < 0.297:
                continue
            lo, hi = np.percentile(y[edge], [2, 98])
            length = hi - lo
            if not 0.184 < length < 2.92:
                continue
            height = np.percentile(pts[edge, 2], 75)
            if abs(height - z) > 0.181:
                continue
            th = np.clip(0.39 * length, 0.082, 0.23)
            crossing = np.clip(gy, lo + th, hi - th)
            along = (y > lo + 0.018) & (y < hi - 0.018) & (abs(pts[:, 2] - height) < 0.087)
            front = np.count_nonzero(along & (x > lip - 0.275) & (x < lip - 0.067))
            back = np.count_nonzero(along & (x > lip + 0.067) & (x < lip + 0.36))
            clear = (back - front) / (back + front + 86.0)
            distance = np.hypot(lip + 0.22 - gx, crossing - gy)
            quality = 0.057 * min(score[j], 24.0) + 0.18 * clear
            quality += 0.058 * min(1.0, length / 0.65)
            quality -= 0.37 * distance + 0.44 * abs(a - bias) + 0.8 * abs(height - z)
            candidates.append((quality, lip, crossing, height, a, lo, hi, score[j], clear))
    return sorted(candidates, reverse=True)


def expected_floor(d, p):
    wide = len(d.active) > 1
    if wide:
        dz = 0.141
        if hasattr(d, 'form') and d.form[0] > 0.0:
            dz = np.clip(d.rel[2] - d.form[2], 0.074, 0.19)
    else:
        dz = 0.096 if abs(d.hand[d.active[0], 2, 2]) > 0.74 else 0.058
    return float(np.clip(p[2] - dz, 0.457, 1.14))


def transform(edge, step):
    if edge is None:
        return None
    s, x, y, z, a, lo, hi, w, c = edge
    dx, dy = step[:2] @ survey_basis(a)
    return s, x - dx, y - dy, z, a - step[2], lo - dy, hi - dy, w, c


def consistent(g, goal, turn, two, edge):
    # Plan how far the feet may come forward and how far the wrists need to reach.
    # The top of the object and the rim of the receiving tray are not the same.
    s, x, y, z, a, lo, hi, w, c = edge
    delta = np.arctan2(np.sin(a - turn), np.cos(a - turn))
    B = survey_basis(a)
    lateral = B.T @ goal[:2]
    broad = getattr(g, 'swept', False) and s > 0.57
    parallel = g.d.target[2] < 0.47 and not two and abs(y) > 1.12
    if (
        s < 0.29
        or abs(delta) > (1.75 if broad else 1.27)
        or x < (-0.455 if parallel else 0.28)
        or (two and hi - lo < 0.306)
    ):
        return None
    dist = np.linalg.norm(lateral - [x + 0.205, y])
    if dist > max(0.78, (1.43 if broad else 0.62) * np.linalg.norm(goal[:2])):
        return None
    # Bias toward the middle of a finite ledge with little lateral clearance.
    width = hi - lo
    cent = 0.5 * (lo + hi)
    y += np.clip((cent - y) * np.clip((1.52 - width) / 0.47, 0.18, 0.87), -0.29, 0.29)
    if broad:
        y = 0.16 * y + 0.84 * cent
    low = g.d.target[2] < 0.47
    high = expected_floor(g.d, goal)
    dz = np.clip(goal[2] - high, 0.037, 0.184)
    if two:
        offset = 0.218
        reach = 0.434
        along = 0.0
        zed = z + dz + 0.006
    else:
        side = balance_SIDES[g.d.active[0]]
        along = 0.183 * side
        span = np.clip(0.36 * width, 0.12, 0.269)
        offset = span
        reach = 0.484
        zed = z + dz + 0.015
        if width < 0.56:
            # Holding a small article above an opening.
            offset = np.clip(0.48 * width, 0.119, 0.204)
            zed = z + np.clip(dz, 0.057, 0.104)
    if low:
        offset = np.clip(0.426 * width, 0.14, 0.226)
        reach = 0.424 if two else 0.488
        zed = z + (g.d.target[2] if not two else np.clip(goal[2] - z, 0.14, 0.329)) + 0.014
    elif not two:
        reach = 0.52
        if width > 0.54:
            offset = min(offset, 0.175)
    angle = turn + delta
    final = np.r_[B @ np.r_[x + offset, y], np.clip(zed, goal[2] - 0.12, goal[2] + 0.124)]
    foot = B @ np.r_[x + offset - reach, y - along]
    if not two and not low and foot[0] > 0.032 and abs(foot[1]) > 0.23 and abs(angle) > 0.76:
        # Worktops often meet at right angles. Remain on the aisle side of
        # the source when turning towards the receiving surface.
        angles = angle + np.linspace(-1.16, 1.16, 117)
        cs, sn = np.cos(angles), np.sin(angles)
        xy = final[:2] - np.stack([0.525 * cs - along * sn, 0.525 * sn + along * cs], 1)
        penalty = 10.0 * np.maximum(xy[:, 0] + 0.064, 0.0) + np.abs(angles - angle)
        j = np.argmin(penalty)
        foot, angle = xy[j], angles[j]
    return final, foot, angle


def plan_ahead(g, d, a):
    place_offset = delivery_place_offset
    g.ledge = None
    panorama, support_level = lookround_panorama, lookround_support_level
    g.swept = False
    g.receiver = None
    low = d.target[2] < 0.47
    if a.move < (0.596 if low else 0.81) or (not low and a.net[2] > 0.374) or g.steps > 4680:
        return
    two = len(d.active) == 2
    if not two and len(d.effects) == 1:
        padded = digits_padded
        # This grip uses a new view of the tabletop after the turn. A
        # full waist pan here sweeps the lower arm against the bed frame.
        if padded(d, d.active[0]):
            return
    estimate, heading, q = g.look()
    # Combine the noisy first view with the translation prior.
    turn = heading + np.clip(d.offset, -0.5, 0.5)
    p = 0.5 * (estimate + d.target) if q > 0.27 else d.target.copy()
    final, foot, angle = place_offset(a, p, two, d.offset)
    final = p + balance_yawmat(turn) @ (final - p)
    angle += turn
    if np.linalg.norm(final[:2]) < 0.676:
        return
    prior = final.copy()
    if low:
        prior[2] = support_level(d, final) + 0.09
    axis_style = spans_axis_style
    dining = not two and not low and axis_style(d, d.active[0]) == 2 and final[0] < -0.61
    g.dining_views = [] if dining else None
    shots = yield from survey_survey(g, prior)
    if low and two and g.packaged:
        g.grocery_views = shots
    cloud = destination_cloud(shots, prior)
    if two and getattr(g, 'destination', ''):
        landing = warehouse_landing
        g.loading_views = list(shots)
        dock = landing(g.destination, shots, cloud, prior)
        if dock is not None:
            g.log.append(('station', g.steps, *dock))
        if dock is None or dock[4] < 0.642 or (g.destination == 'pallet' and dock[4] < 0.995):
            for shift in [-0.521, 0.587]:
                p1 = balance_yawmat(shift) @ prior
                views = yield from survey_survey(g, p1)
                g.loading_views.extend(views)
                option = landing(g.destination, views, destination_cloud(views, p1), prior)
                if option is not None and (dock is None or option[4] > dock[4]):
                    dock = option
                    g.log.append(('station', g.steps, *dock))
                if dock is not None and dock[4] > 0.64:
                    break
        g.room = dock
        if dock is not None:
            yield from g.wait(12, True)
            return
    if (
        not two
        and not low
        and a.released
        and abs(a.net[1]) > 0.58
        and d.hand[d.active[0], 2, 2] > 0.75
        and a.net[2] < 0.16
    ):
        receiver = receiving_receiver
        rim = receiver(shots, cloud, prior, a.destination, support_level(d, final))
        if rim is not None and rim[5] > 0.55 and rim[6] < 2.0:
            g.receiver = rim
            g.log.append(('receiver', g.steps, *rim))
    choices = frontiers(cloud, final, angle, support_level(d, final), two)
    edge = choices[0] if choices else None
    if not low and np.linalg.norm(final[:2]) > 1.19 and (edge is None or edge[0] < 0.39) and g.steps < 2400:
        other = yield from panorama(g, final, angle, edge, cloud)
        g.swept = other is not edge
        edge = other
    if dining:
        err = (
            np.pi
            if edge is None
            else abs(np.arctan2(np.sin(edge[4] - heading - np.pi), np.cos(edge[4] - heading - np.pi)))
        )
        if err > 0.42:
            opposite_table = landedge_opposite_table
            line = opposite_table(g.dining_views, heading, 0.757)
            if line is not None:
                edge = line
                g.swept = True
                g.log.append(('table_line', g.steps, *line))
        g.dining_views = None
    if edge is not None:
        g.log.append(('ledge', g.steps, *edge))
        if edge[0] > 0.26:
            g.ledge = edge
    yield from g.wait(12, True)


# Move a load to an adjacent support without stepping into its edge.
ACROSS = (
    0.061534,
    -0.0323,
    -0.040553,
    -0.132660,
    0.104548,
    -0.362876,
    -0.252669,
    -0.016585,
    -0.053301,
    0.047884,
    -0.24013,
    0.096751,
)


OVER = (
    0.103067,
    -0.059276,
    0.070774,
    -0.368818,
    0.064058,
    -0.754204,
    -0.330584,
    -0.106999,
    -0.006828,
    0.105395,
    -0.51091,
    0.33832,
)
TURN = (
    0.009938,
    -0.085099,
    -0.002123,
    0.116043,
    -0.404661,
    -0.548953,
    0.413695,
    -0.220433,
    0.046129,
    -0.012481,
    0.914584,
    -0.306573,
)


def nearby(g, h, p, U, a, turn_object=False, params=None):
    # The geometric targets are relative to the actual pick.
    u = -balance_SIDES[h]
    if getattr(g, 'packaged', False) and not turn_object:
        rail = getattr(g, 'box_rail', None)
        if rail is None:
            pos = p[:2] + a.net[:2]
            axis = np.r_[1.0, 0.0]
        else:
            pos, axis = rail
        p0, Q = g.b.tools(g.pad)
        scheme = (0.012, 0.117, 1.24, 0.265, -0.72, -0.87, 0.14, 79, 0.051)
        if 0.043 < getattr(g, 'pack_direction', 0.0) < 0.87:
            # An outside grasp calls for the opposite wrist rotation to
            # present the narrow edge above the gap between handle and lip.
            scheme = (0.152, 0.071, 1.27, 0.197, -0.39, 0.61, 0.216, 83, 0.083)
        if getattr(g, 'rail_refined', False) and abs(getattr(g, 'pack_direction', 0.0)) <= 0.043:
            scheme = (-0.103, 0.091, 1.29, 0.265, -0.889, -0.948, 0.165, 90, 0.085)
        dx, dy, z, side, swivel, wrist, lean, t, elbow = getattr(g, 'side_load', scheme)
        r = Q[h].copy()
        s = p0[h].copy()
        g.stage = 'carry'
        yield from g.move_tool(h, s + [-0.054, 0.0, 0.082], r, 41)
        slide = min(side, max(0.0, -pos[1] - 0.423))
        if slide > 0.04:
            yield from g.loaded(
                (h,),
                [0.0, -slide],
                0.0,
                step=0.086,
                stiffness=0.96,
                sway=0.75,
                mass=0.16,
                pause=14,
                swing=28,
                transfer=19,
                height=0.033,
                T=0.302,
                maxturn=0.244,
                init=24,
                end=28,
                ramp=20,
            )
        tgt = pos + np.r_[dx, dy + slide]
        tgt = np.clip(tgt, [0.321, -0.59], [0.521, -0.217])
        high = np.r_[tgt, z]
        r = balance_yawmat(wrist) @ r
        g.log.append(('over_rail', g.steps, *high, slide))
        yield from g.move_tool(h, high, r, int(t), waist=[swivel, 0.0, elbow], tilt=[lean, 0.0])
        g.stage = 'release'
        yield from g.move_tool(h, high + [0.0, 0.0, -0.036], r, 36, grip=np.zeros(7))
        yield from g.wait(25)
        yield from g.move_tool(h, high + [-0.15, 0.0, 0.046], r, 74)
        g.stage = 'inspect'
        yield from g.wait(92, True)
        return
    if params is None:
        raised_rail = digits_raised_rail
        params = TURN if turn_object else (OVER if raised_rail(g.d, h) else ACROSS)
    dx, dy, dz, da, db, dc, yaw, lean, up, dist, pre, tip = params
    hand = g.b.tools(g.pad)[0][h].copy()
    g.stage = 'carry'
    if turn_object:
        # Rotate the long horizontal axis to vertical, keep the base over the worktop.
        wrist = servo_exp(np.r_[u * (1.49 + da), db, u * dc]) @ U
        pose = [-u * 0.11 + yaw, 0.0, 0.13]
        mount = np.r_[0.175 + lean, 0.0]
        end = p + np.r_[dx - 0.012, u * (dy - 0.015), 0.054 + dz]
        high = end + [dist, 0.0, 0.121 + up]
        above = hand + [0.009, 0.0, 0.022]
        yield from g.move_tool(h, above, servo_exp(np.r_[u * (0.50 + pre), 0.0, tip]) @ U, 36, tilt=mount)
        yield from g.move_tool(h, high, wrist, 57, waist=pose, tilt=mount)
    else:
        # The active hand stays high while swinging across a lip.
        rel = a.net.copy()
        if np.sign(rel[1]) == -u:
            rel[:2] = balance_yawmat(-g.pick_turn)[:2, :2] @ rel[:2]
        goal = p + rel
        end = np.r_[
            np.clip(goal[0], 0.29, 0.42) + dx,
            np.clip(goal[1], -0.58, 0.58) + u * dy,
            min(1.25, max(p[2] + 0.187, goal[2])) + dz,
        ]
        pose = [-u * (0.68 + yaw), 0.0, 0.086]
        mount = np.r_[0.13 + lean, 0.0]
        wrist = servo_exp(np.r_[u * da, db, u * (dc - 0.23)]) @ U
        above = hand + [dist, 0.0, up]
        yield from g.move_tool(h, above, servo_exp(np.r_[pre, tip, 0.0]) @ U, 23, tilt=[0.10, 0.0])
        high = end.copy()
        high[2] = np.clip(end[2] + 0.049, above[2], 1.29)
        yield from g.move_tool(h, high, wrist, 71, waist=pose, tilt=mount)
    g.stage = 'deliver'
    yield from g.move_tool(h, end, wrist, 58 if turn_object else 30)
    yield from g.wait(7)
    yield from g.unclasp(h, end, wrist, 43, (-0.06, 0.0, 0.106))
    g.last_center = end
    g.stage = 'inspect'
    yield from g.wait(66)


# Hand poses for an object supported by both arms.
def brace_alignment(phi, knuckle=1.0, thumb=1.0, splay=0.0, roll=0.0, pitch=0.0, wrist=0.0, fingers=None):
    closure = np.array(
        [
            splay,
            0.7 * thumb,
            0.7 * thumb,
            -knuckle,
            -min(1.5, knuckle * 1.65),
            -knuckle,
            -min(1.5, knuckle * 1.65),
        ]
    )
    if fingers is not None:
        closure = np.asarray(fingers, float)
    U = balance_yawmat(phi)
    R = (
        U
        @ Rotation.from_euler(
            'ZYX', np.stack([wrist * balance_SIDES, np.full(2, pitch), roll * balance_SIDES], 1)
        ).as_matrix()
    )
    return balance_SIDES[:, None] * closure, R


def cradle(
    g,
    center,
    phi,
    half,
    height=0.20,
    dx=0.029,
    dz=0.0,
    inset=0.0275,
    press=19.745,
    toward=-0.015,
    lean=0.12,
    **angles,
):
    b = g.b
    active = (0, 1)
    g.pad = servo_PAD
    q = action_folded()
    q[servo_ARM] = action_symmetric([-0.33, 0.42, -0.13, 0.26, -0.1, 0.0, 0.13])
    q[14] = 0.26
    closure, R = brace_alignment(phi, **angles)
    q[servo_HAND] = closure
    yield from g.compact_start(active, q)
    g.stage = 'reach'
    Y = balance_yawmat(phi)
    spread = half + 0.092
    tilt = (lean, 0.0)
    initial = b.q.copy()
    p = center + Y @ [dx, 0.0, dz]
    desired = action_lateral(p, spread, phi)
    q = b.aim(q, desired, R, active=active, tilt=tilt, iters=20)
    b.q[:] = initial
    yield from g.joints(q, 111, tilt=tilt)
    g.stage = 'grip'
    grasp = action_lateral(p, half - inset, phi)
    force = -balance_SIDES[:, None] * press * Y[:, 1]
    yield from g.reach(grasp, R, 63, active, force=force)
    yield from g.wait(20)
    g.stage = 'lift'
    lifted = grasp + [toward, 0.0, height]
    yield from g.reach(lifted, R, 83, active)
    g.stage = 'hold'
    yield from g.wait(85)
    return p, lifted, R, half - inset


# Reach low targets from double support and return upright around a common point.
def down_pair(
    g,
    anchor,
    angle,
    half,
    alt=0.536,
    tilt=0.826,
    waist=0.185,
    press=15.0,
    inset=0.019,
    dx=0.0,
    up=0.0,
    draw=0.032,
    upper=0.956,
    pitch=0.46,
    roll=0.005,
    crush=0.0,
    pre=0.074,
    trim=0.009,
    extract=0.0,
    az=0.016,
    standoff=0.0,
    elbow=0.0,
    fingers=None,
    bank=0.0,
    carry_pitch=0.0,
    change=1.0,
    extend=None,
    pad=0.05,
    arc=0.055,
    opening=0.0,
    canted=0.0,
    early=0.0,
    retreat=0.0,
    stride=0.093,
    sway=0.11,
    drop=0.0,
    trimback=0.0,
):
    b = g.b
    active = (0, 1)
    g.pad = (
        servo_PAD
        if extend is None
        else np.column_stack([np.full(2, extend), -balance_SIDES * pad, np.zeros(2)])
    )
    q = action_folded()
    q[servo_ARM] = g.d.pose[3:17].reshape(2, 7)
    q[14] = waist
    q[servo_HAND], R = brace_alignment(angle, roll=roll, pitch=pitch, fingers=fingers, wrist=opening)
    yield from g.wait(12)
    g.stage = 'crouch'
    low = anchor + balance_yawmat(angle) @ [dx, 0.0, up]
    wide = action_lateral(low + [0.0, 0.0, arc], half + pre, angle)
    lean = [tilt, 0.0]
    initial = b.q.copy()
    hover = wide.copy()
    hover[:, 0] = 0.124
    hover[:, 1] = balance_SIDES * np.clip(abs(wide[0, 1]), 0.174, 0.212)
    hover[:, 2] = np.clip(wide[:, 2], 0.393, 0.466)
    if extend is not None:
        hover[:, 0] = 0.209
        hover[:, 2] = 0.359
        aim = b.aim(q, hover, R, active, pad=g.pad, tilt=lean, alt=alt, iters=35)
    else:
        aim = b.aim(q, hover, R, active, tilt=lean, alt=alt, iters=35)
    b.q[:] = initial
    yield from g.joints(aim, 145, tilt=lean, alt=alt)
    yield from g.reach(wide, R, 77, active)
    yield from g.reach(wide - [0.0, 0.0, arc], R, 46, active)
    g.stage = 'grip'
    narrow = max(0.021, half - inset)
    grip = action_lateral(low, narrow, angle)
    force = -balance_SIDES[:, None] * press * balance_yawmat(angle)[:, 1]
    yield from g.reach(grip, R, 62, active, force=force)
    yield from g.wait(14)
    g.stage = 'lift'
    com = servo_STAND[3] - [trim, 0.0]
    if extract > 0.01:
        yield from g.reach(action_lateral(low + [0.0, 0.0, az], narrow, angle), R, 26, active, com=com)
        low = low + [-extract, 0.0, az + 0.024]
        yield from g.reach(action_lateral(low, narrow, angle), R, 76, active, com=com)
    if retreat:
        # Back up before straightening the elbows. The upper lip blocks
        # the box if we try to raise it while we are still facing the bay.
        g.stage = 'unload_ledge'
        yield from g.reach(action_lateral(low + [0.0, 0.0, drop], narrow, angle), R, 30, active, com=com)
        low = low + [0.0, 0.0, drop]
        yield from g.loaded(
            active,
            (-retreat, 0.0),
            step=stride,
            sway=sway,
            swing=26,
            transfer=17,
            init=18,
            end=26,
            ramp=20,
            pause=11,
            height=0.026,
            T=0.252,
            mass=trimback,
        )
        g.shelf_step = retreat
    lift = low + np.array([-draw, 0.0, 0.116])
    yield from g.reach(action_lateral(lift, narrow, angle), R, 58, active, com=com)
    final = lift.copy()
    final[2] = upper
    final[0] = np.clip(anchor[0] + dx - draw, 0.287, 0.394)
    if standoff > 0.0:
        final[0] = standoff
    u = (
        np.stack([balance_yawmat(angle)] * 2)
        if not (bank or carry_pitch)
        else brace_alignment(angle, roll=bank, pitch=carry_pitch)[1]
    )
    if canted:
        u = brace_alignment(angle, roll=bank, pitch=carry_pitch, wrist=canted)[1]
        g.carry_R = u
    g.stage = 'stand'
    if early:
        # Turn wrists together partway as the load clears the edge.
        mark = lift.copy()
        mark[0] = max(lift[0], 0.28)
        mark[2] = min(0.612, mark[2] + 0.125)
        yield from g.reach(
            action_lateral(mark, narrow, angle),
            action_blend(R, u, early),
            72,
            active,
            tilt=[0.579, 0.0],
            alt=0.594,
        )
    if elbow > 0.0:
        mid = lift.copy()
        mid[2] = 0.725
        mid[0] = elbow
        yield from g.reach(
            action_lateral(mid, narrow, angle),
            R,
            81,
            active,
            alt=0.652,
            tilt=[0.424, 0.0],
            waist=[0.0, 0.0, 0.11],
        )
    yield from g.reach(
        action_lateral(final, narrow - crush, angle),
        u,
        148 if elbow == 0.0 else 97,
        active,
        alt=0.746,
        tilt=[0.104, 0.0],
        waist=[0.0, 0.0, 0.14],
        force=None if change == 1.0 else change * force,
    )
    g.stage = 'hold'
    yield from g.wait(57)
    return final, narrow - crush


def down_single(
    g,
    h,
    p,
    R,
    alt=0.584,
    lean=0.698,
    waist=0.214,
    dx=0.0,
    dz=0.0,
    offset=0.0,
    open0=0.0,
    draw=0.033,
    spin=0.0,
    tilt=0.0,
):
    R = balance_yawmat(spin) @ R @ servo_exp(np.array([0.0, tilt, 0.0]))
    p = p + np.r_[dx, offset, dz]
    yield from g.upper(
        h, p, R, opened=open0, rise=0.117, alt=alt, lean=lean, waist=[-0.12 * balance_SIDES[h], 0.0, waist]
    )
    yield from g.grip(h, p, R)
    g.stage = 'lift'
    mid = p + [-draw, 0.0, 0.14]
    yield from g.move_tool(h, mid, R, 55)
    g.stage = 'stand'
    high = mid.copy()
    high[0] = np.clip(high[0], 0.308, 0.429)
    high[2] = 1.088
    yield from g.move_tool(
        h, high, R, 136, alt=0.746, tilt=[0.093, 0.0], waist=[-0.08 * balance_SIDES[h], 0.0, 0.14]
    )
    g.stage = 'hold'
    yield from g.wait(60)
    return p, R


# Look on the floor after an unexpected loss of bilateral resistance.
def contrast(rgb):
    x = rgb.astype('f')
    hue = (x.max(2) - x.min(2)) / (x.max(2) + 0.1)
    return (0.48 * cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) + 132 * hue).clip(0, 255).astype(np.uint8)


def segments(view):
    y = contrast(view.rgb)
    a = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(y)[0]
    if a is None:
        return np.empty((0, 2, 2))
    a = a.reshape(-1, 2, 2)
    length = np.linalg.norm(a[:, 1] - a[:, 0], axis=1)
    return a[length.argsort()[::-1][:160]][np.sort(length)[::-1][:160] > 21.0]


def reclaim_proposals(shot, shape):
    # Form boxes from one observed side in a hypothesized top plane.
    uv = segments(shot)
    if len(uv) == 0:
        return np.empty((0, 6))
    origin, rot, pitch = shot.eye, shot.r, shot.pitch
    options = []
    for height, along, across in permutations(shape):
        v = sight_unproject(uv[:, :, 0], uv[:, :, 1], height, origin, rot, pitch)[:, :, :2]
        mid = np.mean(v, axis=1)
        a = v[:, 1] - v[:, 0]
        d = np.linalg.norm(a, axis=1)
        unit = a / np.maximum(0.001, d[:, None])
        side = unit[:, ::-1] * [1.0, -1.0]
        for u in [-1.0, 1.0]:
            for l in [0.0, 0.5, -0.5]:
                center = mid + u * 0.5 * across * side + l * (d - along)[:, None] * unit
                keep = (
                    (center[:, 0] > 0.221)
                    & (center[:, 0] < 1.45)
                    & (abs(center[:, 1]) < 0.94)
                    & (d > 0.36 * along)
                    & (d < 1.26 * along)
                )
                if not keep.any():
                    continue
                angle = np.arctan2(a[keep, 1], a[keep, 0])
                options.append(
                    np.column_stack([center[keep], angle, np.tile([along, across, height], (len(angle), 1))])
                )
    return np.concatenate(options) if options else np.empty((0, 6))


def reclaim_outline(shot):
    y = contrast(shot.rgb)
    gray = cv2.GaussianBlur(y, (3, 3), 0.65)
    u, v = [cv2.Sobel(gray, cv2.CV_32F, *a, scale=0.125) for a in [(1, 0), (0, 1)]]
    total = u * u + v * v
    weight = total / (7.0 + total + 0.4 * cv2.blur(total, (19, 19)))
    return cv2.GaussianBlur(
        np.stack(
            [
                u * u * weight / (0.001 + total),
                v * v * weight / (0.001 + total),
                u * v * weight / (0.001 + total),
            ],
            -1,
        ),
        (7, 7),
        1.65,
    )


def reclaim_corners(q):
    c = np.cos(q[:, 2])
    s = np.sin(q[:, 2])
    dx = q[:, None, 3] * np.array([0.5, 0.5, -0.5, -0.5])
    dy = q[:, None, 4] * np.array([0.5, -0.5, -0.5, 0.5])
    return np.stack(
        [
            q[:, None, 0] + c[:, None] * dx - s[:, None] * dy,
            q[:, None, 1] + s[:, None] * dx + c[:, None] * dy,
            np.tile(q[:, 5, None], (1, 4)),
        ],
        -1,
    )


def pixel_score(shot, field, q, ref):
    if len(q) == 0:
        return np.zeros(0)
    xy = shot.project(reclaim_corners(q)).astype('f')
    edge = np.roll(xy, 1, axis=1) - xy
    uv = xy[:, :, None, :] + edge[:, :, None, :] * np.linspace(0.04, 0.96, 19, dtype='f')[None, None, :, None]
    v = cv2.remap(field, uv.reshape(len(q), -1, 2), None, cv2.INTER_LINEAR).reshape(len(q), 4, -1, 3)
    xx, yy, xy2 = v.mean(2).transpose(2, 0, 1)
    du, dv = edge.transpose(2, 0, 1)
    merit = np.clip(
        (xx * dv**2 + yy * du**2 - 2 * xy2 * du * dv) / np.maximum(15.0, du**2 + dv**2), 0.0, 1.0
    )
    good = np.minimum(1.0, merit * 4.0)
    score = 0.69 * good.mean(1) + 0.31 * np.sort(good, axis=1)[:, 1]
    if ref is not None:
        probes = 0.56 * xy + 0.44 * xy.mean(1, keepdims=True)
        pixels = cv2.remap(shot.rgb, probes, None, cv2.INTER_LINEAR).astype('f')
        sat = pixels / (np.max(pixels, 2, keepdims=True) + 2.0)
        matches = np.zeros(sat.shape[:2], bool)
        for h in ref:
            matches |= np.square(sat - h).sum(2) < 0.048
        score += 0.25 * matches.mean(1)
        if np.ptp(np.median(ref, axis=0)) > 0.125:
            score += 0.25 * (np.ptp(sat, axis=-1) > 0.101).mean(1)
    return score


def reclaim_locate(shot, shape, ref=None, prior=None):
    poses = reclaim_proposals(shot, shape)
    if not len(poses):
        return None
    field = reclaim_outline(shot)
    if prior is None:
        prior = np.array([0.43, 0.0])

    def score(q):
        dev = np.linalg.norm(q[:, :2] - prior, axis=1)
        return pixel_score(shot, field, q, ref) - 0.12 * dev - 0.083 * (np.abs(q[:, 5] - shape[2]) > 0.027)

    merit = score(poses)
    shifts = np.stack(np.meshgrid(*([[-1.0, 0.0, 1.0]] * 3)), axis=-1).reshape(-1, 3)
    for scale in [0.026, 0.013, 0.0065, 0.00325]:
        top = poses[merit.argsort()[-18:]]
        poses = np.repeat(top, len(shifts), axis=0)
        poses[:, :3] += np.tile(shifts, (len(top), 1)) * scale * [1.0, 1.0, 4.0]
        merit = score(poses)
    i = np.argmax(merit)
    x, y, a, d, w, h = poses[i]
    # Choose a visible, accessible face rather than stepping across the box.
    options = []
    for j in range(4):
        r = (a + j * np.pi * 0.5 + np.pi) % (np.pi * 2) - np.pi
        depth, width = (d, w) if j % 2 == 0 else (w, d)
        cost = 0.59 * abs(r) + abs(r - np.arctan2(y, x)) + 2.6 * max(0.0, depth - 0.355)
        options.append((cost, r, depth, width))
    _, yaw, depth, width = min(options)
    return float(merit[i]), np.r_[x, y, 0.5 * h], float(yaw), float(width * 0.5), float(depth)


def downward(g, ang=0.302):
    q = g.b.q.copy()
    aim = q.copy()
    aim[14] = ang
    g.stage = 'lookdown'
    yield from g.joints(aim, 47)
    yield from g.wait(13, True)
    shot = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    yield from g.joints(q, 47)
    yield from g.wait(17)
    return shot


def compose(pose, addition):
    now = pose.copy()
    now[:2] += balance_yawmat(pose[2])[:2, :2] @ addition[:2]
    now[2] += addition[2]
    return now


def relative(point, pose):
    out = point.copy()
    out[:2] = balance_yawmat(-pose[2])[:2, :2] @ (point[:2] - pose[:2])
    return out


def retrieve(g, dimensions, ref, settings=None):
    # Take a new picture. The last one during a fall is already stale.
    image = yield from downward(g)
    est = reclaim_locate(image, dimensions, ref)
    walked = np.zeros(3)
    if est is None or est[0] < 0.55:
        step = yield from g.walk_to([-0.189, 0.0], 0.0)
        walked = compose(walked, step)
        image = yield from downward(g, 0.189)
        est = reclaim_locate(image, dimensions, ref)
        if est is None or est[0] < 0.59:
            return None
    score, p, yaw, width, depth = est
    g.log.append(('located', g.steps, *p, yaw, width, score))
    stand = 0.405 + max(0.0, 0.29 * (depth - 0.345))
    aim = np.r_[stand, 0.0]
    if abs(yaw) > 1.29:
        return None
    if abs(yaw) > 0.685 and p[0] > 0.44:
        path = yield from g.walk_to([0.0, 0.0], yaw)
        walked = compose(walked, path)
        p = relative(p, path)
        yaw -= path[2]
    delta = p[:2] - balance_yawmat(yaw)[:2, :2] @ aim
    path = yield from g.walk_to(delta, yaw)
    walked = compose(walked, path)
    p = relative(p, path)
    yaw -= path[2]
    image = yield from downward(g)
    seen = reclaim_locate(image, dimensions, ref, aim)
    if seen is not None and seen[0] > 0.59 and np.linalg.norm(seen[1][:2] - p[:2]) < 0.139:
        score, p, turn, w, depth = seen
        if abs(turn) < 0.46:
            width = w
            yaw = turn
        g.log.append(('floor', g.steps, *p, yaw, width, score))
    if abs(p[1]) > 0.045 or abs(p[0] - stand) > 0.054:
        path = yield from g.walk_to(p[:2] - balance_yawmat(yaw)[:2, :2] @ aim, yaw)
        walked = compose(walked, path)
        p = relative(p, path)
        yaw -= path[2]
    if settings is None:
        settings = dict(
            alt=0.488785,
            tilt=0.927451,
            waist=0.402942,
            press=29.263607,
            inset=0.036459,
            dx=-0.01654,
            up=0.016547,
            draw=0.019987,
            pitch=0.997841,
            roll=0.073564,
            crush=-0.005573,
            pre=0.069032,
            trim=0.005573,
            upper=1.040709,
        )
    g.log.append(('retry', g.steps, *p, yaw, width))
    final, gap = yield from down_pair(g, p, yaw, width, **settings)
    measured = g.b.tools(g.pad, g.b.measure(g.ob))[0]
    margin = float(np.linalg.norm(measured[0] - measured[1]) - 2 * gap)
    g.log.append(('raised', g.steps, margin))
    if margin < -0.009:
        return None
    return final, gap, yaw, walked


# Translate learned end conditions into a closed-loop carry and release.
def orientation(a, h):
    return balance_yawmat(-a.base[2]) @ a.spin[h]


def limits(a, lo, hi):
    return np.maximum(lo, np.minimum(a, hi))


def delivery_place_offset(a, origin, two, local_turn=None):
    # A desired release in the capture frame and the equivalent foot destination.
    align = float(np.clip(a.base[2], -np.pi, np.pi))
    final = origin + a.net
    k = getattr(a, 'travel', None)
    if k is not None and local_turn is not None and k[3] > 0.4 and a.move > 0.38:
        # When the destination has a smaller training dispersion relative to
        # visible shelf axes than relative to the body, use that frame.
        rel = k[6] + np.clip((local_turn - k[6] + np.pi / 4) % (np.pi / 2) - np.pi / 4, -0.38, 0.38)
        candidate = balance_yawmat(-rel)[:2, :2] @ k[:2]
        change = candidate - a.net[:2]
        weight = np.clip((k[3] - 0.40) / 0.56, 0.0, 0.96) * np.clip((0.52 - k[4]) / 0.33, 0.0, 1.0)
        final[:2] += weight * np.clip(change, -0.36, 0.36)
        align += weight * np.clip(
            np.arctan2(np.sin(k[2] - rel - align), np.cos(k[2] - rel - align)), -0.37, 0.37
        )
    if two:
        near = np.r_[np.clip(a.exit[0], 0.326, 0.419), 0.0]
    else:
        near = a.exit[:2].clip([0.327, -0.279], [0.47, 0.279])
    foot = final[:2] - balance_yawmat(align)[:2, :2] @ near
    if np.linalg.norm(a.net[:2]) < 0.67 and abs(align) < 0.80:
        # Side by side destinations share a worktop. Do not step into its front.
        if abs(a.net[1]) > 0.17 and abs(a.net[0]) < 0.20:
            align = np.clip(align, -0.19, 0.19)
            near = np.r_[np.clip(origin[0], 0.34, 0.45), 0.0 if two else origin[1]]
            foot = final[:2] - balance_yawmat(align)[:2, :2] @ near
        foot[0] = min(foot[0], 0.018)
    return final, foot, align


def underhand(a, d, h):
    # Move from a downward pinch into supported transport where the inferred
    # carrying posture, closing command and measured opposition warrant it.
    if not hasattr(a, 'support') or a.move < 0.82 or a.released < 0.5:
        return False
    rest = a.support
    oppose = rest[6]
    return bool(
        oppose > 0.285
        and abs(rest[8]) > 0.48
        and abs(d.hand[h, 2, 1]) > 0.69
        and (rest[1] < 0.35 and abs(rest[4]) < 0.80 or rest[3] > 0.57)
    )


class Delivery(Articulated):
    def finger_residual(self, h):
        return balance_SIDES[h] * (self.ob[servo_HAND[h]] - self.b.q[servo_HAND[h]])

    def detect_load(self, h):
        # Fingertips blocked short of a free closure, or a flexed wrist under load.
        # This is only a diagnostic, not ground-truth evidence of success.
        gap = self.finger_residual(h)
        armerr = self.ob[servo_ARM[h]] - self.b.q[servo_ARM[h]]
        score = float(np.linalg.norm(gap[1:]) + 4.0 * np.linalg.norm(armerr))
        self.log.append(('load', self.steps, score, *gap))
        return score

    def guide(self, a, active, step, angle, mass=0.0):
        if len(active) == 2 and getattr(self, 'padded_low', False):
            step[0] = max(step[0], -0.077)
            step[1] = min(step[1], 0.104)
        if len(active) == 2 and hasattr(self, 'box_route') and getattr(self, 'drawer_extract', False):
            passage = shuttle_passage
            return (yield from passage(self, step, angle))
        current = np.zeros(3)
        first = True
        wide = len(active) == 2
        sidestep = routing_sidestep
        path = routing_route(step, angle, a.back, wide)
        on_rim = dish_on_rim
        if not wide and getattr(self, 'roll_to_basket', False) and abs(step[1]) > 0.28:
            # Stay directly beside the worktop. Bound the initial swing and
            # leave the last part of the reach to the close image of the tray.
            opt = getattr(self, 'lane_params', {})
            shift, stop, face, start = opt.get('roll', (-0.018, 0.47, 0.82, 0.0))
            step = np.array(step, copy=True)
            step[0] = np.clip(step[0] + shift, -0.09, 0.095)
            step[1] = np.clip(step[1], -stop, stop)
            angle = np.clip(angle, -face, face)
            path = [np.r_[step, angle]]
            if abs(start) > 0.013:
                path.insert(0, np.r_[-start, 0.0, 0.43 * angle])
        if not wide and on_rim(self.d, active[0]) and abs(angle) > 2.32 and abs(step[1]) > 0.58:
            # Stay close to the vacated table until the trailing arm has
            # cleared the narrow entrance. Finish the turn facing the sink.
            sign = np.sign(angle)
            lane = getattr(self, 'rim_lane', (0.189, 0.536, 0.021, 0.397, 1.695))
            reserve, across, drift, q, t = lane
            path = (
                np.r_[-reserve, 0.0, q * sign],
                np.r_[-reserve + drift, across * step[1], t * sign],
                np.r_[step, angle],
            )
        extracting = wide and getattr(self, 'drawer_extract', False)
        if extracting:
            bridge_path, draw_back = insertion_bridge_path, insertion_draw_back
            path = bridge_path(step, angle, a.back)
        if not wide and (
            (self.d.target[2] < 0.47 and abs(step[1]) > 0.56) or getattr(self, 'parallel_carry', False)
        ):
            path = sidestep(step, angle, a.back)
        for pose in path:
            local = balance_yawmat(-current[2])[:2, :2] @ (pose[:2] - current[:2])
            turn = pose[2] - current[2]
            dist = np.linalg.norm(local)
            if dist < 0.035 and abs(turn) < 0.075:
                continue
            step_length = curve_step(local, turn, side=0.073 if wide else 0.077)
            if self.d.target[2] < 0.47:
                yield from self.loaded(
                    active,
                    local,
                    turn,
                    sway=0.77412,
                    step=0.79708 * step_length,
                    stiffness=0.93465,
                    mass=0.22826 if first else 0.0,
                    pause=26,
                    swing=28,
                    transfer=18,
                    height=0.03276,
                    T=0.30279,
                    maxturn=0.28424,
                    init=26,
                    end=36,
                    ramp=21,
                )
            elif not wide and underhand(a, self.d, active[0]):
                yield from self.loaded(
                    active,
                    local,
                    turn,
                    sway=0.715,
                    step=0.91 * curve_step(local, turn, side=0.059),
                    stiffness=0.95,
                    mass=0.20 if first else 0.0,
                    pause=18,
                    swing=29,
                    transfer=20,
                    height=0.03276,
                    T=0.30279,
                    maxturn=0.229,
                    init=26,
                    end=36,
                    ramp=21,
                )
            elif wide:
                sway = 0.658
                speed = 1.02 * 1.158
                strength = 1.093
                tick = 24
                both = 12
                if getattr(self, 'pair_info', None) is not None and self.pair_info.into and dist > 1.35:
                    forward, up, roll, down, shorten, side, lower = getattr(
                        self, 'rack_motion', (-0.031, 0.101, 0.0, 0.0, 0.0, 0.0, 0.015)
                    )
                    hands, axis = self.b.tools(self.pad)
                    target = hands.copy() + np.r_[forward, 0.0, up]
                    target[:, 2] += balance_SIDES * roll
                    self.stage = 'clear_edge'
                    effects = {}
                    # A nearly closed finger on one side means less purchase.
                    # On a long crossing increase the clamping load and soften
                    # lateral acceleration before that side is completely loose.
                    enc = self.ob[servo_HAND] - self.last[:215:5][servo_HAND]
                    pinch = np.linalg.norm(enc, axis=1)
                    weak = dist > 2.2 and np.min(pinch) < 0.70 * max(0.05, np.max(pinch))
                    settings = getattr(
                        self, 'toward_motion', (1.06, 0.81, 1.01, 24, 17, 0.004, 1.65, -0.035) if weak else None
                    )
                    self.log.append(('hook_balance', self.steps, *pinch, int(weak)))
                    if settings is not None:
                        speed, sway, strength, tick, both, narrow, clamp, dip = settings
                        load = self.force.copy()
                        target[:, 1] -= balance_SIDES * narrow
                        target[:, 2] += dip
                        load[:, 1] -= balance_SIDES * clamp
                        effects['force'] = load
                    yield from self.reach(target, axis.copy(), 69, active, **effects)
                    self.rack_unload = np.r_[shorten, side, lower - up]
                    local -= balance_yawmat(turn)[:2, :2] @ np.r_[down, 0.0]
                yield from self.loaded(
                    active,
                    local,
                    turn,
                    sway=sway,
                    step=1.02 * (1.158 * step_length) if speed == 1.02 * 1.158 else speed * step_length,
                    stiffness=strength,
                    mass=0.357 if first else 0.0,
                    pause=12,
                    swing=int(tick),
                    transfer=int(both),
                    height=0.034,
                    T=0.30,
                    maxturn=0.295,
                    init=17,
                    end=23,
                    ramp=17,
                    lead=1,
                )
            else:
                yield from self.loaded(
                    active,
                    local,
                    turn,
                    sway=0.774,
                    step=0.94 * step_length,
                    stiffness=0.95,
                    mass=0.20 if first else 0.0,
                    pause=18,
                    swing=28,
                    transfer=18,
                    height=0.03276,
                    T=0.30279,
                    maxturn=0.28424,
                    init=26,
                    end=36,
                    ramp=21,
                )
            if getattr(self, 'watch', None) is not None and self.watch.lost:
                return compose(current, self.stopped)
            if first and extracting:
                yield from draw_back(self)
            first = False
            current = pose
        return current

    def fix_destination(self, a, p):
        if getattr(self, 'padded_low', False):
            # Clear the rim before opening. Leave enough room for both elbows.
            return np.r_[0.432, np.clip(p[1], -0.02, 0.02), 0.902]
        # Match a destination near the planned release, with the object held.
        filt = getattr(a, 'give', None)
        if filt is None or np.max(abs(filt)) < 1.0e-5:
            return p
        eye, r = self.b.eye(self.ob)
        ang, quality = heading(self.image, r, self.d.pitch)
        theta = ang if quality > 0.28 else 0.0
        end, level = match(self.image, eye, r, self.d.pitch, p, theta, filt, extent=0.25, reg=0.064)
        self.observed_place = np.asarray(end).copy()
        self.log.append(('delivery', self.steps, *end, level))
        if level < 0.255 or np.linalg.norm(end[:2] - p[:2]) > 0.21:
            return p
        return mix(p, end, np.clip((level - 0.24) * 2.0, 0.16, 0.78))

    def lift_clear(self, a, h, center, U):
        # Retract from an edge before a longer move. Keep forward reach for tall objects.
        self.stage = 'clearance'
        if getattr(self, 'hoisted', None) is not None:
            p, self.hoisted = self.hoisted, None
            return p
        if self.d.target[2] < 0.47 and a.net[2] > 0.49:
            lift = np.r_[0.343, balance_SIDES[h] * 0.205, 1.29]
            yield from self.move_tool(
                h, lift, U, 91, tilt=[0.033, 0.0], waist=[-balance_SIDES[h] * 0.108, 0.0, 0.057], alt=0.746
            )
            return lift
        if underhand(a, self.d, h):
            # Gravity now loads the palm. Return to the capture frame at release.
            s = balance_SIDES[h]
            R = U @ servo_exp(np.array([-1.97911, -0.05395, 2.07535]) * np.array([-s, 1.0, -s]))
            lift = np.r_[0.32472, s * 0.20211, 1.10215]
            self.stage = 'roll'
            yield from self.move_tool(
                h, lift, R, 67, tilt=[0.046, 0.0], waist=[-s * 0.12, 0.0, 0.115], alt=0.746
            )
            return lift
        z = np.clip(
            max(center[2] + 0.163, center[2] + a.net[2] + 0.09, center[2] + a.rise * 0.78), 0.954, 1.218
        )
        lift = center.copy()
        lift[0] = np.clip(center[0] - 0.075, 0.286, 0.369)
        lift[1] = balance_SIDES[h] * np.clip(abs(center[1]), 0.17, 0.28)
        lift[2] = z
        yield from self.move_tool(
            h, lift, U, 74, tilt=[0.046, 0.0], waist=[-balance_SIDES[h] * 0.12, 0.0, 0.115], alt=0.746
        )
        return lift

    def transfer(self, a, origin, U, active, box=None):
        two = box is not None
        h = active[0]
        if two and self.d.target[2] < 0.47 and self.d.span < 0.19:
            stabilize = steady_stabilize
            box = yield from stabilize(self, active, box)
        self.last_center = origin.copy()
        self.last_heading = 0.0
        self.travel_delta = np.zeros(3)
        if not two:
            self.detect_load(h)
        if not two and getattr(self, 'foot_control', False) and a.released and a.net[2] < 0.0:
            dispose = pedal_dispose
            yield from dispose(self, a, origin, U, h)
            return
        if not two and a.released < 0.5 and (a.cycle < 8.0 or a.move < 0.43):
            # Short sustained holds, retractions out of a fixture, or orient a tool.
            if a.rise > 0.29 and origin[2] < 0.83:
                self.stage = 'extract'
                point = np.array([0.305, balance_SIDES[h] * 0.198, np.clip(origin[2] + 0.32, 0.895, 1.145)])
                yield from self.move_tool(
                    h, point, U, 94, tilt=[0.084, 0.0], alt=0.746, waist=[-0.08 * balance_SIDES[h], 0.0, 0.128]
                )
                yield from self.wait(81)
                self.last_center = point
            elif a.move < 0.324 and np.linalg.norm(rotvec(orientation(a, h))) > 0.62:
                yield from self.use(a, h, origin, U)
            return
        if two and a.move < 0.31 and a.released < 0.5:
            return
        if self.steps > 8600:
            return
        if not two and getattr(self, 'quick', False) and a.move < 0.60:
            turn_object = np.linalg.norm(rotvec(orientation(a, h))) > 1.07 and abs(a.net[2]) < 0.13
            if turn_object or abs(a.net[1]) > 0.26:
                yield from nearby(self, h, origin, U, a, turn_object)
                return
        final, goal, angle = delivery_place_offset(a, origin, two, getattr(self, 'pick_turn', None))
        edge = getattr(self, 'ledge', None)
        if edge is not None or getattr(self, 'receiver', None) is not None:
            desire = receiving_desire
            adjustment = (
                desire(self, self.receiver, final, angle)
                if getattr(self, 'receiver', None) is not None and not two
                else None
            )
            if adjustment is None and edge is not None:
                adjustment = consistent(self, final, angle, two, edge)
            if adjustment is not None:
                final, goal, angle = adjustment
                self.log.append(('adapt', self.steps, *final, *goal, angle))
        if two and getattr(self, 'room', None) is not None:
            adjust = warehouse_adjust
            final, goal, angle = adjust(self)
            self.log.append(('stationplan', self.steps, *final, *goal, angle))
        if not two and getattr(self, 'cached', None) is not None:
            return_to = relay_return_to
            final, goal, angle = return_to(self, self.cached)
        on_rim = dish_on_rim
        basin = not two and on_rim(self.d, h)
        if basin:
            # A highlight on the back lip can put the feet through the front edge.
            # Bound the approach by the usual displacement of the standing body.
            goal[:] = a.base[:2] + [0.029, 0.083]
            angle += 0.108
        if not two and getattr(self, 'roll_to_basket', False):
            # A small change in the detected rim normal can add another step
            # into a chair. Defer the remaining rotation until the second view.
            angle = float(np.clip(angle, -0.964, 0.96))
        self.log.append(('place', self.steps, *final, *goal, angle))
        spin = orientation(a, h)
        rotate_object = (
            not two and np.linalg.norm(rotvec(spin)) > 1.07 and a.move < 0.475 and abs(a.net[2]) < 0.13
        )
        if rotate_object:
            # A large turn with small net displacement can often use the same support.
            goal[:] = 0.0
            angle = 0.0
            final[:2] = np.array([0.427, balance_SIDES[h] * 0.163])
        if not two:
            lift = yield from self.lift_clear(a, h, origin, U)
            technique, PACKET = suspension_technique, suspension_PACKET
            if technique(self.d, h) is PACKET:
                tuck, ROLL, ELEVATE = steady_tuck, steady_ROLL, steady_ELEVATE
                pose = getattr(
                    self, 'parcel_motion', ELEVATE if self.packaged and 0.67 < self.d.target[2] < 0.91 else ROLL
                )
                if pose is not None:
                    lift, U = yield from tuck(self, h, pose)
            if getattr(self, 'cached', None) is not None:
                unload = relay_unload
                yield from unload(
                    self,
                    a,
                    h,
                    U,
                    lift,
                    goal,
                    angle,
                    reach=0.508,
                    bias=-0.016,
                    sideway=-0.051,
                    rotate=-0.109,
                    level=0.122,
                )
                return
        else:
            # Half-width, yaw and clearance come from the current grasp.
            width, ang, height = box
            R = getattr(self, "carry_R", np.stack([balance_yawmat(ang)] * 2))
            lift = origin + [-0.015, 0.0, height]
        began = self.steps
        self.watch = None
        if two and self.d.target[2] > 0.47 and getattr(self, 'continuous', True):
            p = self.b.tools(self.pad)[0]
            self.watch = Watch(np.linalg.norm(p[0] - p[1]))
            self.watch_log = self.watch.log
        self.parallel_carry = False
        crossing_options = None
        if not two and a.released and a.move > 0.8 and self.d.target[2] > 0.47:
            technique, BRIDGE = suspension_technique, suspension_BRIDGE
            if a.net[0] < -0.82 and a.net[2] < -0.143 and abs(angle) > 1.84:
                crossing_options = {}
            elif a.net[0] < -0.82 and technique(self.d, h) is BRIDGE:
                crossing_options = dict(margin=0.213)
            elif self.d.hand[h, 2, 2] > 0.75 and abs(a.net[1]) > 0.62 and a.net[2] < 0.16:
                self.parallel_carry = True
        flat_bin = digits_flat_bin
        if not two and flat_bin(self.d, h) and a.move > 0.91 and a.released:
            cart, options = exchange_cart, exchange_options
            carry = yield from cart(
                self, a, h, final, angle, **getattr(self, 'cart_options', options(self.d, h))
            )
        elif not two and self.d.target[2] < 0.47 and a.net[2] > 0.49 and abs(goal[1]) > 0.56:
            cross = walkround_cross
            see = cashier_see
            hint = yield from cross(self, a, h, final, goal, angle, **getattr(self, 'lane_params', {}))
            yield from see(self, h, U, angle, hint)
            return
        elif not two and getattr(self, 'aperture_departure', False):
            aisle = final_leg_aisle
            carry = yield from aisle(self, a, h, final, angle, **getattr(self, 'aisle_options', {}))
        elif not two and a.move > 2.70 and a.net[2] < -0.093 and abs(a.net[1]) > 1.56:
            advance = final_leg_advance
            final, goal, angle = delivery_place_offset(a, origin, False, getattr(self, 'pick_turn', None))
            carry = yield from advance(self, a, h, final, angle)
        elif crossing_options is not None:
            crossing = opposite_crossing
            carry = yield from crossing(self, a, h, final, angle, lift, **crossing_options)
        elif two and getattr(self, 'bulky', False):
            # The far desk is deep. Leave the body clear of its front edge.
            short = goal - balance_yawmat(angle)[:2, :2] @ np.r_[0.458, -0.055]
            yield from self.guide(a, active, short, angle, mass=0.97)
            carry = np.r_[goal, angle]
        else:
            carry = yield from self.guide(a, active, goal, angle, mass=0.97 if two else 0.0)
        if self.watch is not None and self.watch.lost:
            paint = self.watch.template
            self.watch = None
            if not hasattr(self, 'package_size') or self.steps > 7050 or not getattr(self, 'recover', True):
                yield from self.idle()
            retry = yield from retrieve(self, self.package_size, paint)
            if retry is None:
                yield from self.idle()
            lift, width, ang, walked = retry
            self.drawer_extract = False
            R = np.stack([balance_yawmat(ang)] * 2)
            carry = compose(carry, walked)
            remaining = relative(goal, carry)
            more = (angle - carry[2] + np.pi) % (2 * np.pi) - np.pi
            self.log.append(('resume', self.steps, *remaining, more))
            began = self.steps
            pose = self.b.tools(self.pad)[0]
            self.watch = Watch(np.linalg.norm(pose[0] - pose[1]))
            back = a.back
            from types import SimpleNamespace

            extra = yield from self.guide(SimpleNamespace(back=0.0), active, remaining, more, mass=0.0)
            carry = compose(carry, extra)
            if self.watch.lost:
                yield from self.idle()
        self.watch = None
        if two and getattr(self, 'pair_info', None) is not None and self.pair_info.into and origin[2] > 0.68:
            both = (0, 1)
            arms, Q = self.b.tools(self.pad)
            raised = arms + np.r_[0.015, 0.0, 0.049]
            yield from self.reach(raised, Q, 57, both)
            yield from self.loaded(
                both,
                [0.159, 0.198],
                0.02,
                sway=0.73,
                step=0.068,
                stiffness=0.96,
                mass=0.0,
                pause=21,
                swing=27,
                transfer=19,
                height=0.032,
                T=0.302,
                maxturn=0.23,
                init=22,
                end=28,
                ramp=18,
            )
            current, Q = self.b.tools(self.pad)
            self.stage = 'deliver'
            p = current + np.r_[0.079, 0.011, -0.031] + getattr(self, 'rack_unload', 0.0)
            yield from self.reach(p, Q, 72, both, tilt=[0.145, 0.0])
            self.stage = 'release'
            straight = self.pair_info.grip
            yield from self.reach(p, Q, 46, both, force=np.zeros((2, 3)), grip=straight)
            yield from self.reach(p + np.r_[0.0, 0.0, 0.118], Q, 57, both)
            # A loose basket can still touch the fingertips after it settles
            # on the table. Leave room above the rim before withdrawing.
            self.stage = 'unhook'
            dx, side, up, bend, thumb = getattr(self, 'unhook_motion', (0.0, 0.013, 0.123, 0.081, -0.14))
            end = p + [dx, 0.0, 0.118 + up]
            end[:, 1] += side * balance_SIDES
            open_hand = straight.copy()
            open_hand[:, 2] = balance_SIDES * thumb
            yield from self.reach(end, Q, 83, both, tilt=[bend, 0.0], grip=open_hand)
            self.stage = 'inspect'
            yield from self.wait(98, True)
            return
        self.travel_delta = carry
        local = final.copy()
        local[:2] = balance_yawmat(-carry[2])[:2, :2] @ (local[:2] - carry[:2])
        local[2] = np.clip(local[2], 0.521, 1.29)
        self.stage = 'survey'
        yield from self.wait(17, True)
        if not two and getattr(self, 'aperture_departure', False):
            contents = recess_shape
            if contents(self.d) == 'round':
                CUSHION, lower = orchard_CUSHION, orchard_lower
                self.last_center = local.copy()
                self.last_heading = carry[2]
                yield from lower(self, h, local, CUSHION)
                yield from self.wait(75)
                return
        if not two and getattr(self, 'leaning_file', False) and getattr(self, 'spine', None) is not None:
            shelve = bindings_grip_shelve
            yield from shelve(self, h)
            return
        if not two and getattr(self, 'coffee_table', False):
            coffee = lounge_coffee
            if (yield from coffee(self, h, U)):
                return
        if not two and getattr(self, 'writing_surface', False) and not a.released:
            clean = bufferpad_clean
            yield from clean(self, h, local, U, a, 1)
            return
        if not two and a.released and self.open_bin:
            bottle, drop, aperture = bands_bottle, bands_drop, bands_aperture
            if bottle(self.d, h) and self.d.pitch == 35:
                pour = grocery_pour
                self.last_heading = carry[2]
                yield from pour(self, h)
                return
            if bottle(self.d, h):
                frame = stereo_expose(self.b, self.ob, self.image, self.d.pitch)
                goal = aperture(frame, self.d, a, local)
                self.log.append(('opening', self.steps, *goal))
                self.last_center = goal.copy()
                self.last_heading = carry[2]
                yield from drop(
                    self,
                    h,
                    self.d.hand[h],
                    goal,
                    (
                        -0.019074,
                        -0.136971,
                        0.206145,
                        0.398962,
                        0.030982,
                        0.350123,
                        0.254883,
                        0.050625,
                        0.1331,
                        -0.096881,
                        -0.062196,
                        0.104854,
                        -0.228369,
                    ),
                )
                return
        if not two and a.released and a.move > 0.64:
            scheme, finish = tableware_scheme, tableware_finish
            rule = scheme(self, h)
            if rule is not None:
                self.last_heading = carry[2]
                yield from finish(self, h, local, U, **rule)
                return
        if not two and a.released and a.move > 0.91:
            part_shape = detail_shape
            part = part_shape(self.d, h)
            if part is not None:
                place, settling = touchdown_place, touchdown_settling
                self.last_heading = carry[2]
                yield from place(self, h, local, U, **settling(part))
                return
        if two and self.d.target[2] < 0.47 and self.d.span < 0.19:
            slot, REACH = setdown_slot, setdown_REACH
            self.last_center = local.copy()
            self.last_heading = carry[2]
            yield from slot(self, REACH)
            return
        if not rotate_object and getattr(self, 'cached', None) is None:
            adjust_tray = getattr(self, 'tray_correction', 0.0)
            if adjust_tray:
                self.tray_correction = 0.0
                local[0] += adjust_tray
            else:
                local = self.fix_destination(a, local)
        if basin:
            local = np.r_[0.533, -0.171, 1.063]
        self.stage = 'deliver'
        self.last_heading = carry[2]
        self.last_center = local.copy()
        if not two and getattr(self, 'aperture_departure', False) and a.move > 2.75:
            contents = recess_shape
            if contents(self.d) == 'label':
                tip, CHOICE = countertop_tip, countertop_CHOICE
                yield from tip(self, h, U, local, spin, CHOICE)
                return
        if not two and crossing_options is not None and a.net[2] < -0.143 and self.d.hand[h, 2, 2] > 0.74:
            upright = bottle_upright
            yield from upright(
                self,
                h,
                U,
                local,
                span=0.494435,
                level=0.961044,
                pitch=-0.277138,
                roll=0.092594,
                turn=0.244958,
                lean=0.180326,
                inset=-0.101266,
                contact=0.001293,
                ease=0.004944,
                pull=-0.029766,
                open_thumb=-0.03201,
                leave=0.051393,
            )
            return
        if two and hasattr(self, 'box_route') and getattr(self, 'drawer_extract', False):
            dock = shuttle_dock
            yield from dock(self, active, local, width, ang, R, self.steps - began)
            return
        if two:
            local[:2] = limits(local[:2], [0.304, -0.078], [0.454, 0.078])
            local[2] = np.clip(local[2], 0.658, 1.204)
            under = local.copy()
            # A yielding hand contact gradually settles under the sustained load.
            allowance = np.clip(0.020 + 0.000067 * (self.steps - began), 0.025, 0.128)
            under[2] = min(lift[2] + 0.018, local[2] + allowance)
            under[:2] += 0.026 * balance_yawmat(ang)[:2, 0]
            if getattr(self, 'open_bin', False) and origin[2] > 0.68 and width > 0.145:
                # Set the centre of mass well beyond the lip before letting go.
                under[0] = 0.565
                under[1] = 0.045
                under[2] = max(under[2], 1.015)
            tilt = np.clip(0.14 + (0.9 - under[2]) * 0.85, 0.12, 0.39)
            feet = [0.26 if under[0] > 0.54 else tilt, 0.0]
            pose = action_lateral(under, width, ang)
            pose[:, 2] = max(under[2], lift[2])
            yield from self.reach(pose, R, 72, active, tilt=feet)
            yield from self.reach(action_lateral(under, width, ang), R, 79, active, tilt=feet)
            self.stage = 'release'
            yield from self.reach(
                action_lateral(under, width + 0.111, ang),
                R,
                63,
                active,
                force=np.zeros((2, 3)),
                com=servo_STAND[3],
            )
            yield from self.wait(60)
            self.stage = 'withdraw'
            yield from self.reach(
                action_lateral(under + [-0.125, 0.0, 0.03], width + 0.131, ang), R, 55, active
            )
        else:
            local[:2] = limits(local[:2], [0.269, -0.334], [0.539, 0.334])
            direction = -balance_SIDES[h] * 0.14 + np.clip(
                (local[1] - balance_SIDES[h] * 0.18) * 1.1, -0.25, 0.25
            )
            tilt = np.clip((1.0 - local[2]) * 1.08, 0.044, 0.42)
            target = local + [0.0, 0.0, 0.018]
            top = target.copy()
            top[2] = np.clip(max(lift[2], target[2] + 0.114), 0.66, 1.3)
            vertical_work = a.net[2] > 0.255 and a.move < 0.94 and abs(angle) > 1.0
            spin_weight = 1.0 if rotate_object or vertical_work else (0.22 if a.net[2] > 0.16 else 0.055)
            R = servo_exp(rotvec(spin) * spin_weight) @ U
            yield from self.move_tool(h, top, R, 94, tilt=[0.113, 0.0], waist=[direction, 0.0, 0.16])
            if not vertical_work and a.released and a.move > 0.65:
                descend = yielding_descend
                yield from descend(self, self.move_tool, h, target, R, 96, tilt=[tilt, 0.0])
            else:
                yield from self.move_tool(h, target, R, 96, tilt=[tilt, 0.0])
            yield from self.wait(19)
            if vertical_work:
                self.stage = 'contact'
                yield from self.move_tool(h, target + [0.048, 0.0, 0.0], R, 36, tilt=[0.164, 0.0])
                yield from self.wait(17)
            if a.released < 0.5:
                self.stage = 'sweep'
                for j in range(10):
                    point = target + [0.054, 0.145 * (-1.0) ** j, 0.062 * np.sin(j * 1.69)]
                    yield from self.move_tool(h, point, R, 72)
                yield from self.move_tool(h, target + [-0.105, 0.0, 0.0], R, 58)
            else:
                yield from self.unclasp(h, target, R, withdraw=(-0.082, 0.0, 0.125))
        self.stage = 'inspect'
        yield from self.wait(64)

    def use(self, a, h, p, U):
        if getattr(self, 'printed', None) is not None or (a.rise < 0.23 and a.move < 0.21 and p[2] > 0.875):
            point = stripes_point
            yield from point(self, h, p, U)
            return
        self.stage = 'position'
        R = orientation(a, h) @ U
        target = p + a.net
        target[:2] = target[:2].clip([0.307, -0.43], [0.556, 0.43])
        target[2] = np.clip(target[2], 0.765, 1.25)
        waist = [np.clip((target[1] - balance_SIDES[h] * 0.18) * 1.32, -0.6, 0.6), 0.0, 0.096]
        yield from self.move_tool(h, target, R, 108, waist=waist, tilt=[0.087, 0.0])
        yield from self.wait(68)
        self.stage = 'sweep'
        direction = R[:, 0] - U[:, 0]
        if a.net[2] > 0.215:
            for i in range(6):
                end = target + [0.035 * (-1.0) ** i, 0.178 * (-1.0) ** i, 0.067 * np.sin(i * 2.0)]
                yield from self.move_tool(h, end, R, 75)
        else:
            for z in [-0.18, 0.18, 0.0]:
                yield from self.move_tool(h, target + [-0.01, z * 0.45, 0.0], balance_yawmat(z) @ R, 45)
                yield from self.wait(31)


# Detect an unopposed closure from ordinary joint encoders, then look again.
def gripfeedback_resistance(g, h):
    # A light object may fit entirely between the fingertips. In that case
    # the wrist and shoulder can still have static residuals under gravity.
    delta = np.linalg.norm(g.finger_residual(h)[1:])
    # Wrist stops can mimic a payload even when the fingers close completely.
    # Use only the three shoulder axes and elbow to detect a suspended mass.
    j = servo_ARM[h, :4]
    arm = np.linalg.norm(g.ob[j] - g.b.q[j])
    opposed = (0.000172 < arm < 0.019) or delta > 0.039
    if getattr(g.d, 'exposed', False):
        opposed = delta > 0.062
    g.log.append(('resistance', g.steps, float(delta), float(arm), int(opposed)))
    return opposed


def gripfeedback_withdraw(g, h, empty=True, sideways=False):
    g.stage = 'retract'
    q = g.b.q.copy()
    side = balance_SIDES[h]
    pose, R = g.b.tools(g.pad)
    p = pose[h]
    safe = p.copy()
    safe[:2] = np.r_[np.clip(p[0] - 0.13, 0.15, 0.34), side * np.clip(abs(p[1]), 0.19, 0.33)]
    safe[2] = np.clip(p[2] + 0.085, 0.97, 1.239)
    if empty:
        yield from g.move_tool(
            h,
            safe,
            R[h].copy(),
            72,
            grip=np.zeros(7),
            tilt=[0.11, 0.0],
            waist=[-0.13 * side, 0.0, 0.11],
            alt=0.746,
        )
    sideq = action_folded()
    sideq[servo_ARM[h]] = np.r_[0.20, 1.56 * side, 0.20 * side, 1.26, 0.0, 0.0, 0.0]
    if sideways:
        sideq[servo_ARM[h]] = np.r_[0.86, 2.13 * side, -0.24 * side, 1.99, 0.0, 0.0, 0.0]
    yield from g.joints(sideq, 93, tilt=(0.0, 0.0), alt=0.746, com=servo_STAND[3])
    yield from g.joints(action_folded(), 74)
    yield from g.wait(22, True)


def second_look(g, prior, j):
    d = g.d
    h = d.active[0]
    g.stage = 'recheck'
    guess = prior.copy()
    close, theta, confidence = g.look(guess, extent=0.188)
    if confidence > 0.25 and np.linalg.norm(close[:2] - guess[:2]) < 0.15:
        guess[:2] += 0.39 * (close[:2] - guess[:2])
    angle, slope = (0.196, -0.085) if j == 1 else (0.325, 0.024)
    pair = yield from g.scan(guess, angle, slope)
    cloud = stereo_points(*pair, guess, extent=0.27)
    det = locate_geometry(cloud, d, guess, theta + d.offset)
    if det is not None:
        point, level, kind, fine = det
        diff = point - prior
        g.log.append(('retry_' + kind, g.steps, *point, float(level)))
        if np.linalg.norm(diff[:2]) < 0.122 and abs(diff[2]) < 0.078 and level > 0.12:
            g.geometric = fine
            guess = point.copy()
    else:
        guess = 0.69 * prior + 0.31 * guess
    guess[:2] = np.clip(guess[:2], [0.305, -0.315], [0.513, 0.315])
    return guess


def retry_adjust(g, h, j, p, R):
    if not j:
        return p, R
    u = balance_SIDES[h]
    # Change the opposition point rather than waiting on an unchanged grasp.
    zenith = abs(R[2, 2]) > 0.75
    if zenith:
        offset = np.r_[-0.005, 0.015 * u, -0.004] if j == 1 else np.r_[0.014, -0.015 * u, 0.011]
        if g.geometric is not None and len(g.geometric) == 10:
            offset[1] *= -1.0
        R = balance_yawmat((0.19 if j == 1 else -0.20) * u) @ R
    else:
        offset = np.r_[0.004, -0.003 * u, -0.006] if j == 1 else np.r_[-0.011, 0.006 * u, 0.004]
        R = R @ servo_exp(np.r_[-0.056 * u if j == 1 else 0.049 * u, 0.011, 0.0])
    return p + offset, R


def attempt(g, h, p, j):
    orig = p.copy()
    start = detail_start
    start(g, orig, j)
    R = g.d.hand[h]
    values = profile(g, h, p) if not getattr(g.d, 'exposed', False) else None
    close = None
    if values is None:
        p, R, bias, arc = g.shaping(h, p.copy(), R)
    else:
        p, R, bias, arc, close, settings = digits_adjust(g, h, p, R, values)
        g.log.append(('digits', g.steps, *close))
    if not j and g.track_kind == 'hub':
        close = close.copy()
        close[[1, 3, 4, 5, 6]] = np.array([-1.01, 1.07, 1.43, 1.07, 1.43]) * (-balance_SIDES[h])
        bias = np.r_[0.006, -0.018, -0.009]
        arc = np.r_[0.0, -0.099, 0.0]
    p, R = retry_adjust(g, h, j, p, R)
    if not j and g.track_kind == 'block':
        # Thin estimates of the top face otherwise close in front of the part.
        p[0] -= np.clip((orig[0] - 0.412) * 0.46, 0.0, 0.006)
        p[2] -= np.clip(orig[2] - 0.826, 0.0, 0.004)
    if not j and g.track_kind == 'hub':
        p[2] -= 0.004
        p[0] += 0.006
    rise = min(0.15, max(0.08, 1.28 - p[2]))
    if getattr(g, 'scan_code', False) or (getattr(g, 'bottle_shelf', False) and len(g.d.effects) == 1):
        insert = stem_insert
        p, R, bias, arc, close = yield from insert(g, h, orig, j, g.scan_code)
    elif getattr(g.d, 'exposed', False):
        if j == 0:
            # Pass the front panel well above the lip. A grazing thumb can
            # close the slider and invalidate the position we just measured.
            dx, dy, dz, phi, pitch, advance, high, curl, bend, alt, yaw, slope, contact = getattr(
                g,
                'drawer_motion',
                (
                    -0.01681,
                    -0.02008,
                    -0.00936,
                    -0.16254,
                    0.3042,
                    0.06998,
                    0.272,
                    0.25042,
                    0.3696,
                    0.72545,
                    0.105,
                    0.04967,
                    -0.01301,
                ),
            )
            p = orig + np.r_[dx, dy, dz]
            R = balance_yawmat(phi) @ g.d.hand[h] @ servo_exp(np.r_[0.00228, pitch, 0.0])
            bias = np.r_[-0.00829, 0.0, contact]
            arc = np.zeros(3)
            yield from g.upper(
                h, p, R, displace=[advance, 0.0, high], opened=curl, lean=bend, alt=alt, waist=[yaw, 0.0, slope]
            )
        elif j == 1:
            p = orig + np.r_[0.02553, -0.02649, -0.00163]
            R = balance_yawmat(0.07212) @ g.d.hand[h] @ servo_exp(np.r_[-0.13486, 0.14406, 0.0])
            bias = np.r_[-0.00567, 0.0, -0.0121]
            arc = np.zeros(3)
            yield from g.upper(
                h,
                p,
                R,
                displace=[0.05481, 0.0, 0.16559],
                opened=0.25763,
                lean=0.38622,
                alt=0.72345,
                waist=[0.105, 0.0, 0.10228],
            )
        else:
            p = orig + np.r_[0.004, 0.002, -0.006]
            yield from g.upper(
                h, p, R, rise=rise, lean=0.432, alt=0.711, waist=[-balance_SIDES[h] * 0.105, 0.0, 0.214]
            )
    elif values is not None:
        if getattr(g, 'packaged', False) and 0.67 < g.d.target[2] < 0.91:
            x, y, z = getattr(g, 'entry_motion', settings['displace'])
            settings.update(displace=[x, y, z])
        yield from g.upper(h, p, R, **settings)
    else:
        yield from g.upper(h, p, R, rise=rise, lean=0.122 if p[2] > 1.075 else None)
    yield from g.grip(h, p, R, close=close, bias=bias, arc=arc)
    p = p + bias
    R = servo_exp(arc) @ R
    g.log.append(('closure', g.steps, *g.ob[servo_HAND[h]]))
    dz = min(0.19, max(0.08, 1.29 - p[2]))
    short = g.d.effects and g.d.effects[0].released > 0.5 and g.d.effects[0].move < 0.60 and values is not None
    technique, hoist = suspension_technique, suspension_hoist
    mode = technique(g.d, h)
    g.hoisted = None
    if mode is not None:
        g.quick = False
        g.hoisted = yield from hoist(g, h, p, R, mode)
        g.stage = 'hold'
        yield from g.wait(24)
    elif short:
        g.stage = 'lift'
        yield from g.move_tool(h, p + [-0.04, 0.0, dz], R, 68)
        g.stage = 'hold'
        yield from g.wait(18)
        g.quick = True
    else:
        g.quick = False
        axis_style = spans_axis_style
        if axis_style(g.d, h) == 3 and p[2] > 1.08:
            # The bar can rotate before its load clears the counter.
            # Raise further by shortening the horizontal lever.
            tx, ty, tz, lean, waist = getattr(g, 'sling_motion', (-0.17, 0.012, 1.456, 0.083, 0.07))
            g.stage = 'lift'
            yield from g.move_tool(
                h, np.r_[p[0] + tx, p[1] + ty, tz], R, 123, tilt=[lean, 0.0], waist=[0.049, 0.0, waist]
            )
            g.stage = 'hold'
            yield from g.wait(85)
        else:
            yield from g.lift_one(h, p, R, (-0.04, 0.0, dz))
    kind = g.track_kind
    if kind in ('hub', 'block'):
        # Look for opposition on both sides, not just a jammed thumb.
        # Do not carry a part that slipped out while the hand was rotating.
        gap = np.abs(g.finger_residual(h))
        if (kind == 'hub' and np.linalg.norm(gap[3:]) < 0.043) or (
            kind == 'block' and min(gap[3], gap[5]) < 0.054
        ):
            yield from g.wait(37, True)
            g.log.append(('test_hold', g.steps, kind, *g.finger_residual(h)))
    g.track_kind = None
    return p, R, gripfeedback_resistance(g, h)


def gather(g, approved, attempts=3):
    d = g.d
    h = d.active[0]
    first = approved.copy()
    for j in range(attempts):
        if j:
            yield from gripfeedback_withdraw(g, h)
            if getattr(d, 'exposed', False):
                first = yield from g.exposed_strip(first, j)
            else:
                first = yield from second_look(g, first, j)
        p, R, held = yield from attempt(g, h, first, j)
        if held or g.steps > 6660 or g.ob[45] > -0.62:
            break
    return p, R, held


# Localize a low container, goods on the bottom shelf or a carried handle.
def end_bar(cloud, prior, d):
    direction = d.hand[d.active[0], :2, 2]
    choices = [supported(cloud, prior, direction, 0.8), horizontal(cloud, prior, 0.93, direction)]
    pool = []
    for j, row in enumerate(choices):
        if row is not None and row[5] > 0.108 and row[4] < 0.089:
            pool.append((row[0] + 0.14 * (not j), row[1:4].copy(), row[7:9].copy()))
    # Connected-colour handles also survive against the texture of the floor.
    if getattr(d, 'colors', None) is not None and len(cloud):
        keep = (abs(cloud[:, 2] - prior[2]) < 0.071) & (response(cloud[:, 4:7], d.colors) > 0.195)
        for q in shapes_components(cloud[keep, :3], 0.012):
            if len(q) < 35:
                continue
            m = np.median(q, 0)
            axis = np.linalg.eigh(np.cov(q[:, :2].T))[1][:, -1]
            basis = np.column_stack([axis[1::-1] * [1.0, -1.0], axis])
            z = (q[:, :2] - m[:2]) @ basis
            lo, hi = np.percentile(z, [3, 97], axis=0)
            wide, long = hi - lo
            if long < 0.109 or wide > 0.071:
                continue
            sub = abs(z[:, 1] - 0.5 * (lo[1] + hi[1])) < 0.061
            if not sub.any():
                continue
            m[:2] += basis @ (0.5 * (lo + hi))
            m[2] = np.median(q[sub, 2])
            s = 1.36 - 0.07 / long**0.5 - np.linalg.norm(m - prior) * 1.6 - 3.0 * wide
            pool.append((s, m, axis))
    if not pool:
        return None
    return max(pool, key=lambda x: x[0])


def front(cloud, prior, d, yaw):
    small = d.span < 0.182
    gap = 0.5 * max(0.103, d.span)
    u = cloud[abs(cloud[:, 2] - prior[2]) < 0.144]
    color = getattr(d, 'colors', None)
    if len(u) < 70 or color is None:
        return None
    score = response(u[:, 4:7], color)
    proposals = []
    for pts in shapes_components(u[score > 0.185, :3], 0.014):
        if len(pts) < 54:
            continue
        rank = np.linalg.eigh(np.cov(pts[:, :2].T))[1][:, -1]
        if rank[1] < 0.0:
            rank = -rank
        phi = np.arctan2(-rank[0], rank[1])
        if abs(phi - yaw) > 0.58:
            phi = yaw
        unit = balance_yawmat(phi)
        local = (pts - prior) @ unit
        lo, hi = np.percentile(local, [2, 98], axis=0)
        dx, dy, dz = hi - lo
        if not (0.025 < dy < 3.4 * gap and dx < 0.207 and 0.005 < dz < 0.352):
            continue
        mid = 0.5 * (lo + hi)
        mid[2] = 0.0
        depth = 0.032 if small else 0.054
        mid[0] = np.clip(mid[0], lo[0] + depth - 0.008, lo[0] + depth + 0.029)
        estimate = prior + unit @ mid
        cost = 1.26 + 0.31 * min(1.0, np.sqrt(len(pts) / 640.0)) - 1.65 * np.linalg.norm(mid[:2])
        cost -= 0.6 * abs(dy - 2 * gap) / gap + 0.2 * abs(phi - yaw)
        proposals.append((cost, estimate, phi, np.clip(dy * 0.5, gap - 0.014, gap + 0.014)))
    if not proposals:
        return None
    return max(proposals, key=lambda x: x[0])


def repeated_faces(cloud, prior, angle, refine=False):
    # A row of small packages below an overhang. Repeated horizontal
    # stripes provide the direction of the shelf as well as a bearing.
    r, g, b = cloud[:, 4:7].T
    use = (r > 1.45 * g + 2) & (r > 1.39 * b + 3) & (cloud[:, 2] > 0.235) & (cloud[:, 2] < 0.497)
    rows = []
    for q in shapes_components(cloud[use, :3], 0.014, 1):
        if len(q) < 38:
            continue
        lo, hi = np.percentile(q, [4, 96], axis=0)
        if 0.036 < hi[1] - lo[1] < 0.183 and hi[0] - lo[0] < 0.136:
            rows.append(0.5 * (lo + hi))
    if not rows:
        return
    slopes = []
    for i, u in enumerate(rows):
        for v in rows[:i]:
            dx, dy, dz = u - v
            if abs(dy) > 0.195 and abs(dz) < 0.094:
                slopes.append(np.arctan(-dx / dy))
    if not refine:
        if not slopes:
            return
        angle = np.clip(np.median(slopes), -0.45, 0.45)
    unit = balance_yawmat(angle)

    def cost(q):
        u = (q - prior) @ unit
        v = u[1] if refine else 0.90 * ((q @ unit)[1] - 0.015) + 0.10 * u[1]
        return abs(v) + 0.36 * abs(u[0] + 0.032) + 0.14 * abs(u[2])

    center = min(rows, key=cost)
    if cost(center) > (0.10 if refine else 0.31):
        return
    p = center + 0.032 * unit[:, 0]
    p[2] = np.clip(p[2] - 0.029, 0.303, 0.39)
    return p, angle


def locate_low(g):
    d = g.d
    two = len(d.active) == 2
    p, ang, score = g.look()
    theta = np.clip(ang, -0.61, 0.61)
    center = mix(d.target, p, 0.67 * np.clip((score - 0.14) / 0.19, 0.0, 1.0))
    guess = center.copy()
    whole = None
    expose = stereo_expose
    pad = two and d.span > 0.19
    if pad:
        seam = upholstery_seam
        first = expose(g.b, g.ob, g.image, d.pitch)
    if not two:
        rail_center = wirebar_center
        ahead = expose(g.b, g.ob, g.image, d.pitch)
        whole = rail_center(ahead, d, d.target)
        if whole is not None:
            guess = whole[1].copy()
    half = float(np.clip(d.span * 0.51, 0.052, 0.174))
    g.tight_shelf = False
    for j in range(2):
        pair = yield from g.scan(guess, 0.306, -0.052 if j else 0.033)
        cloud = stereo_points(*pair, guess, 0.287 if j else 0.453)
        if not two:
            if j == 0 and whole is None:
                for v in pair:
                    whole = rail_center(v, d, guess)
                    if whole is not None:
                        break
                if whole is None:
                    fragments = wirebar_fragments
                    whole = fragments([ahead, *pair], d, d.target)
                    if whole is not None:
                        g.log.append(('reconstruct', g.steps, whole[0], *whole[1], whole[2]))
            row = end_bar(cloud, guess, d)
            if row is not None and row[0] > 0.14:
                s, c, a = row
                yaw = np.arctan2(-a[0], a[1])
                yaw = (yaw + np.pi * 0.5) % np.pi - np.pi * 0.5
                g.log.append(('bridge', g.steps, *c, yaw, s))
                if np.linalg.norm(c - guess) < (0.134 if j else 0.415):
                    guess = c.copy()
                    theta = yaw
            if whole is not None:
                if not j:
                    conf, p0, theta = whole
                    guess = p0.copy()
                    g.log.append(('wire', g.steps, *guess, theta, conf))
                else:
                    # The handle may be cropped at the second exposure.
                    # Refine only the component perpendicular to the rail.
                    u = balance_yawmat(np.clip(-d.offset, 0.0, 0.41))[:2, 0]
                    guess[:2] = near + u * np.clip((guess[:2] - near) @ u, -0.032, 0.032)
        else:
            row = front(cloud, guess, d, theta)
            if pad:
                candidates = [c for v in [first, *pair] if (c := seam(v)) is not None and c[0] > 0.68]
                if candidates:
                    choice = max(candidates, key=lambda u: u[0])
                    quality, xy, phi = choice
                    agree = [np.r_[p, a] for score, p, a in candidates if np.linalg.norm(p - xy) < 0.043]
                    x, y, ang = np.median(agree, axis=0)
                    pos = np.r_[x, y, d.target[2]]
                    g.log.append(('seam', g.steps, *pos, ang, quality))
                    row = (2.0, pos, ang, 0.17)
                    guess = pos.copy()
            rowset = None
            if d.span < 0.182 and (not j or g.tight_shelf):
                rowset = repeated_faces(cloud, guess, theta, bool(j))
            if rowset is not None:
                p0, theta = rowset
                if j:
                    p0 = guess + np.clip(p0 - guess, -0.018, 0.018)
                guess = p0
                g.tight_shelf = True
                g.log.append(('shelfrange', g.steps, *guess, theta))
            elif g.tight_shelf:
                pass
            elif row is not None and row[0] > 0.16:
                s, c, a, w = row
                g.log.append(('lowface', g.steps, *c, a, w, s))
                if np.linalg.norm(c - guess) < (0.101 if j else 0.375):
                    guess = c.copy()
                    theta = a
                    half = w
            elif not j:
                measure_form, fit_center = forms_measure_form, forms_fit_center
                sol, extra, a = measure_form(d, pair, prior=guess)
                c, yaw, s, kind = fit_center(d, sol, extra, a, prior=guess)
                if s > 0.63 and np.linalg.norm(c - guess) < 0.28:
                    guess = c
                    theta = yaw
        if j:
            break
        h = d.active[0]
        if not two:
            theta += np.clip(d.offset, -0.46, 0.46)
            if abs(theta) > 1.1:
                theta = 0.0
        theta = np.clip(theta, -0.84, 0.84)
        near = (
            np.array([getattr(g, 'low_range', 0.366), 0.0]) if two else np.r_[0.335, 0.208 * balance_SIDES[h]]
        )
        if pad:
            near[0] = 0.359
        if g.tight_shelf:
            near[0] = 0.49
        delta = guess[:2] - balance_yawmat(theta)[:2, :2] @ near
        if two and half > 0.095:
            # Clear a low support beside the feet before the forward step.
            q = action_folded()
            q[servo_ARM] = action_symmetric([0.19, 0.18, 0.12, 1.94, 0.0, 0.0, 0.0])
            yield from g.joints(q, 55)
        path = yield from g.walk_to(delta, theta, True)
        if pad:
            first = expose(g.b, g.ob, g.image, d.pitch)
        if g.tight_shelf and getattr(g, 'grocery_views', None):
            basket = grocerail_basket
            dest = basket(g.grocery_views, path)
            if dest is not None:
                g.grocer, quality = dest
                g.log.append(('cart_view', g.steps, *g.grocer, quality))
        guess[:2] = balance_yawmat(-path[2])[:2, :2] @ (guess[:2] - path[:2])
        theta -= path[2]
    guess[:2] = near + np.clip(guess[:2] - near, [-0.046, -0.067], [0.047, 0.067])
    guess[2] = np.clip(guess[2], d.target[2] - 0.048, d.target[2] + 0.048)
    if two and half > 0.095:
        guess[2] -= 0.019
    g.log.append(('low', g.steps, *guess, theta, half))
    return guess, float(np.clip(theta, -0.219, 0.219)), half


# A loop over object interactions inferred from language and training feedback.
def rotate2(a, t):
    return balance_yawmat(t)[:2, :2] @ a[:2]


def wrap(t):
    return float(np.arctan2(np.sin(t), np.cos(t)))


def advance_hint(g, d, a, z):
    # The next contact is relative to a released hand in the turning frame.
    # No action, measured trajectory or demonstration timestamp is used.
    start = g.last_center
    pending = wrap(a.base[2] - g.last_heading)
    advance = pending
    v = z.relative_next.copy()
    if planar(a):
        if a.level_motion > 0.79:
            pending = 0.0
            start = np.r_[np.clip(a.exit[0], 0.28, 0.56), np.clip(a.exit[1], -0.29, 0.29), a.exit[2]]
        else:
            pending = wrap(a.base[2])
            start = g.panel + np.r_[a.net[:2], 0.0]
    x = start[:2] + rotate2(v, pending)
    p = np.r_[x, z.relative[2]]
    nominal = wrap(pending + v[3])
    if planar(a) and planar(z) and a.level_motion < 0.79 and a.sweep[1] * z.sweep[1] < 0.0:
        # Paired leaves. The unopened grip is near the first one's starting point.
        p[:2] = g.panel[:2] + [0.0, 0.124 * balance_SIDES[z.active[0]]]
        nominal = 0.0
    elif planar(a) and abs(a.sweep[1]) < 0.085 and a.sweep[0] < 0.0:
        # A just-opened slider exposes a strip of support before its housing.
        p[:2] = g.panel[:2] + [-0.075, 0.021 * balance_SIDES[z.active[0]]]
        nominal = 0.0
    if not np.isfinite(p).all():
        raise ValueError('Geometric hint')
    return p, nominal


def sequence_goals_subgoal(d, i, p, yaw):
    a = d.effects[i]
    rel = a.relative.copy()
    if not i:
        return d
    # Use the contact orientation relative to nearby lines rather than the
    # generally much noisier change in heading since the preceding release.
    shift = float(getattr(a, 'take_offset', 0.0))
    shift = (shift + np.pi / 4) % (np.pi * 0.5) - np.pi / 4
    offset = np.clip(0.83 * shift + 0.17 * np.clip(yaw, -0.54, 0.54), -0.55, 0.55)
    return SimpleNamespace(
        target=p,
        rel=rel,
        offset=offset,
        pitch=d.pitch,
        axis_quality=0.88,
        span=a.spread,
        pose=a.pose,
        hand=a.hand,
        grasp=a.grasp,
        active=a.active,
        colors=getattr(a, 'tint', None),
        kernel=getattr(a, 'take', None),
        confidence=getattr(a, 'take_quality', 0.35),
        maxrise=a.rise,
        effects=d.effects[i:],
    )


def sequence_goals_recompose(g):
    # Make room around the torso while bringing the hands back from a release.
    g.stage = 'reset'
    g.force[:] = 0.0
    q = action_folded()
    q[servo_ARM] = action_symmetric([0.16, 0.36, 0.0, -0.78, 0.0, 0.0, 0.0])
    yield from g.joints(q, 89, tilt=(0.0, 0.0), alt=0.746, com=servo_STAND[3])
    yield from g.joints(action_folded(), 78)
    g.pad = CAGE
    yield from g.wait(18, True)


class Sequence(Delivery):
    def walk_to(self, *args, **kw):
        shift = yield from super().walk_to(*args, **kw)
        if getattr(self, 'room', None) is not None:
            track = warehouse_track
            self.room = track(self.room, shift)
        self.ledge = transform(getattr(self, 'ledge', None), shift)
        if getattr(self, 'cached', None) is not None:
            self.cached[:2] = rotate2(self.cached[:2] - shift[:2], -shift[2])
        if getattr(self, 'receiver', None) is not None:
            self.receiver[:2] = rotate2(self.receiver[:2] - shift[:2], -shift[2])
        return shift

    def change_view(self, d, yaw):
        p = d.target.copy()
        aim = float(np.arctan2(p[1], p[0]))
        distance = np.linalg.norm(p[:2])
        if (abs(aim) < 0.98 and distance < 1.09) or distance < 0.162:
            return
        turn = aim
        if abs(aim) < 0.60:
            turn = 0.72 * aim
        arm = d.active[0]
        if len(d.active) == 1 and abs(aim) > 1.1:
            turn -= balance_SIDES[arm] * 0.21
        turn = wrap(turn)
        move = p[:2] - rotate2(np.r_[np.clip(distance, 0.54, 0.78), 0.0], aim)
        if distance < 0.5 and p[0] > 0.15:
            move = np.array([min(-0.083, move[0]), 0.0])
        if abs(turn) > 0.87 and np.linalg.norm(move) > 0.12:
            yield from self.walk_to([0.0, 0.0], turn)
            move = rotate2(move, -turn)
            p[:2] = rotate2(p, -turn)
            yaw = wrap(yaw - turn)
            turn = 0.0
        travelled = yield from self.walk_to(move, turn, True)
        p[:2] = rotate2(p[:2] - travelled[:2], -travelled[2])
        d.target = p
        if abs(d.offset) > 0.75:
            d.offset = np.clip(wrap(yaw - travelled[2]), -0.64, 0.64)
        self.log.append(('face', self.steps, *p))

    def proceed(self):
        root = self.d
        remember = relay_remember
        self.cached = remember(self, root)
        p = root.target.copy()
        prev = None
        yaw = root.offset
        cupboard, intermediate, retrieve_from = recess_cupboard, recess_intermediate, recess_retrieve_from
        for j, a in enumerate(root.effects):
            if self.steps > 8580:
                break
            if (
                j == 1
                and planar(prev)
                and prev.level_motion > 0.79
                and prev.level_fraction > 0.655
                and all(len(x.active) == 1 for x in root.effects[1:])
            ):
                checkout = caddy_checkout
                yield from checkout(self, root)
                self.d = root
                return
            if j and cupboard(prev) and not planar(a) and abs(root.hand[root.active[0], 2, 2]) > 0.75:
                if intermediate(a, root.effects[j + 1 :]):
                    continue
                yield from sequence_goals_recompose(self)
                d = self.d = sequence_goals_subgoal(root, j, a.relative.copy(), 0.0)
                self.ledge = None
                self.receiver = None
                self.room = None
                self.quick = False
                self.geometric = None
                self.pick_turn = 0.0
                self.hoisted = None
                self.log.append(('inside', self.steps, j, *self.panel))
                enter = inner_enter
                self.entry_source = root
                yield from enter(self, d, np.sign(prev.sweep[1]))
                self.entry_source = None
                prev = a
                continue
            if j:
                p, yaw = advance_hint(self, self.d, prev, a)
                if self.cached is not None:
                    p = self.last_center.copy()
                    p[2] = self.cached[2] - 0.072
                    self.cached = None
                else:
                    yield from sequence_goals_recompose(self)
            d = self.d = sequence_goals_subgoal(root, j, p, yaw)
            d.paired = bool(
                j
                and planar(a)
                and planar(prev)
                and a.sweep[1] * prev.sweep[1] < 0.0
                and prev.level_motion < 0.79
            )
            d.exposed = bool(j and planar(prev) and abs(prev.sweep[1]) < 0.085 and prev.sweep[0] < 0.0)
            self.last_center = d.rel.copy()
            self.last_heading = 0.0
            self.pick_turn = float(d.offset)
            self.travel_delta = np.zeros(3)
            self.gripped = False
            self.log.append(('objective', self.steps, j, *p, float(yaw)))
            yield from self.change_view(d, yaw)
            self.ledge = None
            self.nested = bool(
                j and len(d.active) == 2 and not planar(prev) and len(prev.active) == 1 and a.move > 3.5
            )
            blind_turn = (
                j
                and len(d.active) == 2
                and a.move > 3.5
                and abs(a.base[2]) > 1.91
                and np.linalg.norm(d.target[:2]) < 0.80
            )
            if self.image is None:
                yield from self.wait(12, True)
            if (
                not planar(a)
                and self.cached is None
                and not blind_turn
                and not getattr(self, 'foot_control', False)
            ):
                yield from plan_ahead(self, d, a)
            if (
                not j
                and len(d.effects) > 3
                and all(len(x.active) == 1 for x in d.effects[:-2])
                and len(d.effects[-2].active) == 2
                and planar(d.effects[-1])
            ):
                assemble, ship = stock_assemble, stock_ship
                start = yield from self.align_for_reach()
                box = yield from assemble(self, root, start)
                yield from ship(self, root, box)
                self.d = root
                return
            yield from self.interact(d, a)
            prev = a
        self.d = root

    def interact(self, d, a):
        if planar(a):
            yield from self.horizontal(a)
        elif d.target[2] < 0.47 and d.maxrise > 0.228:
            anchor, turn, half = yield from locate_low(self)
            h = d.active[0]
            if len(d.active) == 1:
                p, R = yield from down_single(
                    self,
                    h,
                    anchor,
                    d.hand[h],
                    alt=0.54166,
                    lean=0.76587,
                    waist=0.04963,
                    dx=-0.00311,
                    dz=-0.02751,
                    offset=0.01158,
                    open0=0.33092,
                    draw=0.01809,
                    spin=0.24336,
                    tilt=0.18008,
                )
                yield from self.transfer(a, p, R, (h,))
            else:
                if half < 0.096:
                    turn = 0.0
                    half = 0.057
                    x_reach = anchor[0]
                    anchor[0] = np.clip(anchor[0], 0.333, 0.371) + 0.017
                    anchor[1] = np.clip(anchor[1], -0.008, 0.008)
                    kw = dict(
                        alt=0.595453,
                        tilt=0.821943,
                        waist=0.169075,
                        press=19.91367,
                        inset=0.002,
                        dx=0.015481,
                        up=0.0214,
                        draw=0.035565,
                        upper=1.140743,
                        pitch=0.896337,
                        roll=-0.113405,
                        crush=-0.005539,
                        pre=0.028565,
                        trim=0.00367,
                        extract=0.180605,
                        az=0.032315,
                        fingers=np.r_[-0.252693, 0.178641, 1.070417, -0.735907, -0.2281, -0.735907, -0.2281],
                        bank=0.154862,
                        carry_pitch=-0.167169,
                        change=0.87398,
                        standoff=0.268721,
                    )
                    if self.tight_shelf:
                        half = 0.058
                        anchor[0] = np.clip(x_reach, 0.474, 0.506)
                        kw = dict(
                            alt=0.549612,
                            tilt=0.719316,
                            waist=-0.131173,
                            press=13.57381,
                            inset=0.01923,
                            dx=-0.005188,
                            up=0.002364,
                            draw=-0.009422,
                            upper=0.993281,
                            pitch=0.880193,
                            roll=-0.099168,
                            crush=0.010508,
                            pre=0.049233,
                            trim=-0.003062,
                            extract=0.248774,
                            az=0.031571,
                            fingers=np.r_[-0.10031, 0.159742, 0.0, -0.080959, -0.13919, -0.080959, -0.13919],
                            bank=-0.193001,
                            carry_pitch=-0.388585,
                            change=0.984824,
                            standoff=0.291,
                            extend=0.175752,
                            pad=0.013856,
                            arc=0.007592,
                            opening=-0.27058,
                        )
                        # The red band can disappear under a shelf edge. Measure the
                        # bearing from the image, anchor the grip by the shelf height.
                        options = dict(
                            getattr(
                                self,
                                'edge_motion',
                                dict(
                                    carry_pitch=0.22,
                                    canted=-0.15,
                                    change=1.2,
                                    standoff=0.382,
                                    extract=0.082,
                                    draw=0.016,
                                    retreat=0.242,
                                    drop=0.056,
                                    level=0.345,
                                    pitch=0.702,
                                    opening=-0.2,
                                    roll=0.0,
                                    extend=0.168,
                                    bank=-0.08,
                                    pad=0.031,
                                    press=16.5,
                                    inset=0.008,
                                    crush=0.005,
                                    upper=1.021,
                                    up=0.0,
                                ),
                            )
                        )
                        # On a short trip to the basket the nearer side
                        # can meet its handle before we have room to lift.
                        # Allow the wrists to stay forward during the rise.
                        if not hasattr(self, 'edge_motion') and (
                            not hasattr(self, 'grocer') or self.grocer[1] < 2.05
                        ):
                            options.update(draw=-0.013, level=0.331, roll=-0.045, dx=0.002, centre=-0.005)
                        anchor[2] = options.pop('level', 0.321)
                        if 'spacing' in options:
                            half = options.pop('spacing')
                        if 'project' in options:
                            anchor[0] = options.pop('project')
                        anchor[1] += options.pop('centre', 0.0)
                        kw.update(options)
                    alignment = brace_alignment
                    self.carry_R = alignment(turn, roll=kw['bank'], pitch=kw['carry_pitch'])[1]
                else:
                    # The first bearing is more stable than the foreshortened
                    # axis seen immediately above a thin upright load.
                    turn = 0.0
                    half = 0.149
                    # Keep a little slack in the elbows at the far edge of the squat.
                    opt = dict(
                        getattr(
                            self,
                            'cushion_motion',
                            dict(dx=0.038, press=5.2, inset=0.001, crush=0.001, half=0.164),
                        )
                    )
                    half = opt.pop('half', 0.169)
                    anchor[0] = np.clip(anchor[0], 0.328, 0.394)
                    anchor[2] = opt.pop('z', 0.277)
                    anchor[1] = np.clip(anchor[1], -0.008, 0.008)
                    self.padded_low = True
                    kw = dict(
                        alt=0.57707,
                        tilt=0.936482,
                        waist=0.157398,
                        press=32.958187,
                        inset=0.008038,
                        dx=0.029535,
                        up=-0.028355,
                        draw=0.058415,
                        upper=1.015816,
                        pitch=0.102025,
                        roll=0.071568,
                        crush=0.006497,
                        pre=0.099845,
                        trim=0.002303,
                        fingers=np.r_[
                            -0.209089, 0.808658, 0.532316, -0.869192, -1.351163, -0.869192, -1.351163
                        ],
                        bank=-0.07901,
                        carry_pitch=-0.172263,
                        change=0.748035,
                        standoff=0.323521,
                    )
                    kw.update(opt)
                    alignment = brace_alignment
                    self.carry_R = alignment(turn, roll=kw['bank'], pitch=kw['carry_pitch'])[1]
                final, gap = yield from down_pair(self, anchor, turn, half, **kw)
                if getattr(self, 'padded_low', False):
                    armchair = upholstery_armchair
                    yield from armchair(self, d.active)
                elif getattr(self, 'shelf_step', 0.0):
                    carry = grocerail_carry
                    yield from carry(self, anchor, gap)
                else:
                    yield from self.transfer(a, anchor, None, d.active, box=(gap, turn, final[2] - anchor[2]))
        elif len(d.active) == 2 and d.span > 0.26 and d.maxrise > 0.065:
            yield from self.bilateral()
        else:
            yield from self.one_hand()


# Choose an opposing grasp for a large load.
def grasp_pair_shape(base=0.92, tip=1.3, thumb=0.70, end=0.70, spread=0.0):
    return np.asarray([spread, thumb, end, -base, -tip, -base, -tip], float)


def grasp_pair_pair(g, p, phi, half, rise, kind, **kw):
    active = (0, 1)
    b = g.b
    x = kw.get('x', 0.02)
    z = kw.get('z', 0.0)
    alpha = kw.get('pitch', 0.0)
    roll = kw.get('roll', 0.0)
    wrist = kw.get('wrist', 0.0)
    pinch = kw.get('press', 19.0)
    offset = kw.get('offset', 0.04)
    draw = kw.get('draw', -0.024)
    lean = kw.get('lean', 0.11)
    into = kind == 'rim'
    top = kind in ('rim', 'slot')
    support = kw.get('support', 0.0)
    end = grasp_pair_shape(*kw.get('grip', ()))
    start = grasp_pair_shape(*kw['open']) if 'open' in kw else end.copy()
    closed, R = brace_alignment(phi, roll=roll, pitch=alpha, wrist=wrist, fingers=end)
    wide = balance_SIDES[:, None] * start
    g.pad = servo_PAD
    q = action_folded()
    q[servo_ARM] = action_symmetric([-0.33, 0.52, -0.13, 0.26, -0.08, 0.0, 0.13])
    q[14] = 0.26
    q[servo_HAND] = wide
    yield from g.compact_start(active, q)
    Y = balance_yawmat(phi)
    # Define targets at the wrist instead of relative to a rotating fist.
    def at(u, gap):
        return action_lateral(u, gap, phi) + (R @ servo_PAD[:, :, None])[:, :, 0]

    center = p + Y @ [x, 0.0, z]
    g.stage = 'reach'
    tilt = (lean, 0.0)
    above = center.copy()
    above[2] += kw.get('pre', 0.0)
    around = half + offset + kw.get('away', 0.0 if into else 0.133)
    init = b.q.copy()
    q = b.aim(q, at(above, around), R, active=active, tilt=tilt, iters=34)
    b.q[:] = init
    yield from g.joints(q, 116, tilt=tilt)
    if abs(above[2] - center[2]) > 0.001 or into:
        g.stage = 'lower'
        yield from g.reach(at(center, around), R, 75, active)
        yield from g.wait(10)
    g.stage = 'grip'
    F = -balance_SIDES[:, None] * pinch * Y[:, 1]
    gap = half + offset
    pos = at(center, gap)
    yield from g.reach(pos, R, 64, active, grip=closed, force=F)
    yield from g.wait(19)
    g.stage = 'lift'
    lift = pos + [draw, 0.0, rise]
    yield from g.reach(lift, R, 84, active, force=F + [0.0, 0.0, support])
    g.stage = 'hold'
    yield from g.wait(82)
    if into:

        def effort():
            delta = g.ob[:43] - g.last[:215:5]
            return np.linalg.norm(delta[servo_HAND], axis=1), np.linalg.norm(delta[servo_ARM], axis=1)

        def held():
            fingers, arms = effort()
            g.log.append(('rim_hold', g.steps, *fingers, *arms))
            return bool(np.all((fingers > 0.036) | (arms > 0.018)))

        for shift, dz, dx in ((0.009, -0.011, -0.013), (-0.007, -0.018, 0.009)):
            if held():
                break
            # Put any remaining edge back on the support before resetting the
            # opposing hooks. Probe at a different lateral gap and insertion depth.
            g.stage = 'reseat'
            yield from g.reach(pos + [0.0, 0.0, 0.008], R, 79, active, force=F)
            yield from g.reach(pos + [0.0, 0.0, 0.023], R, 36, active, grip=wide, force=np.zeros((2, 3)))
            high = at(center + [dx, 0.0, 0.10], gap + shift)
            yield from g.reach(high, R, 47, active)
            pos = at(center + [dx, 0.0, dz], gap + shift)
            yield from g.reach(pos, R, 69, active)
            g.stage = 'grip'
            yield from g.reach(pos, R, 52, active, grip=closed, force=F)
            yield from g.wait(17)
            g.stage = 'lift'
            lift = pos + [draw * 0.45, 0.0, rise]
            yield from g.reach(lift, R, 103, active, force=F)
            g.stage = 'hold'
            yield from g.wait(34)
        if not held():
            g.stage = 'release'
            yield from g.reach(pos + [0.0, 0.0, 0.013], R, 83, active, force=F)
            yield from g.reach(pos + [0.0, 0.0, 0.04], R, 36, active, grip=wide, force=np.zeros((2, 3)))
            yield from g.reach(above[None, :] + at(np.zeros(3), gap), R, 68, active)
            g.rim_empty = True
    g.carry_R = R
    g.pair_info = SimpleNamespace(grip=wide, gap=gap, into=into, wrist=center, draw=draw, R=R)
    return pos, lift, R, half - 0.0275


def kinds():
    return {
        'straight': dict(x=-0.116, z=0.0, offset=0.013, grip=(0.03, 0.10, 1.02, 1.69, 0.90), wrist=-0.13),
        'corner': dict(x=-0.101, z=0.0, offset=0.058, grip=(1.49, 0.11, 1.0, 1.62, 0.27)),
        'tip': dict(x=-0.125, z=0.0, offset=0.025, grip=(0.14, 1.51, 0.96, 1.55, 0.2)),
        'hook': dict(x=-0.021, z=0.039, offset=0.05, pitch=1.46, grip=(1.51, 0.18, 1.0, 1.63, 0.07)),
        'scoop': dict(
            x=0.0,
            z=0.051,
            offset=0.044,
            pitch=1.49,
            grip=(1.02, 0.56, 1.0, 1.62, 0.15),
            open=(1.49, 0.0, 1.0, 1.61, 0.15),
        ),
        'slot': dict(x=-0.005, z=0.18, offset=0.044, pitch=1.54, grip=(1.53, 0.04, 1.0, 1.72, 0.0)),
        'rim': dict(
            x=-0.064,
            z=0.164,
            pre=0.192,
            offset=0.042,
            pitch=1.51,
            roll=-0.066,
            lean=0.297,
            grip=(1.15, 0.35, 0.02, 0.39, 0.1),
            open=(0.02, 0.0, -0.31, 0.035, 0.1),
            press=1.0,
        ),
        'bent': dict(x=-0.107, z=0.007, offset=0.033, grip=(0.91, 1.53, 0.67, 0.65, 0.12)),
    }


# One frozen instruction-conditioned set of coefficients.
TOKEN = re.compile('[a-z0-9]+')


def words(text):
    w = TOKEN.findall(text.lower())
    return w + [a + ' ' + b for a, b in zip(w, w[1:])]


def forms_directions(im):
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype('f')
    y = cv2.GaussianBlur(y, (5, 5), 0.86)
    dx = cv2.Sobel(y, -1, 1, 0, scale=0.125)
    dy = cv2.Sobel(y, -1, 0, 1, scale=0.125)
    u = dx * dx + dy * dy
    mass = u / (24.0 + u + 0.42 * cv2.blur(u, (25, 25)))
    field = np.stack(
        [dx * dx / (u + 0.1) * mass, dy * dy / (u + 0.1) * mass, dx * dy / (u + 0.1) * mass, mass], -1
    )
    return 1.6 * cv2.GaussianBlur(field, (7, 7), 1.32) + 1.8 * cv2.GaussianBlur(field, (23, 23), 4.7)


def camera(eye, r, pitch):
    a, f = sight_axes(r, pitch)
    A = np.array([[f, 0.0, 319.5], [0.0, f, 239.5], [0.0, 0.0, 1.0]]) @ a.T
    return np.c_[A, -A @ eye]


SAMPLES = (np.arange(14, dtype='f') + 0.5) / 14
WEIGHTS = np.array([1.07, 1.22, 1.22, 1.35, 0.74, 0.74, 0.68], 'f')


def form_points(poses):
    x, y, a, w, d, lo, hi = poses.T
    c = np.cos(a)[:, None]
    s = np.sin(a)[:, None]
    dx = d[:, None] * np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5], 'f')
    dy = w[:, None] * np.array([0.5, -0.5, 0.5, -0.5, 0.5, -0.5], 'f')
    P = np.empty((len(x), 6, 3), 'f')
    P[:, :, 0] = x[:, None] + c * dx - s * dy
    P[:, :, 1] = y[:, None] + s * dx + c * dy
    P[:, :2, 2] = lo[:, None]
    P[:, 2:, 2] = hi[:, None]
    return P


def forms_measure(P, field, A):
    h = P @ A[:, :3].T + A[:, 3]
    pix = h[:, :, :2] / np.maximum(0.024, h[:, :, 2:])
    origin = pix[:, START]
    disp = pix[:, END] - origin
    uv = origin[:, :, None] + SAMPLES[None, None, :, None] * disp[:, :, None]
    values = cv2.remap(field, uv.reshape(len(P), -1, 2), None, cv2.INTER_LINEAR).reshape(len(P), 7, -1, 4)
    near = (uv[:, :, :, 0] >= 3) & (uv[:, :, :, 0] < 637) & (uv[:, :, :, 1] >= 3) & (uv[:, :, :, 1] < 477)
    u, v = disp.transpose(2, 0, 1)
    length = u * u + v * v
    dx, dy, dxy, anydir = values.sum(2).transpose(2, 0, 1)
    response = (v * v * dx + u * u * dy - 2 * u * v * dxy) / np.maximum(16.0, length) + 0.085 * anydir
    cnt = near.sum(2)
    reliable = np.minimum(1.0, length / 540.0)
    line = np.clip(response / np.maximum(4.0, cnt), 0.0, 2.1)
    # Prefer hypotheses consistent with many visible edges over one strong seam.
    utility = (0.78 * line + 0.22 * np.minimum(1.0, line * 1.83)) * reliable
    weight = cnt * WEIGHTS
    covered = weight.sum(1)
    fused = (weight * utility).sum(1) / np.maximum(42.0, covered)
    return np.where(h[:, :, 2].min(1) > 0.036, fused * np.minimum(1.0, 0.60 + 0.0054 * covered), 0.0)


class Form:
    def __init__(self, d, shots, prior=None, extent=0.47, adaptive=True):
        self.d = d
        self.prior = prior = d.target.copy() if prior is None else prior
        self.near = extent < 0.27
        self.views = []
        self.ridges = []
        self.parts = []
        self.yaws = []
        self.quality = []
        self.marks = []
        self.step = [0.10, 0.06, 0.19]
        self.adaptive = adaptive
        original = dimensions(d)
        self.dim = getattr(d, 'form', original).copy()
        if self.dim[0] <= 0.0:
            self.dim = original
        for v in shots:
            theta, q = heading(v.rgb, v.r, v.pitch)
            if q < 0.16:
                theta = 0.0
            self.yaws.append(theta)
            self.quality.append(q)
            self.views.append((forms_directions(v.rgb), camera(v.eye, v.r, v.pitch).astype('f')))
            a = lines(v.rgb, v.r, v.pitch)
            if a is not None:
                self.ridges.append(upright_lines(a, v.eye))
                dim = self.dim
                side = pairs(
                    v.rgb, v.eye, v.r, v.pitch, prior, theta, dim[0], dim[3] - dim[2], dim[1], meta=True
                )
                self.parts.append(candidates(a, v.eye, prior, theta, dim, side))
            if d.kernel is not None:
                p, s = match(v.rgb, v.eye, v.r, v.pitch, prior, theta, d.kernel, extent=extent)
                self.marks.append([p[0], p[1], theta, s])
        self.theta = theta = float(np.average(self.yaws, weights=0.05 + np.array(self.quality)))
        # A second range estimate uses only the opposing finger span.
        self.default = original
        self.width = np.clip(0.5 * (original[0] + self.dim[0]), 0.05, 0.50)
        c = np.r_[prior[:2], theta]
        self.parts.append(c[None, :])
        self.find = None
        if self.marks:
            m = np.array(self.marks)
            self.parts.append(m[:, :3])
            self.find = m[np.argmax(m[:, 3])]

    def evaluate(self, poses):
        if len(poses) > 1800:
            return np.concatenate(
                [self.evaluate(part) for part in np.array_split(poses, int(np.ceil(len(poses) / 1800)))]
            )
        v = form_points(poses)
        response = np.mean([forms_measure(v, *view) for view in self.views], axis=0)
        diff = poses[:, :2] - self.prior[:2]
        offset = poses[:, 2] - self.theta
        penalty = (0.80 if self.near else 0.14) * np.sum(diff**2, axis=1) + 0.16 * offset**2
        if self.find is not None:
            # Cross-check the visible face against the grip-point contrast.
            drift = poses[:, :2] - self.find[:2]
            coverage = np.clip((self.find[3] - 0.23) / 0.31, 0.0, 1.0)
            penalty += coverage * 0.245 * (1.0 - np.exp(-np.sum(drift * drift, axis=1) / 0.036))
        if self.adaptive:
            dims = poses[:, 3:]
            residual = (dims - self.dim) / [0.032, 0.084, 0.06, 0.041]
            penalty += 0.022 * (residual**2).sum(1)
        return response - penalty

    def select(self, metadata=False):
        dim = self.dim
        options = np.vstack(self.parts)
        gap = np.linalg.norm(options[:, :2] - self.prior[:2], axis=1)
        ok = (gap < (0.165 if self.near else 0.613)) & (abs(options[:, 2]) < 1.11)
        options = options[ok]
        if not len(options):
            return None
        keys = np.rint(options / [0.009, 0.009, 0.035]).astype('i')
        options = options[np.unique(keys, axis=0, return_index=True)[1]]
        poses = np.c_[options, np.broadcast_to(dim, (len(options), 4))].astype('f')
        if self.adaptive and len(self.ridges) > 1:
            taps = hypotheses(self.ridges, self.prior, self.theta, dim)
            if taps is not None and len(taps):
                keep = np.linalg.norm(taps[:, :2] - self.prior[:2], axis=1) < (0.155 if self.near else 0.6)
                poses = np.vstack((poses, taps[keep]))
        votes = self.evaluate(poses)
        around = np.indices((3, 3, 3)).reshape(3, -1).T - 1
        for count, rad in ((14, 0.031), (10, 0.016), (7, 0.0085), (5, 0.004), (4, 0.002)):
            order = np.argsort(-votes)[: count * 12]
            old = poses[order]
            bins = np.rint(old[:, :3] / [rad * 1.12, rad * 1.12, rad * 3.8]).astype('i')
            unique = np.sort(np.unique(bins, axis=0, return_index=True)[1])[:count]
            base = old[unique]
            reach = np.array([rad, rad, rad * 3.45], dtype='f')
            moves = np.zeros((27, 7), 'f')
            moves[:, :3] = around * reach
            if self.adaptive:
                flex = np.zeros((14, 7), 'f')
                flex[:8, 3:] = np.vstack((np.eye(4), -np.eye(4))) * [
                    rad * 0.74,
                    rad * 1.28,
                    1.12 * rad,
                    0.67 * rad,
                ]
                flex[8:, :] = rad * np.array(
                    [
                        [1, 0, 0, 0, 2, 0, 0],
                        [-1, 0, 0, 0, -2, 0, 0],
                        [0, 0, 0, -1, 0, 1, 0],
                        [0, 0, 0, 1, 0, -1, 0],
                        [0.8, 0, 0, 0, 0, -1, -0.6],
                        [-0.8, 0, 0, 0, 0, 1, 0.6],
                    ]
                )
                moves = np.vstack((moves, flex))
            poses = (base[:, None, :] + moves).reshape(-1, 7)
            poses[:, 3:5] = np.maximum(0.029, poses[:, 3:5])
            votes = self.evaluate(poses)
        if metadata:
            return np.c_[votes, poses][np.argsort(-votes)]
        i = votes.argmax()
        return np.r_[votes[i], poses[i]]


def forms_measure_form(d, shots, prior=None, extent=0.47):
    search = Form(d, shots, prior, extent)
    return search.select(), search.find, search.theta


def forms_fit_center(d, sol, extra, theta, prior=None, near=False):
    fallback = d.target if prior is None else prior
    if sol is not None and sol[0] > 0.43:
        x, y = sol[1:3]
        arm = np.r_[x, y, fallback[2]]
        if (
            extra is not None
            and sol[0] < 0.745
            and extra[3] > 0.44
            and np.linalg.norm(extra[:2] - arm[:2]) > 0.22
        ):
            return np.r_[extra[:2], fallback[2]], theta, extra[3], 'pattern'
        return arm, float(sol[3]), float(sol[0]), 'polygon'
    if extra is not None and extra[3] > 0.17:
        return np.r_[extra[:2], fallback[2]], theta, float(extra[3]), 'pattern'
    return fallback.copy(), theta, 0.0, 'unclear'


def upright_lines(info, eye):
    uv, le, ray, vert, hor, phi = info
    take = np.where(vert & (le > 24.0))[0][:22]
    d = ray[take].mean(axis=1)
    d = d[:, :2] / np.maximum(0.05, np.linalg.norm(d[:, :2], axis=1)[:, None])
    h = ray[take, :, 2] / np.maximum(0.05, np.linalg.norm(ray[take, :, :2], axis=2))
    return eye, d, np.sort(h, axis=1)


def cross2(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def posts(first, second, center, dim):
    e1, d1, h1 = first
    e2, d2, h2 = second
    delta = e2[:2] - e1[:2]
    if not len(d1) or not len(d2) or np.linalg.norm(delta) < 0.061:
        return None
    m = cross2(d1[:, None], d2[None, :])
    u, v = np.where(abs(m) > 0.06)
    x = cross2(delta, d2[v]) / m[u, v]
    y = cross2(delta, d1[u]) / m[u, v]
    P = e1[:2] + d1[u] * x[:, None]
    alt1 = e1[2] + h1[u] * x[:, None]
    alt2 = e2[2] + h2[v] * y[:, None]
    floor = np.minimum(alt1[:, 0], alt2[:, 0])
    top = np.maximum(alt1[:, 1], alt2[:, 1])
    over = np.minimum(alt1[:, 1], alt2[:, 1]) - np.maximum(alt1[:, 0], alt2[:, 0])
    valid = (over > 0.032) & (x > 0.075) & (y > 0.075) & (floor < dim[2] + 0.17) & (top > dim[3] - 0.19)
    valid &= (floor > dim[2] - 0.17) & (top < dim[3] + 0.16) & (np.linalg.norm(P - center[:2], axis=1) < 0.77)
    return np.c_[P, floor, top, over][valid]


def hypotheses(ridges, prior, yaw, dim):
    raw = []
    for i, b in enumerate(ridges):
        for a in ridges[:i]:
            q = posts(a, b, prior, dim)
            if q is not None and len(q):
                raw.append(q)
    if not raw:
        return None
    u = np.vstack(raw)
    w, d, lo, hi = dim
    if len(u) > 120:
        u = u[u[:, 4].argsort()[-120:]]
    i, j = np.where(u[:, None, 1] > u[None, :, 1])
    side = u[i, :2] - u[j, :2]
    theta = np.arctan2(-side[:, 0], side[:, 1])
    span = np.linalg.norm(side, axis=1)
    valid = (abs(theta - yaw) < 0.42) & (abs(span - w) < max(0.061, w * 0.27))
    valid &= (abs(u[i, 2] - u[j, 2]) < 0.145) & (abs(u[i, 3] - u[j, 3]) < 0.145)
    if not valid.any():
        return None
    i, j = i[valid], j[valid]
    theta = theta[valid]
    span = span[valid]
    forward = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    start = 0.5 * (u[i, :2] + u[j, :2])
    bottom = np.minimum(u[i, 2], u[j, 2]).clip(lo - 0.07, lo + 0.087)
    up = np.maximum(u[i, 3], u[j, 3]).clip(hi - 0.08, hi + 0.085)
    if len(i) > 64:
        trust = (
            u[i, 4]
            + u[j, 4]
            - abs(span - w)
            - abs(theta - yaw) * 0.30
            - 0.66 * np.linalg.norm(start + 0.5 * d * forward - prior[:2], axis=1)
        )
        keep = trust.argsort()[-64:]
        start, forward, theta, span, bottom, up = [a[keep] for a in (start, forward, theta, span, bottom, up)]
    result = []
    for depth in [d, max(0.082, d - 0.108), np.clip(w * 0.90, 0.085, 0.382)]:
        xy = start + 0.5 * depth * forward
        result.append(np.c_[xy, theta, span, np.full(len(span), depth), bottom, up])
        result.append(
            np.c_[xy, theta, span, np.full(len(span), depth), 0.33 * bottom + 0.67 * lo, 0.33 * up + 0.67 * hi]
        )
    return np.vstack(result).astype('f')


# Locate a two-hand load from projected edges at multiple body inclinations.
def center_box(g, initial=None):
    d = g.d
    view = stereo_expose(g.b, g.ob, g.image, d.pitch)
    p0 = initial if initial is not None else d.target
    sol, extra, yaw = forms_measure_form(d, [view], prior=p0)
    p, a, score, kind = forms_fit_center(d, sol, extra, yaw, prior=p0)
    g.log.append((kind, g.steps, *p, a, score))
    # A bare edge seldom distinguishes distance from object size. With both soles
    # on the floor, sway the torso and reproject into each real exposure.
    if p[0] < 0.18:
        p[0] = 0.18
    shots = yield from g.scan(p, 0.275, 0.12)
    solution, matches, yaw = forms_measure_form(d, [view, *shots], prior=p0)
    point, theta, quality, tag = forms_fit_center(d, solution, matches, yaw, prior=p0)
    displaced = (
        kind == 'polygon'
        and quality + 0.105 < score
        and quality < 0.79
        and np.linalg.norm(point[:2] - p[:2]) > 0.183
    )
    if (
        displaced
        or (quality < 0.53 and score > 0.62 and np.linalg.norm(point[:2] - p[:2]) > 0.13)
        or (tag == 'pattern' and score > 0.74 and kind == 'polygon')
    ):
        point, theta, quality, tag = p, a, score, kind
        solution = sol
    rack = getattr(g, 'destination', '') in ('rack', 'shelf', 'conveyor')
    if (
        (not d.effects or d.effects[0].move < 0.31)
        and not g.open_bin
        and tag == 'polygon'
        and solution is not None
        and solution[4] > 0.271
        and solution[5] > 0.38
        and p0[2] > 0.76
    ):
        cartons = cartonpose_cartons
        alt = cartons([view, *shots], point, domestic=True)
        if alt[0] <= 0.966 or np.linalg.norm(alt[1:3] - point[:2]) > 0.21:
            # A partly cropped carton and the bottle at the edge of a
            # wooden worktop can generate a convincing trapezoid. Restart
            # fitting with the range prior from the training grasps.
            central = cartons([view, *shots], np.r_[0.834, 0.0, 0.906], domestic=True)
            g.log.append(('upright_fit', g.steps, *central))
            if central[0] > 0.99 and central[0] > alt[0] + 0.012:
                alt = central
        if alt[0] > 0.966 and (
            np.linalg.norm(alt[1:3] - point[:2]) < 0.21 or alt[0] > 0.99 and abs(alt[2]) < 0.38
        ):
            g.log.append(('fitted', g.steps, *alt))
            point[:2] = alt[1:3]
            theta = alt[3]
            solution = alt
            quality = alt[0]
    if rack:
        cartons = cartonpose_cartons
        fit = cartons([view, *shots], p0, p0[2] > 0.965)
        g.log.append(('carton_face', g.steps, *fit))
        if fit[0] > 0.53:
            solution = fit
            quality, theta = fit[0], fit[3]
            point = np.r_[fit[1:3], 0.5 * (fit[6] + fit[7])]
            tag = 'polygon'
    width = np.clip(d.span - 0.04, 0.118, 0.46)
    if solution is not None and tag == 'polygon':
        g.log.append(('multiview', g.steps, *solution.astype(float)))
        if quality > 0.56:
            q = (solution[6] + solution[7]) * 0.5
            point[2] = np.clip(0.19 * point[2] + 0.81 * q, point[2] - 0.075, point[2] + 0.07)
            width += np.clip((solution[4] - width) * 0.74, -0.052, 0.049)
            # A rear edge hidden by a close view is a weaker range cue than
            # the front edge. Clip implausible length relative to width.
            if solution[5] > solution[4] * 1.46:
                point[:2] -= 0.5 * (solution[5] - 1.46 * solution[4]) * balance_yawmat(theta)[:2, 0]
    else:
        g.log.append(('estimate', g.steps, *point, theta, quality))
    if point[0] < 0.18:
        point[0] = 0.18
    theta = np.clip(theta, -0.96, 0.96)
    half = width * 0.5
    fallback = getattr(d, 'form', None)
    if fallback is not None and fallback[0] > 0.12:
        g.package_size = np.r_[fallback[1], width, fallback[3] - fallback[2]]
    else:
        g.package_size = np.r_[0.325, width, 0.268]
    if solution is not None and quality > 0.56:
        g.package_size = np.r_[solution[5], solution[4], solution[7] - solution[6]]
    g.package_size = np.clip(g.package_size, [0.114, 0.12, 0.096], [0.56, 0.55, 0.49])
    approach = np.clip(0.374 - 0.31 * (half - 0.16), 0.345, 0.398)
    # The near face should not sweep through the trunk.
    if solution is not None and quality > 0.67:
        approach = max(approach, min(0.444, 0.208 + 0.500 * solution[5]))
    if g.open_bin and point[2] > 0.67:
        approach = max(approach, 0.472)
    if not g.open_bin and point[2] > 0.80:
        approach = max(approach, 0.436)
    anchor = np.array([approach, 0.0, point[2]])
    vector = point[:2] - balance_yawmat(theta)[:2, :2] @ anchor[:2]
    done = yield from g.walk_to(vector, theta, True)
    anchor[:2] = balance_yawmat(-done[2])[:2, :2] @ (point[:2] - done[:2])
    fix, offset, confidence = g.look(anchor, box=True, extent=0.17)
    if rack and quality > 0.75:
        turn = 0.0
        if confidence > 0.85 and np.linalg.norm(fix[:2] - anchor[:2]) < 0.042:
            anchor[:2] += (fix[:2] - anchor[:2]) * [0.15, 0.28]
    elif confidence > 0.85 and np.linalg.norm(fix[:2] - anchor[:2]) < 0.103:
        anchor[:2] += (fix[:2] - anchor[:2]) * [0.29, 0.58]
        turn = np.clip(offset, -0.125, 0.125)
    else:
        turn = 0.0
    anchor[:2] = anchor[:2].clip([0.312, -0.060], [0.483, 0.06])
    if rack:
        g.log.append(('carton_grip', g.steps, *anchor, turn, half))
        mark = bay_mark
        bay = mark(g, done)
        if bay is not None:
            g.room = bay
    return anchor, turn, half


def kernel(marks, r=28, sigma=0.88):
    if not marks:
        return None
    z = np.zeros((r * 2 + 1, r * 2 + 1, 4), 'f')
    a = np.array(marks)
    z[a[:, 1], a[:, 0]] = a[:, 2:]
    if sigma:
        z = cv2.GaussianBlur(z, (7, 7), sigma)
    return z


# An elevated transition for reaching past an obstacle or tray lip.
def prelift_raised(g, h, pose, R, above, tilt, alt, kind=2):
    g.pad = CAGE
    q = pose.copy()
    if 6 <= kind < 10:
        a = [
            (0.235, 0.148, 0.070, -1.249, -1.88, 1.165, -0.613, -0.247, -0.535, -0.094),
            (0.198, 0.205, 0.017, -0.011, -0.91, 1.272, 0.408, 0.885, -0.545, -0.343),
            (0.216, 0.465, 0.09, 0.249, -2.07, 0.101, 1.555, 0.798, -0.347, 0.454),
            (0.213, -0.005, 0.01, -1.023, -2.26, 1.515, -0.703, 0.362, -0.416, -0.4),
        ][int(kind - 6)]
        side = balance_SIDES[h]
        tilt = (a[0], 0.0)
        q[12:15] = [-side * a[1], 0.0, a[2]]
        q[servo_ARM[h]] = np.asarray(a[3:]) * (action_MIRROR if h == 0 else 1.0)
    yield from g.compact_start((h,), q, high=True)
    g.stage = 'reach'
    b = g.b
    start = b.q.copy()
    target = b.aim(q, xyz(above), np.stack([R, R]), (h,), CAGE, alt=alt, tilt=tilt, iters=30)
    b.q[:] = start
    midway = start.copy()
    s = balance_SIDES[h]
    arm = servo_ARM[h]
    if kind == 10:
        # Raise the elbow still fully abducted before moving above a side rail.
        midway[arm] = np.array([-2.2887, -2.2088, -1.4274, 0.3506, 0.3457, -0.439, 0.4567]) * (
            action_MIRROR if h == 0 else 1.0
        )
    elif kind == 2 or kind >= 6:
        midway[arm] = [-1.18, 0.815 * s, -0.18 * s, 0.104, s * 0.32, 0.18, -0.13 * s]
    elif kind == 3:
        midway[arm] = [-0.852, 1.01 * s, -0.26 * s, -0.68, s * 0.57, 0.304, -0.29 * s]
    elif kind == 4:
        midway[arm] = [-1.315, 1.09 * s, -0.127 * s, 0.534, 0.0, 0.14, 0.0]
    elif kind == 5:
        midway[arm] = [-0.992, 1.186 * s, 0.254 * s, 0.071, s * 0.29, 0.21, 0.0]
    midway[servo_HAND[h]] = target[servo_HAND[h]]
    if getattr(g, 'track_kind', None) in ('bridge', 'hub') and kind == 7:
        # A straight interpolation sweeps the middle fingertip down across
        # the next tray. The bump vanishes at each end of the same arc.
        bump = np.asarray(
            getattr(g, 'arc_motion', [-0.01663, -0.15564, -0.08566, -0.07768, -0.00657, -0.06853, -0.04207])
        )
        if h == 0:
            bump = bump * action_MIRROR
        for t in phase(92):
            q = mix(start, midway, t)
            q[arm] += 16 * t * t * (1.0 - t) ** 2 * bump
            yield b.static(g.ob, q, g.alt, g.tilt, g.com, g.force, g.pad)
    else:
        yield from g.joints(midway, 92)
    yield from g.joints(target, 82, tilt, alt)
    yield from g.wait(10)


# Fresh-view alignment of small achromatic pieces on a colored bed.
def grey(v):
    r, g, b = [x.astype('f') for x in cv2.split(v.rgb)]
    s = (r + 2 * g + b) * 0.25
    silver = (s > 34) & (r > 0.726 * b) & (r > 0.71 * g) & (b > 0.59 * r) & (g > 0.68 * r) & (g > 0.73 * b)
    bed = (r < b * 0.729) & (g < b * 0.95) & (b > 14)
    return silver, bed, s


def detail_components(v, z):
    greyish, bed, s = grey(v)
    gray = greyish.astype('B')
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((4, 4), 'B'))
    # Preserve the original footprint after closing narrow grooves.
    gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, np.ones((3, 3), 'B'))
    paths = cv2.findContours(gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    for edge in paths:
        area = cv2.contourArea(edge)
        if area < 188 or area > 31500:
            continue
        uv = edge[:: max(1, len(edge) // 144), 0].astype('f') - 0.9
        x, y, w, h = cv2.boundingRect(edge)
        if min(x, y, 640 - x - w, 480 - y - h) < 3:
            continue
        if max(w, h) > 246:
            continue
        hub = uv.mean(0)
        a = uv - hub
        # Most perimeter points should look out on a blue wall or tray.
        test = np.rint(
            hub + a * (1.0 + 5.0 / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 5.0))
        ).astype(int)
        surrounded = bed[test[:, 1].clip(0, 479), test[:, 0].clip(0, 639)].mean()
        if surrounded < 0.205:
            continue
        P = sight_unproject(*uv.T, z, v.eye, v.r, v.pitch)[:, :2].astype('f')
        (cx, cy), (d, e), deg = cv2.minAreaRect(P)
        if min(d, e) < 0.016 or max(d, e) > 0.31:
            continue
        theta = np.deg2rad(deg + 90 * (e > d))
        fill = cv2.contourArea(P) / (e * d)
        yield np.array([cx, cy, z]), min(d, e), max(d, e), float(theta), surrounded, fill, uv


def detail_shape(d, h):
    flat_bin = digits_flat_bin
    technique, BRIDGE, HUB = suspension_technique, suspension_BRIDGE, suspension_HUB
    if not flat_bin(d, h):
        return None
    mode = technique(d, h)
    if mode is HUB:
        return 'hub'
    if mode is BRIDGE:
        return 'bridge'
    return 'block'


def detail_proposals(v, p, kind, far=False):
    # Apparent dimensions include a visible side. Prefer a segmented top with
    # a surrounding tray and constrain its distance to the current target.
    guesses = []
    for c, w, l, ang, sat, fill, uv in detail_components(v, p[2]):
        a = ang % np.pi
        angle = a - np.pi / 2 if kind == 'block' else (a + np.pi / 2) % np.pi - np.pi / 2
        dist = np.linalg.norm(c[:2] - p[:2])
        if dist > (0.319 if far else 0.138) or sat < 0.39:
            continue
        if kind == 'hub':
            if w < 0.042 or w > 0.111 or w < 0.675 * l or not 0.057 < l < 0.126 or fill > 0.896:
                continue
            fit = 1.1 - 6.0 * abs(w - 0.078) - 5.0 * abs(l - 0.085) - 0.42 * abs(fill - 0.73)
            angle = 0.0
        elif kind == 'block':
            if (
                not 0.038 < w < 0.105
                or not 0.13 < l < 0.242
                or l / w < 1.79
                or fill < 0.68
                or abs(angle) > (0.94 if far else 0.68)
            ):
                continue
            fit = (
                1.1 - 4.0 * abs(w - 0.066) - 2.2 * abs(l - 0.175) - 0.44 * abs(fill - 0.94) - 0.30 * abs(angle)
            )
        else:
            if (
                not 0.052 < w < 0.144
                or not 0.113 < l < 0.265
                or l / w < 1.23
                or abs(angle) > (0.94 if far else 0.74)
                or fill < 0.36
            ):
                continue
            fit = (
                1.05 - 2.4 * abs(w - 0.091) - 1.7 * abs(l - 0.156) - 0.36 * abs(fill - 0.79) - 0.47 * abs(angle)
            )
        rank = fit + 0.26 * (sat - 0.8) - (0.98 if far else 2.1) * dist
        if rank < 0.26:
            continue
        guesses.append((rank, c, w, l, angle, fill))
    return sorted(guesses, key=lambda a: -a[0])


def match_parts(shots, prior, kind, far=False):
    p = prior.copy()
    # Search around the hand plane. Triangulate the centres of consistent
    # silhouettes in two views and use a bounded height when parallax is weak.
    left, right = shots
    a, b = [detail_proposals(v, p, kind, far) for v in shots]
    candidates = []
    for x in a:
        for y in b:
            ray1 = (x[1][:2] - left.eye[:2]) / (p[2] - left.eye[2])
            ray2 = (y[1][:2] - right.eye[:2]) / (p[2] - right.eye[2])
            diff = ray2 - ray1
            off = x[1][:2] - y[1][:2]
            z = np.clip(np.dot(off, diff) / (0.003 + diff @ diff), -0.067, 0.048)
            err = np.linalg.norm(off - diff * z)
            if (
                err > 0.026
                or np.linalg.norm(off) > 0.066
                or abs(x[2] - y[2]) > 0.045
                or abs(x[3] - y[3]) > 0.073
            ):
                continue
            score = 0.5 * (x[0] + y[0]) - 7.5 * err
            if score < 0.42:
                continue
            center = np.r_[0.5 * (x[1][:2] + y[1][:2] + z * (ray1 + ray2)), p[2] + z]
            dims = 0.5 * (np.asarray(x[2:5]) + np.asarray(y[2:5]))
            candidates.append((score, center, *dims, err))
    if not candidates:
        return
    return max(candidates, key=lambda a: a[0])


def detail_focus(g, shots, prior, near):
    kind = detail_shape(g.d, g.d.active[0])
    if not kind:
        return
    item = match_parts(shots, prior, kind, not near)
    if item is None:
        return
    score, q, w, l, t, err = item
    if not near and np.linalg.norm(q - prior) > 0.27:
        return
    # Reproject the outline onto the plane used for picking. A thin flange
    # spans a recess, while a hub is grasped at the boss, above its wide base.
    delta = dict(hub=0.011, block=-0.004, bridge=-0.002)[kind]
    q[2] += delta
    g.log.append(('stereo_' + kind, g.steps, *q, w, l, t, score, err))
    return q.copy(), np.r_[score, *q, w, l, 0.014, 500.0, 0.0]


def at_end(g):
    # Frame history only from this attempt, never across trials.
    d = g.d
    h = d.active[0]
    if getattr(d, 'exposed', False):
        return
    on_rim = dish_on_rim
    axis_style = spans_axis_style
    if on_rim(d, h):
        return 'rim'
    category = detail_shape(d, h)
    if category:
        return category
    return {1: 'pen', 2: 'handle', 4: 'pump'}.get(axis_style(d, h))


def detail_start(g, p, j):
    g.track_kind = at_end(g)
    g.track_prior = p.copy()
    g.track_count = j
    g.track_seen = []
    g.track_time = g.steps


def detail_cadence(g, step):
    if not getattr(g, 'track_kind', None):
        return False
    if g.stage in ('clear', 'reach'):
        return step % 30 == 0
    if g.stage in ('lower', 'enclose', 'lift'):
        return step % 20 == 0
    if g.stage in ('hold', 'roll', 'clearance'):
        return step % 40 == 0
    return False


def propose(view, p, kind):
    sticks = spans_sticks
    contour = dish_contour
    if kind == 'rim':
        res = contour(view, p + [0.0, 0.0, 0.016])
        best = []
        for conf, _, c, r, err in res[:4]:
            if not 0.076 < r < 0.126 or err > 0.008 or conf < 0.43:
                continue
            q = np.r_[c - [0.697 * r, 0.0], p[2]]
            best.append((conf - 5.0 * np.linalg.norm(q - p), q, 0.0))
        if best:
            return max(best, key=lambda a: a[0])
    elif kind in ('hub', 'block', 'bridge'):
        z = {'hub': -0.011, 'block': 0.004, 'bridge': 0.002}[kind]
        vote = detail_proposals(view, p + [0.0, 0.0, z], kind)
        if vote:
            score, q, _, _, yaw, _ = vote[0]
            return score, np.r_[q[:2], p[2]], yaw
    else:
        style = {'pen': 1, 'handle': 2, 'pump': 4}[kind]
        found = sticks(view, p, style)
        if found:
            score, _, q, *_ = found[0]
            return score, q, 0.0


def detail_observe(g, s, rgb):
    if not getattr(g, 'track_kind', None):
        return
    if g.stage not in ('clear', 'reach', 'lower', 'enclose', 'lift', 'hold', 'roll', 'clearance'):
        return
    v = stereo_expose(g.b, s, rgb, g.d.pitch)
    if getattr(g, 'bed_kind', None) == g.track_kind:
        precise = bed_precise
        z = precise(v, g.track_prior, g.track_kind)
    else:
        z = propose(v, g.track_prior, g.track_kind)
    if z is None:
        g.log.append(('fixation', g.steps, g.stage, g.track_kind, 0.0))
        return
    score, q, t = z
    g.log.append(('fixation', g.steps, g.stage, g.track_kind, float(score), *q, t))
    if g.stage in ('clear', 'reach') and score > 0.42 and np.linalg.norm(q - g.track_prior) < 0.077:
        g.track_seen.append((g.steps, q, t, score))


def detail_refine(g, h, p, R):
    kind = getattr(g, 'track_kind', None)
    if kind is None:
        return
    seen = g.track_seen
    g.track_seen = []
    chosen = [r for r in seen if g.steps - r[0] <= 155]
    if len(chosen) < 2 or g.steps - chosen[-1][0] > 87:
        return
    locs = np.stack([r[1] for r in chosen])
    center = np.median(locs, axis=0)
    ok = np.linalg.norm(locs - center, axis=1) < 0.012
    if np.sum(ok) < 2:
        return
    d = np.mean(locs[ok], axis=0) - g.track_prior
    scale = {
        'hub': 0.82,
        'block': 0.56,
        'bridge': 0.84,
        'pen': 0.57,
        'rim': 0.68,
        'handle': 0.56,
        'pump': 0.61,
    }[kind]
    diff = np.clip(d * scale, -0.028, 0.028)
    if np.linalg.norm(diff) > 0.037:
        return
    if np.linalg.norm(diff) < 0.00045:
        return
    p += diff
    g.track_prior += diff
    g.log.append(('adjusted', g.steps, kind, *diff, len(chosen), int(ok.sum()), chosen[-1][0]))


# A bright rim under perspective, viewed from both sides of a short torso movement.
def dish_on_rim(d, h):
    if len(d.active) > 1 or not d.effects:
        return False
    a = d.effects[0]
    return bool(a.move > 1.0 and a.net[2] > 0.146 and abs(d.hand[h, 2, 1]) > 0.872 and a.rise > 0.29)


def dish_contour(v, p):
    hi = v.rgb.max(2).astype('i')
    lo = v.rgb.min(2).astype('i')
    # Neutral pottery can be darker than the surrounding wood. Use saturation
    # plus a weak illumination floor, then bridge narrow occlusions at the lip.
    mask = ((hi - lo < hi * 0.199 + 3) & (lo > 22)).astype('B')
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), 'B'))
    items = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    found = []
    A, f = sight_axes(v.r, v.pitch)
    for edge in items:
        area = cv2.contourArea(edge)
        if area < 650 or area > 61440 or len(edge) < 72:
            continue
        hull = cv2.convexHull(edge)
        if area < 0.76 * cv2.contourArea(hull):
            continue
        uv = edge[:: max(1, len(edge) // 110), 0]
        directions = np.c_[uv - [319.5, 239.5], np.full(len(uv), f)] @ A.T
        if directions[:, 2].max() > -0.09:
            continue
        rays = directions[:, :2] / directions[:, 2:3]
        x = dish_plane(v, rays, p[2])
        center, radius, err = circle(x)
        if not 0.055 < radius < 0.146 or err > 0.014:
            continue
        expected = p[:2] + [0.048, 0.0]
        q = 1.0 - 12.0 * abs(radius - 0.098) - 1.18 * np.linalg.norm(center - expected) - 18.0 * err
        if q > -0.272:
            found.append((q, rays, center, radius, err))
    return sorted(found, key=lambda x: -x[0])


def dish_plane(v, rays, h):
    return v.eye[:2] + rays * (h - v.eye[2])


def circle(x):
    v = x.mean(0)
    y = x - v
    b = (y * y).sum(1)
    k = np.linalg.lstsq(np.c_[2 * y, np.ones(len(x))], b, rcond=None)[0]
    size = np.linalg.norm(y - k[:2], axis=1)
    return v + k[:2], float(np.median(size)), float(np.std(size))


def dish_measure(shots, p):
    a, b = shots
    top = None
    for i in dish_contour(a, p)[:3]:
        for j in dish_contour(b, p)[:3]:
            if np.linalg.norm(i[2] - j[2]) > 0.075:
                continue
            f = np.linspace(p[2] - 0.064, p[2] + 0.064, 23)
            # The projection of the fitted centre on a horizontal plane is affine in its height.
            left = a.eye[:2] + (i[2] - a.eye[:2]) * (f - a.eye[2])[:, None] / (p[2] - a.eye[2])
            right = b.eye[:2] + (j[2] - b.eye[:2]) * (f - b.eye[2])[:, None] / (p[2] - b.eye[2])
            loss = np.linalg.norm(left - right, axis=1)
            k = np.argmin(loss)
            if loss[k] > 0.025:
                continue
            h = f[k]
            q, r, dev = circle(np.vstack((dish_plane(a, i[1], h), dish_plane(b, j[1], h))))
            if dev > 0.015 or not 0.064 < r < 0.139:
                continue
            score = (i[0] + j[0]) * 0.5 - 4.0 * loss[k] - 11.0 * dev + 0.262
            if top is None or score > top[0]:
                top = (score, np.r_[q, h], r, dev)
    return top


# Associate a small saturated band with adjacent vertical contours, excluding flat packaging.
def bands_bottle(d, h):
    p = d.colors
    return (
        p is not None
        and len(p) > 0
        and p[0, 0] > 116
        and p[0, 1] < 22
        and d.hand[h, 2, 2] > 0.937
        and d.grasp.reshape(2, 7)[h, 1] > 0.167
    )


def bands_band(cloud, p):
    q = cloud[(abs(cloud[:, :3] - p) < [0.362, 0.365, 0.137]).all(1)]
    if len(q) < 65:
        return
    r, g, b = q[:, 4:7].T
    red = (r > 36) & (r > g * 1.84 + 8) & (r > b * 1.63 + 10)
    candidates = []
    for u in shapes_components(q[red, :3], 0.007, 2):
        if len(u) < 38:
            continue
        lo, hi = np.percentile(u, [4, 96], axis=0)
        center = 0.5 * (lo + hi)
        ray = center[:2] / max(0.11, np.linalg.norm(center[:2]))
        across = np.percentile(u[:, :2] @ [-ray[1], ray[0]], [4, 96])
        span = across[1] - across[0]
        thick = hi[2] - lo[2]
        if not 0.02 < span < 0.088 or not 0.014 < thick < 0.118:
            continue
        if max(hi[:2] - lo[:2]) > 0.102:
            continue
        err = center - p
        score = (
            0.91
            - abs(span - 0.055) * 9.8
            - abs(thick - 0.05) * 4.7
            - abs(err[2] + 0.008) * 2.82
            - np.linalg.norm(err[:2]) * 0.64
        )
        score += 0.13 * min(len(u) / 264.0, 1.0)
        candidates.append((score, center, ray))
    if not candidates:
        return
    score, c, ray = max(candidates, key=lambda x: x[0])
    if score < 0.42:
        return
    center = np.r_[c[:2] + 0.023 * ray, np.clip(c[2] + 0.010, p[2] - 0.027, p[2] + 0.026)]
    local = cloud[(np.linalg.norm(cloud[:, :2] - center[:2], axis=1) < 0.079)]
    k = vertical(local, center, wide=0.061)
    if k is not None and k[0] > 0.53 and np.linalg.norm(k[1:3] - center[:2]) < 0.042:
        center[:2] = k[1:3] + 0.005 * ray
        center[2] = k[3]
    else:
        k = np.r_[score, center, 0.061, 0.18, center[2] - 0.1, center[2] + 0.08, 0.0]
    return center, score, 'stripe', k


def bands_aperture(e, d, a, p):
    regions = receiving_regions
    candidates = regions(e, a.destination, 0.756, p)
    if not candidates:
        return p.copy()
    _, c, size, border = candidates[0]
    # Use the apparent width to compensate for the top of the raised handle.
    off = np.clip(0.039 + 0.46 * (size[0] - 0.609), -0.031, 0.131)
    return np.r_[
        np.clip(c[0] - off, 0.375, 0.637),
        np.clip(0.901 * c[1] + 0.024, -0.339, 0.224),
        np.clip(p[2], 0.893, 0.979),
    ]


def bands_drop(g, h, U, p, v):
    exp = servo_exp
    x, y, z, w, t, r, yaw, lean, peak, along, side, dist, phi = v
    s = 1 if h == 1 else -1
    x = np.clip(p[0] + x, 0.316, 0.594)
    y = np.clip(p[1] + s * y, -0.377, 0.223)
    R = exp(np.r_[r * s, t, w * s]) @ U
    end = np.r_[x, y, p[2] + z]
    top = end + np.r_[along, side * s, peak]
    direction = np.clip(s * yaw + (y + s * 0.155) * 1.24, -0.6, 0.71)
    g.stage = 'deliver'
    yield from g.move_tool(
        h, top, exp(np.r_[0.0, phi, 0.0]) @ R, 96, tilt=[lean, 0.0], waist=[direction, 0.0, 0.132]
    )
    yield from g.move_tool(h, end, R, 49, tilt=[lean + 0.054, 0.0])
    yield from g.wait(8)
    yield from g.unclasp(h, end, R, withdraw=(-dist, 0.0, 0.123))
    g.stage = 'inspect'
    yield from g.wait(226)


# Lift clear and settle into a carrying posture chosen from touch geometry.
def roll_pose(h, U, pr):
    s = balance_SIDES[h]
    dx, dy, dz, rx, ry, rz, f, px, py, pz, wa, t1, t2 = pr
    w = np.r_[-s * rx, ry, -s * rz]
    R = U @ servo_exp(w)
    offset = np.r_[dx, -s * dy, dz]
    carry = np.r_[px, s * py, pz]
    return offset, carry, U @ servo_exp(f * w), R


def suspension_hoist(g, h, center, U, pr):
    offset, carry, tilted, R = roll_pose(h, U, pr)
    g.stage = 'lift'
    yield from g.move_tool(h, center + offset, tilted, int(pr[-2]))
    g.stage = 'roll'
    yield from g.move_tool(
        h, carry, R, int(pr[-1]), tilt=[0.046, 0.0], alt=0.746, waist=[-balance_SIDES[h] * pr[-3], 0.0, 0.115]
    )
    return carry


suspension_HANDLE = (
    0.00476,
    -0.06099,
    0.09731,
    1.68159,
    -1.25726,
    -0.58596,
    0.66749,
    0.32616,
    0.30755,
    0.96559,
    0.21828,
    74,
    80,
)
suspension_SLEEVE = (
    -0.10424,
    -0.01832,
    0.02,
    -0.26611,
    -1.43777,
    -1.54062,
    0.12631,
    0.29834,
    0.13185,
    1.08656,
    -0.08656,
    36,
    87,
)
suspension_PACKET = (
    -0.04243,
    0.04015,
    0.02,
    -0.88267,
    -2.02239,
    -1.00092,
    0.39032,
    0.28163,
    0.28956,
    1.14862,
    0.10871,
    66,
    52,
)
suspension_BRIDGE = (
    0.0239,
    0.02414,
    0.03,
    1.60601,
    -1.65976,
    -1.50062,
    0.07686,
    0.243,
    0.32093,
    1.24,
    0.19098,
    37,
    64,
)
suspension_HUB = (
    0.00707,
    -0.00252,
    0.12353,
    2.38,
    -1.51,
    -0.75444,
    0.0,
    0.312,
    0.16986,
    1.162,
    0.07967,
    65,
    88,
)


def suspension_technique(d, h):
    # Summaries learnt from recorded motor intent, finger motion and the
    # approach/carry orientations. Selected per grasp, irrespective of scene.
    if not d.effects or not hasattr(d.effects[0], 'support'):
        return None
    a = d.effects[0]
    if len(d.active) > 1 or a.move < 0.75 or not a.released or d.target[2] < 0.48:
        return None
    s = a.support
    hand = d.hand[h, 2]
    q = d.grasp.reshape(2, 7)[h]
    if hand[0] < -0.39 and abs(hand[1]) > 0.71 and s[6] > 1.12 and s[4] > 0.39 and abs(q[3] - q[5]) > 0.267:
        return suspension_HUB
    if hand[2] > 0.78:
        if 0.0 < s[8] < 0.588 and abs(s[5]) > 0.8:
            return suspension_HANDLE
        if s[3] > 0.64 and s[6] > 0.77 and s[2] > 1.0:
            if abs(hand[1]) > 0.18 or s[-1] < 0.275:
                return suspension_SLEEVE
            return suspension_PACKET
    if abs(hand[1]) > 0.74 and hand[0] < -0.43 and s[3] > 0.64 and abs(s[4]) < 0.385 and s[6] < 0.83:
        return suspension_BRIDGE


def suspension_straight_up(g, h, q, U, dx, high=False):
    g.stage = 'lift'
    yield from g.move_tool(h, q + [dx, 0.0, 0.243 if high else 0.189], U, 79)
    g.stage = 'stow'
    lift = np.r_[0.326, 0.214 * balance_SIDES[h], 1.128]
    yield from g.move_tool(
        h, lift, U, 85, tilt=[0.053, 0.0], waist=[-0.114 * balance_SIDES[h], 0.0, 0.124], alt=0.746
    )
    yield from g.wait(41)
    return lift


# Isolate the centre of a slender horizontal grasp.
def spans_axis_style(d, h):
    if not d.effects or len(d.active) > 1:
        return 0
    a = d.effects[0]
    wrist = d.hand[h, 2]
    if abs(wrist[2]) > 0.27 or abs(wrist[1]) < 0.72:
        return 0
    if a.released < 0.5:
        if a.rise < 0.205 and a.move < 0.165:
            return 1
        if d.target[2] > 1.045 and a.rise > 0.20:
            return 3
    if a.move > 1.0 and a.rise < 0.26 and d.rel[2] > 0.87:
        return 2
    if a.released > 0.5 and a.move < 0.52 and a.rise > 0.21 and abs(wrist[1]) > 0.9:
        return 4
    return 0


def spans_sticks(view, p, style):
    img = view.rgb
    r, g, b = [a.astype('f') for a in cv2.split(img)]
    y = (r + g * 2 + b) * 0.25
    if style == 4:
        test = (g > 31) & (g > 1.15 * r) & (g > b * 1.038) & (b > r * 0.79)
    elif style == 1:
        test = (y > 85) & (np.maximum(abs(r - b), abs(g - b)) < 0.165 * y + 3) & (g > r * 0.84)
    else:
        test = (r > 51) & (r > 1.16 * g) & (g > 1.11 * b) & (r > 1.44 * b)
    mask = cv2.morphologyEx(test.astype('B'), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    for contour in contours:
        a = cv2.contourArea(contour)
        if a < 47:
            continue
        (u, v), (w, h), rot = cv2.minAreaRect(contour)
        s, l = sorted((w, h))
        if style == 4:
            if l < 27 or s < 9 or s > l * 0.845 or a < 0.48 * s * l or s / l < 0.193:
                continue
        elif s < 2.4 or l < 19 or s * 2.75 > l or a < 0.56 * s * l or s / l < 0.054:
            continue
        phi = np.deg2rad(rot + 90 * (h > w))
        tangent = np.r_[np.cos(phi), np.sin(phi)]
        if min(u, v, 639 - u, 479 - v) < 0.26 * l:
            continue
        pt = np.array([u, v])
        ends = pt + np.array([[-0.5 * l], [0.5 * l]]) * tangent
        seq = sight_unproject(*ends.T, p[2], view.eye, view.r, view.pitch)
        long = np.linalg.norm(seq[0] - seq[1])
        if long < 0.051 or long > (0.169 if style == 1 else 0.272):
            continue
        strength = 0.0
        if style == 1:
            # A dark sleeve extends beyond one end of the light shaft.
            uv = pt + np.array([[-0.600 * l], [0.600 * l]]) * tangent
            x, z = np.rint(uv).astype(int).T
            col = y[z.clip(0, 479), x.clip(0, 639)]
            direction = 1 if col[1] < col[0] else -1
            strength = min(1.0, abs(col[1] - col[0]) / 65)
            pt += 0.121 * l * tangent * direction
        center = sight_unproject(*pt, p[2], view.eye, view.r, view.pitch)
        dd = np.linalg.norm(center - p)
        if dd > 0.308:
            continue
        length = 0.11 if style == 1 else 0.164
        score = (
            1.0
            - 3.0 * dd
            - 3.7 * abs(long - length)
            - 1.6 * abs(s / l - (0.143 if style == 1 else 0.187))
            + 0.28 * strength
            + 0.34 * (a / (s * l) - 0.75)
        )
        if style == 4:
            score = 1.19 - 2.67 * dd - 3.0 * abs(long - 0.149) - 0.62 * abs(s / l - 0.44)
        candidates.append((float(score), pt, center, long, tangent, l))
    return sorted(candidates, key=lambda x: -x[0])


def spans_locate(shots, p, style):
    if style not in (1, 2, 4):
        return
    both = [spans_sticks(view, p, style) for view in shots]
    found = []
    for i in both[0][:4]:
        for j in both[1][:4]:
            if min(i[0], j[0]) < 0.06:
                continue

            def direction(v, z):
                A, f = sight_axes(v.r, v.pitch)
                u = A @ np.r_[z[1] - [319.5, 239.5], f]
                return u / np.linalg.norm(u)

            a, b = shots
            x, y = direction(a, i), direction(b, j)
            t, u = np.linalg.lstsq(np.column_stack([x, -y]), b.eye - a.eye, rcond=None)[0]
            x = a.eye + t * x
            y = b.eye + u * y
            mid = 0.5 * (x + y)
            err = np.linalg.norm(x - y)
            dz = abs(mid[2] - p[2])
            quality = i[0] + j[0] - 13.0 * err - 2.0 * dz
            if err > 0.028 or dz > 0.094 or quality < 0.45:
                continue
            found.append((quality, mid, err))
    if found:
        return max(found, key=lambda v: v[0])


# Search a colored bench from two heights.
def bed_bearing(phi):
    return (phi + np.pi / 2) % np.pi - np.pi / 2


def bed_turn(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def bed_plane(v, z):
    # metric rectification around the surface under the fingers.
    size = 520
    # Do not fit a warp to clipped projections. A corner of this wide
    # virtual plane can be behind a turned camera.
    axes = sight_axes
    A, f = axes(v.r, v.pitch)
    intrinsic = np.array([[f, 0.0, 319.5], [0.0, f, 239.5], [0.0, 0.0, 1.0]])
    rays = np.array(
        [[0.0, -1.0 / size, 1.32 - v.eye[0]], [-1.0 / size, 0.0, 0.86 - v.eye[1]], [0.0, 0.0, z - v.eye[2]]]
    )
    mat = intrinsic @ A.T @ rays
    rgb = cv2.warpPerspective(
        v.rgb, mat, (int(1.72 * size), int(1.32 * size)), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    return rgb, size


def uv2xy(uv, size):
    return np.r_[1.32, 0.86] - np.array(uv)[..., ::-1] / size


def bed_palette(im):
    r, g, b = [c.astype('f') for c in cv2.split(im)]
    bed = (r < 0.752 * b) & (g < 0.93 * b) & (b > 11)
    neutral = (r > 0.737 * b) & (g > 0.718 * b) & (b > 0.56 * r) & (g > 0.65 * r) & (r > 0.75 * g)
    return bed, neutral, (r + 2 * g + b) * 0.25


def bed_find_lip(blue, size):
    front = []
    # Fit the edge from the first blue return in a band of columns. Its normal
    # gives the orientation in the robot's local ground plane.
    mask = cv2.morphologyEx(blue.astype('B'), cv2.MORPH_CLOSE, np.ones((7, 7), 'B'))
    yy, xx = np.where(mask)
    bottom = np.zeros(mask.shape[1], np.int32)
    np.maximum.at(bottom, xx, yy)
    x = np.arange(0, len(bottom), 4)
    xy = uv2xy(np.column_stack([x, bottom[x]]), size)
    xy = xy[(xy[:, 0] < 1.12) & (xy[:, 0] > 0.067)]
    if len(xy) < 13:
        return
    # Quantized line voting; use direction in the robot frame, offset along the normal.
    angles = np.linspace(-0.76, 0.76, 97)
    pos = xy @ np.stack([np.cos(angles), np.sin(angles)])
    key = np.rint((pos + 0.82) * 72).astype(int)
    counts = np.zeros((len(angles), 220))
    np.add.at(counts, (np.broadcast_to(np.arange(len(angles)), key.shape), np.clip(key, 0, 219)), 1.0)
    count = counts[:, 1:-1] + 0.64 * (counts[:, :-2] + counts[:, 2:])
    i, k = np.unravel_index(count.argmax(), count.shape)
    good = abs(pos[:, i] - ((k + 1) / 72 - 0.82)) < 0.025
    if np.sum(good) < 13:
        return
    part = xy[good]
    phi = -np.arctan(float(np.polyfit(part[:, 1], part[:, 0], 1)[0]))
    x = np.median(part @ bed_turn(phi)[:, 0])
    return float(x), float(phi), float(min(1.0, len(part) / 64.0))


def bed_outline(blue, neutral, light, size):
    # Split dark facets from the blue bed using the ratios, then close small holes.
    mask = (neutral & (light > 21)).astype('B')
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), 'B'))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), 'B'), anchor=(0, 0))
    edges = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    for e in edges:
        area = cv2.contourArea(e)
        if area < 119 or area > 0.061 * size * size:
            continue
        (u, v), (a, b), rot = cv2.minAreaRect(e)
        if min(a, b) < 0.008 * size or max(a, b) > 0.31 * size:
            continue
        w, l = sorted((a / size, b / size))
        xy = uv2xy((u + 1.0, v + 1.0), size)
        axis = np.deg2rad(90 - rot - 90 * (a < b))
        pts = e[:: max(1, len(e) // 90), 0]
        r = pts - [u, v]
        z = np.rint(pts + r * 5.0 / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 3.0)).astype(int)
        bed = blue[z[:, 1].clip(0, blue.shape[0] - 1), z[:, 0].clip(0, blue.shape[1] - 1)].mean()
        if bed < 0.28:
            continue
        fill = area / (a * b)
        yield xy, w, l, axis, bed, fill, e


def bed_points(v, h, kind, dbg=False):
    im, scale = bed_plane(v, h)
    blue, neutral, light = bed_palette(im)
    lip = bed_find_lip(blue, scale)
    phi = lip[1] if lip else 0.0
    paths = list(bed_outline(blue, neutral, light, scale))
    votes = []

    def add(level, x, ang, width, length):
        if level > 0.18:
            votes.append([level, *x, h, ang, width, length])

    def near(x, dy=0.03):
        u, w = np.rint(([0.86, 1.32] - x[::-1]) * scale).astype(int)
        a = round(dy * scale)
        return light[max(0, w - a) : w + a, max(0, u - a) : u + a]

    for x, w, l, a, bed, fill, edge in paths:
        yaw = bed_bearing(a - phi)
        if kind == 'hub':
            if not 0.031 < w < 0.113 or not 0.048 < l < 0.128 or l > w * 2.05 or fill > 0.919:
                continue
            patch = near(x, 0.012)
            large = near(x, 0.022)
            if patch.size < 10:
                continue
            contrast = (np.percentile(large, 83) - np.percentile(patch, 12)) / max(
                55.0, np.percentile(large, 83)
            )
            circ = 4 * np.pi * cv2.contourArea(edge) / max(1, cv2.arcLength(edge, True) ** 2)
            error = 6.0 * abs(w - 0.073) + 6.0 * abs(l - 0.082) + 1.32 * abs(fill - 0.745)
            score = 1.0 - error + 0.28 * contrast + 0.12 * circ + 0.5 * (bed - 0.8)
            # A centered circular hole is more indicative than an isolated glint.
            if contrast < 0.15 and bed < 0.855:
                score -= 0.20
            add(score, x, phi, w, l)
        elif kind == 'block':
            yaw = bed_bearing(a - phi - np.pi / 2)
            if not 0.03 < w < 0.111 or not 0.12 < l < 0.241 or l / w < 1.59 or fill < 0.65 or abs(yaw) > 0.71:
                continue
            score = (
                1.17
                - 5.0 * abs(w - 0.067)
                - 2.8 * abs(l - 0.179)
                - 0.57 * abs(yaw)
                - 0.51 * abs(fill - 0.94)
                + 0.44 * (bed - 0.79)
            )
            add(score, x, bed_bearing(a - np.pi / 2), w, l)
        elif kind == 'bridge':
            if (
                0.041 < w < 0.14
                and 0.095 < l < 0.269
                and l > 1.34 * w
                and abs(yaw) < 0.69
                and 0.305 < fill < 0.985
            ):
                score = (
                    1.00
                    - 3.4 * abs(w - 0.088)
                    - 1.94 * abs(l - 0.151)
                    - 0.33 * abs(fill - 0.765)
                    - 0.53 * abs(yaw)
                    + 0.34 * (bed - 0.746)
                )
                if fill > 0.945 and l > 0.174:
                    score -= 0.23
                add(score, x, bed_bearing(a), w, l)
            # On a shadowed bridge one raised tab often separates from the web.
            if (
                0.011 < w < 0.05
                and 0.044 < l < 0.148
                and abs(bed_bearing(yaw - np.pi / 2)) < 0.55
                and l > w * 1.75
            ):
                R = bed_turn(phi)
                for y, W, L, A, B, F, E in paths:
                    dx, dy = (x - y) @ R
                    if abs(dy) > 0.029:
                        continue
                    if 0.082 < dx < 0.232 and W < 0.052 and 0.052 < L < 0.157:
                        if abs(bed_bearing(A - a)) > 0.45 or abs(L - l) > 0.052:
                            continue
                        score = (
                            1.26
                            - 6.0 * abs(dy)
                            - 1.85 * abs(dx - 0.127)
                            - 3.0 * abs(l - 0.077)
                            + 0.23 * (bed + B - 1.4)
                        )
                        add(score, 0.5 * (x + y), bed_bearing(a - np.pi / 2), l, dx + 0.5 * (w + W))
                    elif (
                        0.043 < abs(dx) < 0.149
                        and 0.044 < W < 0.135
                        and 0.061 < L < 0.19
                        and abs(dx) - L * 0.5 < 0.069
                    ):
                        # Fit the second tab by the opposite end of the visible web.
                        span = abs(dx) + 0.5 * (w + L)
                        if not 0.10 < span < 0.245:
                            continue
                        c = x + R[:, 0] * np.sign(dx) * (0.5 * w - 0.5 * span)
                        conf = (
                            0.972
                            - 6.0 * abs(dy)
                            - 2.4 * abs(span - 0.147)
                            - 3.0 * abs(l - 0.077)
                            + 0.23 * (bed + B - 1.4)
                        )
                        add(conf, 0.65 * c + 0.35 * (x + y) * 0.5, bed_bearing(a - np.pi / 2), l, span)
    if dbg:
        return lip, paths, votes, im
    return lip, sorted(votes, key=lambda t: -t[0])


def plane_z(d):
    return float(np.clip(d.rel[2] - 0.022, 0.74, 0.817))


def setpoint(kind):
    return dict(hub=0.014, block=0.005, bridge=0.002)[kind]


def bed_fuse(views, kind, h, prior, far=False):
    # A consistent image cluster can choose either instance in the same tray.
    # The weak prompt-conditioned prior distinguishes repeated trays.
    packs = [bed_points(v, h, kind) for v in views]
    lips = [y for y, _ in packs if y is not None and y[2] > 0.38]
    phi = float(np.median([y[1] for y in lips])) if lips else 0.0
    R = bed_turn(phi)
    style = kind == 'block'
    best = None
    tested = []
    for i, (_, pack) in enumerate(packs):
        for row in pack[:8]:
            if row[0] < 0.42:
                continue
            xy = np.asarray(row[1:3])

            def valid(e):
                return (
                    np.linalg.norm(e[1:3] - xy) < 0.078
                    and abs(e[6] - row[6]) < 0.082
                    and abs(e[5] - row[5]) < 0.053
                )

            group = [(i, row)]
            for j, (_, other) in enumerate(packs):
                if i == j:
                    continue
                keep = [q for q in other if valid(q)]
                if not keep:
                    continue
                chosen = max(keep, key=lambda q: q[0] - 8 * np.linalg.norm(q[1:3] - xy))
                group.append((j, chosen))
            m = len(group)
            rows = np.array([e for _, e in group])
            eyes = np.stack([views[j].eye for j, _ in group])
            ray = (rows[:, 1:3] - eyes[:, :2]) / (h - eyes[:, 2:])
            r = ray - ray.mean(0)
            y = rows[:, 1:3] - rows[:, 1:3].mean(0)
            z = h + np.clip(-np.sum(r * y) / (0.023 + np.sum(r * r)), -0.049, 0.046)
            pts = rows[:, 1:3] + (z - h) * ray
            c = np.mean(pts, axis=0)
            incons = np.mean(np.linalg.norm(pts - c, axis=1))
            if incons > 0.028:
                continue
            separation = np.linalg.norm(c - prior[:2])
            if separation > (0.403 if far else 0.491):
                continue
            # Prefer pairs of alike components. A distant rectangular end cap
            # should not be selected in place of a pair of round parts.
            pair = 0.0
            for j, e in group:
                for other in packs[j][1]:
                    if other is e or other[0] < 0.55:
                        continue
                    d = abs((np.asarray(e[1:3]) - other[1:3]) @ R)
                    if style:
                        d = d[::-1]
                    if d[0] < 0.058 and 0.079 < d[1] < 0.21:
                        pair += 1.0 / m
                        break
            strength = np.mean(rows[:, 0]) + 0.205 * min(m, 3) + 0.26 * pair - 9.0 * incons
            if style and not far:
                strength += 0.083 * (c[0] > 0.363)
            score = strength - (1.18 if far else 1.37) * separation
            if not lips:
                score -= 0.12
            if best is None or score > best[0]:
                best = (
                    float(score),
                    np.r_[c, z + setpoint(kind)],
                    float(np.median(rows[:, 5])),
                    float(np.median(rows[:, 6])),
                    m,
                    phi,
                    float(incons),
                    float(pair),
                )
    if best is None:
        return
    if best[0] < (0.71 if far else 0.64) or (best[4] < 2 and best[7] < 0.4 and best[0] < 1.02):
        return
    return best


def bed_pose_near(g, kind, h, frame, p):
    z = plane_z(g.d)
    pack = bed_points(frame, z, kind)
    lip = pack[0]
    if lip is None:
        return
    d, phi, level = lip
    if level < 0.32 or not 0.078 < d < 1.08 or abs(phi) > 0.68:
        return
    R = bed_turn(phi)
    first = bed_fuse([frame], kind, z, p, True)
    aim = p.copy() if first is None else first[1].copy()
    # Step up to the workbench without assuming a visible workpiece.
    yaw = phi + np.clip(g.d.offset, -0.16, 0.23)
    standoff = 0.267 if kind == 'block' else 0.302
    contact = R.T @ aim[:2]
    side = contact[1] - (bed_turn(yaw - phi) @ np.r_[0.424, -0.148])[1]
    if first is None:
        side = np.clip(side, -0.193, 0.193)
    drift = np.clip(d - standoff, -0.163, 0.496)
    shift = R @ np.r_[drift, side]
    return aim, shift, yaw, phi, d


def choose_close(g, kind, guess):
    view = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    shots = yield from g.scan(guess, 0.289, 0.083)
    result = bed_fuse([view, *shots], kind, plane_z(g.d), guess)
    if result is not None:
        s, _, w, l, n, phi, err, pair = result
        p = sharpen([view, *shots], kind, result)
        result = (s, p, w, l, n, phi, err, pair)
        g.log.append(('pickout', g.steps, kind, *p, w, l, s, n, phi, err, pair))
    return result, shots


def bed_correct(g, h, kind, probe):
    aim, step, yaw, heading, edge = probe
    g.log.append(('bench', g.steps, kind, *step, yaw, heading, edge))
    walkout = yield from g.walk_to(step, yaw, True)
    guess = np.r_[bed_turn(-walkout[2]) @ (aim[:2] - walkout[:2]), aim[2]]
    guess[:2] = np.clip(guess[:2], [0.342, -0.257], [0.466, -0.064])
    choice, shots = yield from choose_close(g, kind, guess)
    if choice is not None:
        s, p, w, l, n, phi, err, pair = choice
        desired = np.r_[0.422, -0.15]
        delta = phi + np.clip(g.d.offset, -0.13, 0.255)
        delta = np.clip(delta, -0.42, 0.42) if abs(phi) < 0.52 else 0.0
        goal = p[:2] - bed_turn(delta) @ desired
        if (
            abs(p[1] - desired[1]) > 0.058
            or abs(p[0] - desired[0]) > (0.032 if kind == 'hub' else 0.057)
            or abs(delta) > 0.34
        ) and s > 0.698:
            front = bed_points(shots[0], plane_z(g.d), kind)[0]
            lim = front[0] - 0.16 if front is not None else 0.106
            goal[0] = np.clip(goal[0], -0.236, min(0.162, max(-0.04, lim)))
            goal[1] = np.clip(goal[1], -0.373, 0.373)
            if np.linalg.norm(goal) > (0.028 if kind == 'hub' else 0.037) or abs(delta) > 0.13:
                g.log.append(('recentre', g.steps, *goal, delta))
                more = yield from g.walk_to(goal, delta, True)
                guess = np.r_[bed_turn(-more[2]) @ (p[:2] - more[:2]), p[2]]
                choice2, _ = yield from choose_close(g, kind, guess)
                if choice2 is not None and np.linalg.norm(choice2[1] - guess) < 0.144:
                    choice = choice2
                else:
                    choice = (s, guess, w, l, n, phi - more[2], err, pair)
    if choice is None:
        stereo = stereo_points
        geometry = locate_geometry
        cloud = stereo(*shots, guess, extent=0.325)
        other = geometry(cloud, g.d, guess, g.d.offset)
        if other is not None and np.linalg.norm(other[0][:2] - guess[:2]) < 0.184:
            p, s, _, stats = other
            g.geometric = stats
        else:
            p = guess
            g.geometric = None
        g.pick_turn = float(g.d.offset)
        g.log.append(('uncertain_bed', g.steps, *p))
    else:
        s, p, w, l, n, phi, err, pair = choice
        g.pick_turn = float(np.clip(-phi, -0.48, 0.48))
        g.geometric = np.r_[s, *p, w, l, 0.014, 500.0, 0.0]
    p = p.copy()
    p[:2] = np.clip(p[:2], [0.305, -0.29], [0.514, 0.056])
    p[2] = np.clip(p[2], g.d.rel[2] - 0.07, g.d.rel[2] + 0.045)
    g.bed_kind = kind
    g.log.append(('workpiece', g.steps, kind, *p))
    return p


def bed_precise(view, p, kind):
    if kind in ('hub', 'bridge'):
        pivot = hole(view, p, kind, 0.029)
        if pivot is not None and pivot[0] > 0.43:
            return pivot[0], np.r_[pivot[1], p[2]], 0.0
    h = p[2] - setpoint(kind)
    lip, votes = bed_points(view, h, kind)
    if not votes:
        return
    candidates = []
    for r in votes:
        distance = np.linalg.norm(p[:2] - r[1:3])
        if r[0] < 0.59 or distance > 0.061:
            continue
        target = np.r_[r[1:3], p[2]]
        if kind == 'hub':
            target[:2] -= np.clip(0.56 * (r[6] - r[5]), 0.0, 0.019) * bed_turn(r[4])[:, 0]
        if kind == 'bridge':
            target[:2] -= np.clip(0.26 * (0.162 - r[6]), 0.0, 0.012) * bed_turn(r[4])[:, 0]
        candidates.append((r[0] - 5.0 * distance, target, r[4]))
    if candidates:
        return max(candidates, key=lambda r: r[0])


def hole(v, p, kind, limit=0.038):
    # Use a dark centre surrounded by lighter metal, rather than the centroid of
    # a partially hidden outline. Geometry of a small circle on the contact plane.
    plane_h = p[2] - (0.018 if kind == 'bridge' else 0.0)
    im, scale = bed_plane(v, plane_h)
    u, w = np.rint(([0.86, 1.32] - p[1::-1]) * scale).astype(int)
    radius = 34
    crop = im[w - radius : w + radius, u - radius : u + radius]
    if crop.shape[:2] != (68, 68):
        return
    _, gray, y = bed_palette(crop)
    contrast = y[gray]
    if len(contrast) < 100:
        return
    high = np.percentile(contrast, 84)
    best = None
    for k in (0.43, 0.62):
        mask = (y < max(22.0, k * high)).astype('B')
        for e in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(e)
            if area < (2.5 if kind == 'bridge' else 13.0) or area > (47.0 if kind == 'bridge' else 148.0):
                continue
            a, b, H, W = cv2.boundingRect(e)
            if min(H, W) / max(W, H) < 0.52 or area / (H * W) < 0.28:
                continue
            uv = np.r_[a + (H - 1) * 0.5, b + (W - 1) * 0.5]
            dist = np.linalg.norm(uv - radius) / scale
            if dist > limit:
                continue
            theta = np.arange(12) * np.pi / 6
            x, z = np.rint(
                uv[:, None] + (0.55 * max(H, W) + 2.0) * np.array([np.cos(theta), np.sin(theta)])
            ).astype(int)
            if min(x.min(), z.min(), 67 - x.max(), 67 - z.max()) < 0:
                continue
            surrounding = np.mean((y[z, x] > high * 0.62) & gray[z, x])
            if surrounding < 0.74:
                continue
            q = surrounding - 0.072 * abs(0.5 * (W + H) - (4 if kind == 'bridge' else 9)) - 7.0 * dist
            if best is None or q > best[0]:
                best = (q, uv2xy(uv + [u - radius, w - radius], scale))
    return best


def sharpen(views, kind, result):
    _, p, W, L, _, phi, _, _ = result
    p = p.copy()
    if kind == 'block':
        return p
    d = bed_turn(phi)[:, 0]
    if kind == 'hub':
        c = np.clip(0.56 * (L - W), 0.0, 0.019)
    else:
        c = np.clip(0.26 * (0.162 - L), 0.0, 0.012)
    prior = p[:2] - c * d
    estimates = []
    for v in views:
        estimate = hole(v, p, kind)
        if estimate is not None and estimate[0] > 0.28 and np.linalg.norm(estimate[1] - prior) < 0.029:
            estimates.append(estimate[1])
    if estimates:
        z = np.median(estimates, axis=0)
        weight = 0.92 if len(estimates) >= 2 else 0.64
        p[:2] = prior + weight * (z - prior)
    else:
        p[:2] = prior
    return p


# Colour-assisted geometry for small retail products.
def caps(v, z, prior):
    r, g, b = cv2.split(v.rgb.astype('f'))
    mask = ((r > 45) & (r > 1.76 * g + 8) & (r > 1.66 * b + 10)).astype('B')
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), 'B'))
    cc = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i, ((x, y, w, h, n), (u, vv)) in enumerate(zip(cc[2][1:], cc[3][1:]), 1):
        if n < 21 or y < 2 or max(w, h) > 122:
            continue
        # Pair the cap and broad label of the same bottle. Both are very red.
        axis = sight_unproject(np.array([u]), np.array([vv]), z + 0.23, v.eye, v.r, v.pitch)[0]
        if not 0.19 < axis[0] < 1.58:
            continue
        xy = sight_unproject(np.array([x, x + w]), np.array([vv, vv]), z + 0.23, v.eye, v.r, v.pitch)
        if not 0.018 < np.linalg.norm(xy[0] - xy[1]) < 0.073:
            continue
        for u1, v1, w1, h1, n1 in cc[2][1:]:
            if not 0.725 * w < h1 < 4.7 * w or n1 < 1.25 * n or not 1.26 * w < w1 < 3.32 * w:
                continue
            if not y + h < v1 < y + 5.0 * w or abs((u1 + w1 * 0.5) - u) > 1.07 * w:
                continue
            ray = axis[:2] - v.eye[:2]
            q = axis[:2] + ray * 0.006 / np.linalg.norm(ray)
            loss = np.linalg.norm(prior[:2] - q)
            if loss < 0.48:
                out.append((loss, q))
    if out:
        return min(out, key=lambda q: q[0])[1]


def grocery_drink(shots, d, center):
    z = 0.89 if d.target[2] > 0.9 else 0.75
    a = [p for v in shots if (p := caps(v, z, center)) is not None]
    if not a:
        return
    q = np.median(a, axis=0)
    return np.r_[q, z + 0.119]


def grocery_display(v, z, prior, orient=False):
    r, g, b = cv2.split(v.rgb.astype('f'))
    blue = (b > 28) & (b > r * 1.12 + 6) & (b > g * 1.17 + 6)
    y, x = np.where(blue)
    if len(x) < 55:
        return
    # Find the navy upper lid. Reproject all candidate top edges to one plane.
    mask = cv2.morphologyEx(blue.astype('B'), cv2.MORPH_CLOSE, np.ones((4, 6), 'B'))
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < 28:
            continue
        u, vv, w, h = cv2.boundingRect(c)
        if vv < 2 or u < 2 or w < 12 or (u + w) > 637:
            continue
        pts = sight_unproject(*c[:, 0].T, z, v.eye, v.r, v.pitch)[:, :2]
        center, wh, deg = cv2.minAreaRect(pts.astype('f'))
        a, b = sorted(wh)
        high = z > 1.04
        if high and (center[0] < 0.296 or h > w * 0.867):
            continue
        if not (0.004 < a < 0.081 and (0.057 if high else 0.073) < b < 0.182):
            continue
        err = np.linalg.norm(np.array(center) - prior[:2])
        if err > (0.46 if high else 0.31):
            continue
        yaw = (np.deg2rad(deg) + (np.pi * 0.5 if wh[0] < wh[1] else 0.0) + np.pi * 0.5) % np.pi - np.pi * 0.5
        value = np.r_[center, yaw] if orient else np.array(center)
        out.append((err + abs(0.14 - b) * 1.9 + 0.83 * abs(a - 0.038), value))
    if out:
        return min(out, key=lambda k: k[0])[1]


def grocery_carton(shots, d, center):
    z = 0.94 if d.target[2] < 0.91 else 1.11
    pts = [p for v in shots if (p := grocery_display(v, z, center)) is not None]
    if not pts:
        return
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[1]) > 0.05:
        return
    return np.r_[np.mean(pts, axis=0), z - 0.111]


def grocery_basket(v, height=1.02):
    # Top of the isolated orange handle and the direction of its longest edge.
    stripes = wirebar_stripes
    r, g, b = cv2.split(v.rgb.astype('f'))
    orange = ((r > 1.13 * g + 5) & (g > 1.35 * b + 6) & (r > 79) & (r > 1.94 * b + 17)).astype('B')
    count, cc, stats, _ = cv2.connectedComponentsWithStats(orange)
    if count < 2:
        return
    idx = 1 + np.argmax(stats[1:, 4])
    if stats[idx, 4] < 780:
        return
    y, x = np.where(cc == idx)
    tip = np.array([np.median(x[y <= y.min() + 4]), y.min() + 4])
    far = sight_unproject(tip[:1], tip[1:], height, v.eye, v.r, v.pitch)[0, :2]
    if not 0.41 < far[0] < 1.49 or abs(far[1]) > 0.74:
        return
    lines = []
    for q, p, ang, w, crop in stripes(v, height):
        if w < 0.117 or abs(ang) < 0.73:
            continue
        axis = bed_turn(ang)[:, 1]
        if axis[0] < 0:
            axis = -axis
        dist = abs((p[:2] - far) @ np.r_[axis[1], -axis[0]])
        s = q + w - min(4 * dist, 0.88)
        if dist < 0.097:
            lines.append((s, axis))
    if not lines:
        return
    ax = max(lines, key=lambda x: x[0])[1]
    c = far - 0.269 * ax
    return c, ax


POUR = (-0.053, -0.085, 0.054, 0.008, -0.012, 0.073, 0.126, 0.058, 0.008, 0.107, 94, 51)


def grocery_pour(g, h, values=POUR):
    exp, yawmat = servo_exp, balance_yawmat
    back, side, high, dx, dy, above, yaw, bend, roll, pitch, duration, lower = getattr(g, 'soda_route', values)
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    seen = grocery_basket(v)
    if seen is None:
        center = np.array([0.596, -0.041])
        ax = np.array([0.94, 0.341])
    else:
        center, ax = seen
    across = np.r_[-ax[1], ax[0]]
    if not hasattr(g, 'soda_route') and (center + back * ax + side * across)[0] + dx > 0.616:
        # A distant near corner needs more elevation and trunk extension so
        # the bottle bottom clears the rim before the fingers relax.
        back, side, high, above, bend = -0.077, -0.108, 0.095, 0.128, 0.132
    dest = center + back * ax + side * across
    g.log.append(('edge_rail', g.steps, *center, *ax, *dest))
    g.stage = 'deliver'
    tool, Q = g.b.tools(g.pad)
    now = tool[h].copy()
    R = exp(np.r_[roll, pitch, 0.0]) @ Q[h]
    p = np.r_[np.clip(dest[0] + dx, 0.322, 0.601), np.clip(dest[1] + dy, -0.328, 0.14), 1.037 + high]
    w = np.r_[np.clip(yaw + (p[1] + 0.15) * 1.2, -0.36, 0.6), 0.0, 0.122]
    yield from g.move_tool(h, now + [0.0, 0.0, above], Q[h].copy(), 43)
    yield from g.move_tool(h, p + [0.0, 0.0, above], R, int(duration), tilt=[bend, 0.0], waist=w)
    yield from g.move_tool(h, p, R, int(lower))
    g.stage = 'release'
    yield from g.move_tool(h, p, R, 37, np.zeros(7))
    yield from g.wait(18)
    g.stage = 'withdraw'
    yield from g.move_tool(h, p + [0.0, -0.026, 0.134], R, 56)
    # A released article can rock against a wire bottom long after the
    # withdrawal. Allow it time to settle before ending the movement.
    yield from g.wait(114, True)
    yield from g.wait(339)


def grocery_narrow_bar(v, z=1.16):
    # An end-on orange rail can be only a few dozen pixels long.
    # Use the increase in apparent width toward the nearer post.
    r, g, b = cv2.split(v.rgb.astype('f'))
    o = ((r > 1.10 * g + 8) & (g > 1.27 * b + 5) & (r > 48) & (r > 1.78 * b + 12)).astype('B')
    n, cc, stats, _ = cv2.connectedComponentsWithStats(o)
    if n < 2 or stats[1:, 4].max() < 3640:
        return
    y, x = np.where(cc == 1 + np.argmax(stats[1:, 4]))
    y0 = y.min()
    if y0 < 4 or y0 > 129:
        return
    top = x[y <= y0 + 4]
    if len(top) < 7 or np.ptp(top) > 20:
        return
    local = x[(y >= y0 + 26) & (y <= y0 + 34)]
    if len(local) < 29 or not 12 <= np.ptp(local) <= 66:
        return
    p = sight_unproject(
        np.r_[np.median(top), np.median(local)], np.r_[y0 + 4, y0 + 30], z, v.eye, v.r, v.pitch
    )[:, :2]
    v = p[0] - p[1]
    if not 0.245 < np.linalg.norm(v) < 0.714 or abs(v[1]) > 0.25:
        return
    u = v / np.linalg.norm(v)
    c = p[0] - 0.269 * u
    if not 0.42 < c[0] < 1.04 or abs(c[1]) > 0.52:
        return
    return c, u


# Compact objects just above a low padded surface, with a rounded upper portion.
def compact(palette, cloud, expected):
    if len(cloud) < 75:
        return
    # Use a band above the support. A horizontal sheet is a poor grasping target.
    p = cloud[:, :3]
    z = p[:, 2] - expected[2]
    d = np.linalg.norm(p[:, :2] - expected[:2], axis=1)
    rgb = cloud[:, 4:7]
    ok = (z > -0.026) & (z < 0.151) & (d < 0.289)
    if np.sum(ok) < 85:
        return
    x = p[ok]
    a = response(rgb[ok], palette)
    r, g, b = rgb[ok].T
    skin = (r > 1.13 * g) & (g > 1.08 * b) & (r > 49) & (r > 1.33 * b)
    candidates = []
    for y in shapes_components(x[(a > 0.155) | skin], 0.009, 1):
        if len(y) < 82:
            continue
        low, top = np.percentile(y, [3, 97], axis=0)
        length = top - low
        if not 0.05 < length[2] < 0.28 or max(length[:2]) > 0.30 or max(length[:2]) < 0.062:
            continue
        mid = 0.5 * (low + top)
        facing = mid[:2] / max(0.13, np.linalg.norm(mid[:2]))
        mid[:2] += facing * 0.011
        mid[2] = np.clip(top[2] - 0.094, expected[2] - 0.014, expected[2] + 0.059)
        dist = np.linalg.norm(mid[:2] - expected[:2])
        score = 0.64 + np.clip(len(y) / 4200.0, 0.0, 0.5) - dist * 2.4 - 1.3 * abs(0.16 - length[1])
        candidates.append((score, mid, length))
    if candidates:
        s, center, dims = max(candidates, key=lambda a: a[0])
        if s > 0.168:
            return center, s, np.r_[s, center, dims, -1.0]


def softbody_aim(g):
    d = g.d
    h = d.active[0]
    p, ang, level = g.look()
    direction = ang * d.axis_quality + d.offset
    center = d.target.copy()
    if np.linalg.norm(p[:2] - center[:2]) < (0.452 if level > 0.234 else 0.235):
        center[:2] += 0.63 * (p[:2] - center[:2])
    for j in range(2):
        shots = yield from g.scan(center, 0.241, 0.068)
        points = stereo_points
        cloud = points(*shots, center, extent=0.31)
        found = compact(d.colors, cloud, center)
        if found is not None:
            p, s, size = found
            if np.linalg.norm(p[:2] - center[:2]) < (0.113 if j else 0.24):
                # If one connected region includes the pillow border,
                # downweight its lateral extent against the first bearing.
                if j and size[5] > 0.239:
                    p = 0.65 * center + 0.35 * p
                center = p.copy()
                g.geometric = size
                g.log.append(('compact', g.steps, *p, *size[4:7], s))
        if j:
            break
        angle = np.clip(direction, -0.38, 0.38)
        yawmat, SIDES = balance_yawmat, balance_SIDES
        x = getattr(g, 'reach_x', 0.524)
        proposed = center[:2] - yawmat(angle)[:2, :2] @ np.r_[x, getattr(g, 'reach_y', 0.173 * SIDES[h])]
        step = yield from g.walk_to(proposed, angle, True)
        center[:2] = yawmat(-step[2])[:2, :2] @ (center[:2] - step[:2])
        g.pick_turn = step[2] - ang
    center[2] = np.clip(center[2], d.target[2] - 0.01, d.target[2] + 0.049)
    return center


def stripes_sticker(e):
    im = e.rgb
    r, g, b = np.moveaxis(im.astype(np.int16), -1, 0)
    tan = (r > 85) & (r > g * 1.053) & (g > b * 1.16) & (r > b + 41)
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    flat = (np.ptp(im, axis=2) < 43) & (gray > 134)
    gy = gray.astype('f')
    edge = (np.minimum(gy - np.roll(gy, -1, axis=1), gy - np.roll(gy, 1, axis=1)) > 8.0) | (
        np.minimum(np.roll(gy, -2, axis=1) - gy, np.roll(gy, 2, axis=1) - gy) > 12.0
    )
    dark = cv2.dilate(edge.astype('uint8'), np.ones((4, 5), 'uint8'))
    mask = cv2.morphologyEx(tan.astype('uint8'), cv2.MORPH_CLOSE, np.ones((4, 4), 'uint8'))
    groups, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    proposals = []
    for contour in sorted(groups, key=cv2.contourArea, reverse=True)[:12]:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 78 or h < 29 or w > 421 or h > 308 or cv2.contourArea(contour) < w * h * 0.219:
            continue
        hull = cv2.convexHull(contour)
        core = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
        pixels = flat & (core > 0)
        m = cv2.morphologyEx(pixels.astype('uint8'), cv2.MORPH_CLOSE, np.ones((6, 13), 'uint8'))
        n, ids, info, cents = cv2.connectedComponentsWithStats(m)
        for j in range(1, n):
            i, k, dx, dy, npx = info[j]
            if (
                dx < 38
                or dy < 6
                or dx / w < 0.217
                or dy / h > 0.88
                or dx > w * 0.91
                or npx < 311
                or dx < 1.08 * dy
            ):
                continue
            ink = dark[ids == j].mean()
            if ink < 0.09:
                continue
            if pixels[ids == j].mean() < 0.264:
                continue
            proposals.append((ink + min(0.44, npx / 4750.0), cents[j], (i, k, dx, dy)))
    return max(proposals, key=lambda z: z[0]) if proposals else None


TILT = np.r_[
    -1.200484, 0.060918, 0.329017, -2.809206, 1.002659, 0.355024, 1.316724, -0.588088, 0.635838, 1.318787
]


def stripes_point(g, h, p, U, low=0.254, high=0.36, ab=0.177, xoff=0.0, focus=0.60, axis=0.0):
    # A pointing posture chosen by forward kinematics on the robot alone.
    # Sweep the unknown yaw and grip deflection. No ray or readout is available.
    SIDES, ARM, MIRROR = balance_SIDES, servo_ARM, action_MIRROR
    s = SIDES[h]
    eye = getattr(g, 'printed', None)
    base = TILT.copy()
    if eye is None:
        shift = 0.0
    else:
        shift = np.clip(np.arctan2(s * eye[1], eye[0]) + 0.221, -0.331, 0.331)
    base[0] += focus * shift
    base[2] += xoff
    base[8] += axis
    if s < 0:
        base[:2] *= -1.0
        base[3:] *= MIRROR
    g.stage = 'aim'
    for i, (swing, tilt, bend) in enumerate(
        [
            (0.0, 0.0, 0.0),
            (-low, 0.053, 0.0),
            (high, -0.071, 0.0),
            (-high, -ab, 0.08),
            (-high * 1.38, -ab, 0.14),
            (high, 0.113, -0.098),
            (-high * 1.41, 0.149, -0.137),
            (-0.21, -ab * 0.66, 0.095),
        ]
    ):
        q = g.b.q.copy()
        q[12:15] = base[:3] + [s * swing, 0.0, tilt]
        q[ARM[h]] = base[3:]
        q[ARM[h, 5]] += bend
        q[ARM[h, 6]] -= 0.44 * bend * s
        yield from g.joints(q, 117 if not i else 71, tilt=[0.274, 0.0])
        yield from g.wait(21 if not i else 8)
        g.stage = 'sweep'


# Locate the end of a line of binders and grip its exposed spine.
def bindings_grip_locate(v):
    r, g, b = v.rgb.astype(float).transpose(2, 0, 1)
    blue = (b > 20) & (g < 0.983 * b) & (g > 0.615 * b) & (b > 1.31 * r) & (g > 1.085 * r)
    blobs = cv2.morphologyEx(blue.astype('B'), cv2.MORPH_CLOSE, np.ones((7, 4), 'B'))
    # Include the label if it splits the front in two parts.
    all_c = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    hull = np.zeros_like(blobs)
    for c in all_c:
        x, y, w, h = cv2.boundingRect(c)
        if cv2.contourArea(c) > 1730 and h > 67 and 0.12 * h < w < 3.24 * h:
            cv2.drawContours(hull, [c], 0, 1, cv2.FILLED)
    yy, xx = np.where(hull)
    if len(xx) < 3907:
        return
    # The bottom edge remains visible when a hand occludes the top of the label.
    bottom = sight_unproject(xx, yy, 0.665, v.eye, v.r, v.pitch)
    col = np.percentile(bottom[:, 0], 3.0)
    q = bottom[(bottom[:, 0] < col + 0.045) & (abs(bottom[:, 1]) < 0.55)]
    if len(q) < 90:
        return
    y = np.percentile(q[q[:, 0] <= np.min(q[:, 0]) + 0.014, 1], 1.5)
    edge = q[q[:, 1] < y + 0.047, :2]
    if len(edge) < 25:
        return
    x = np.percentile(edge[:, 0], 2.0) - 0.004
    if not 0.292 < x < 0.644 or y > 0.01:
        return
    return np.r_[x, y + 0.026, 0.665]


DEFAULT = (
    0.057,
    -0.006,
    0.131,
    -0.325,
    -0.34,
    0.074,
    0.04,
    0.01,
    0,
    0.67,
    1,
    0.006,
    0.002,
    0.004,
    0.197,
    0.163,
    0.125,
    0.019,
    0.299,
    0.258,
    1.037,
)


def bindings_grip_seize(g, h):
    (
        dx,
        dy,
        z,
        roll,
        ang,
        pitch,
        thumb,
        base,
        tip,
        oppo,
        curl,
        x2,
        y2,
        z2,
        lean,
        back,
        waist,
        raise_by,
        cx,
        cy,
        cz,
    ) = getattr(g, 'spine_motion', DEFAULT)
    a = g.spine
    p = a + np.r_[dx, dy + 0.293 * z, z]
    R = Rotation.from_euler('ZYX', [ang, pitch, roll]).as_matrix()
    fingers = -np.r_[thumb, base, tip, 0.0, 0.0, 0.0, 0.0]
    closed = -np.r_[0.0, oppo, 0.7, -curl, -1.5, -curl, -1.5]
    bias = np.r_[x2, y2, z2]
    g.log.append(('spine', g.steps, *a, *p))
    yield from g.upper(
        h, p, R, opened=fingers, displace=[-back, 0.022, 0.005], lean=lean, waist=[waist, 0.0, 0.132]
    )
    yield from g.grip(h, p, R, closed, bias)
    g.stage = 'extract'
    back, side, up, take, turn, slope, bend, x, y, z = getattr(
        g, 'folder_motion', (0.31, 0.09, 0.02, 98, 0.0, 0.0, 0.0, 0.255, 0.277, 0.992)
    )
    slide = p + [-back, -side, up]
    J = Rotation.from_euler('ZYX', [turn, slope, bend]).as_matrix() @ R
    yield from g.move_tool(h, slide, J, int(take))
    g.stage = 'lift'
    lift = np.r_[x, -y, z]
    yield from g.move_tool(h, lift, J, 89, tilt=[0.065, 0.0], waist=[0.17, 0.0, 0.067])
    yield from g.wait(52)
    g.hoisted = lift
    load = g.detect_load(h)
    g.gripped = load > 0.228
    if g.gripped:
        yield from g.transfer(g.d.effects[0], p, R, (h,))
    else:
        g.log.append(('lost_file', g.steps, load))


def bindings_grip_shelve(g, h):
    # The trailing bottom corner of a binder can sag below the worktop
    # while its spine is still in the hand. Raise it without twisting.
    exp = servo_exp
    dx, dy, dz, yaw, pitch, roll, lean, twist, n, dip, step, side = getattr(
        g, 'file_motion', (0.291, 0.184, 0.118, 0.0, 0.0, 0.0, 0.152, 0.159, 134, 0.063, 0.0, 0.0)
    )
    X, W = g.b.tools(g.pad)
    p = X[h].copy()
    Q = W[h].copy()
    g.stage = 'clear_edge'
    high = p + np.r_[0.011, 0.013, dz]
    yield from g.move_tool(h, high, Q, 74)
    if abs(step) + abs(side) > 0.022:
        yield from g.loaded(
            (h,),
            [step, side],
            0.0,
            sway=0.595,
            step=0.069,
            stiffness=1.05,
            mass=0.0,
            pause=11,
            swing=25,
            transfer=16,
            height=0.029,
            T=0.301,
            maxturn=0.24,
            init=16,
            end=24,
            ramp=16,
        )
    aim = p + np.r_[dx, dy, dz]
    g.stage = 'deliver'
    W = balance_yawmat(yaw) @ exp(np.r_[roll, pitch, 0.0]) @ Q
    g.log.append(('file_lip', g.steps, *p, *aim))
    yield from g.move_tool(h, aim, W, int(n), tilt=[lean, 0.0], waist=[twist, 0.0, 0.101], orient=0.077)
    target = aim + np.r_[0.021, 0.0, -dip]
    yield from g.move_tool(h, target, W, 59, tilt=[lean + 0.016, 0.0])
    yield from g.wait(19)
    g.stage = 'release'
    yield from g.move_tool(h, target, W, 58, np.zeros(7))
    yield from g.wait(21)
    g.stage = 'withdraw'
    yield from g.move_tool(h, target + np.r_[-0.184, 0.02, 0.156], W, 79, tilt=[0.084, 0.0])
    yield from g.wait(84, True)


# A coloured rail on two uprights or the slender top edge of a low basket.
def wirebar_stripes(e, z):
    rgb = e.rgb
    r, g, b = [v.astype('f') for v in cv2.split(rgb)]
    orange = (r > 1.12 * g + 6) & (g > 1.27 * b + 3) & (r > 54) & (r > 1.65 * b + 18)
    u = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(orange.astype('B') * 255)[0]
    if u is None:
        return []
    u = u[:, 0].reshape(-1, 2, 2)
    lengths = np.linalg.norm(u[:, 0] - u[:, 1], axis=1)
    valid = lengths > 43
    u = u[valid]
    if not len(u):
        return []
    v = sight_unproject(u[..., 0], u[..., 1], z, e.eye, e.r, e.pitch)
    q = v[:, 1] - v[:, 0]
    width = np.linalg.norm(q, axis=1)
    center = v.mean(axis=1)
    select = (
        (width > 0.125)
        & (width < 0.685)
        & (center[:, 0] > 0.12)
        & (center[:, 0] < 1.29)
        & (abs(center[:, 1]) < 1.04)
    )
    u = u[select]
    width = width[select]
    if not len(u):
        return []
    slope = u[:, 1] - u[:, 0]
    norm = np.c_[slope[:, 1], -slope[:, 0]] / np.linalg.norm(slope, axis=1)[:, None]
    off = np.array([-16.0, -10.0, -5.0, -2.0, 2.0, 5.0, 10.0, 16.0])
    ix = (
        u[:, 0, None, None, :]
        + slope[:, None, None, :] * np.linspace(0.04, 0.96, 23)[None, :, None, None]
        + off[None, None, :, None] * norm[:, None, None, :]
    )
    x, y = np.rint(ix).astype(int).transpose(3, 0, 1, 2)
    values = orange[y.clip(0, 479), x.clip(0, 639)]
    rate = values.mean(1)
    sign = np.where(rate[:, 4] > rate[:, 3], 1.0, -1.0)
    spread = rate.copy()
    spread[sign < 0] = spread[sign < 0, ::-1]
    shifted = u + (sign[:, None] * norm)[:, None] * 3.7
    v = sight_unproject(shifted[..., 0], shifted[..., 1], z, e.eye, e.r, e.pitch)
    dq = v[:, 1] - v[:, 0]
    points = v.mean(1)
    ang = (np.arctan2(-dq[:, 0], dq[:, 1]) + np.pi / 2) % np.pi - np.pi / 2
    ok = spread[:, 4] > 0.75
    strength = (
        0.42 * spread[:, 4]
        + 0.29 * spread[:, 5]
        - 0.31 * spread[:, 2]
        - 0.21 * spread[:, 7]
        - 0.135 * spread[:, 0]
    )
    near_side = (u.min(1) < [5.0, 5.0]).any(1) | (u.max(1) > [634.0, 474.0]).any(1)
    return [
        (float(strength[i]), points[i], float(ang[i]), float(width[i]), bool(near_side[i]))
        for i in np.flatnonzero(ok)
    ]


def wirebar_center(e, d, prior):
    # Use the long edge only when nearly the entire span is visible.
    # The end posts can describe much shorter isolated edges on clutter.
    good = []
    for s, p, a, w, crop in wirebar_stripes(e, d.target[2]):
        if w < 0.448 or w > 0.597 or abs(a) > 0.85 or s < 0.326:
            continue
        if crop or p[0] < 0.356 or abs(p[1]) > 0.839:
            continue
        q = s - 0.61 * abs(w - 0.534) - 0.21 * np.linalg.norm(p[:2] - prior[:2]) - 0.06 * abs(a)
        good.append((q, p, a))
    if good:
        return max(good, key=lambda o: o[0])


def wirebar_fragments(views, d, prior):
    # Shadows can split the handle in two. Extend short line segments in
    # both directions, then intersect the result with both visible posts.
    seeds = []
    masks = []
    for e in views:
        rgb = e.rgb
        r, g, b = cv2.split(rgb.astype('f'))
        mask = ((r > 1.10 * g + 4) & (g > 1.29 * b + 4) & (r > 46) & (r > 1.69 * b + 13)).astype('B')
        on = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
        off = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        masks.append(np.clip((off - on + 1.2) / 4.9, -1.0, 1.0))
        for s, p, a, w, c in wirebar_stripes(e, d.target[2]):
            if s < 0.31 or w < 0.18 or w > 0.606 or abs(a) > 0.86 or p[0] < 0.31 or abs(p[1]) > 0.84:
                continue
            seeds.append((s + w, p, a, w))
    if not seeds:
        return
    trials = []
    for s, p, a, w in sorted(seeds, key=lambda x: -x[0])[:9]:
        span = max(0.015, (0.551 - w) * 0.5)
        x, y, da = np.mgrid[-0.016:0.0161:0.008, -span:span:41j, -0.062:0.063:0.031]
        b = a + da.ravel()
        f, t = x.ravel(), y.ravel()
        trials.append(np.c_[p[0] + f * np.cos(b) - t * np.sin(b), p[1] + f * np.sin(b) + t * np.cos(b), b])
    candidates = np.vstack(trials)
    x, y, b = candidates.T
    z = float(d.target[2])
    samples = [(s, 0.0) for s in np.linspace(-0.26, 0.26, 19)]
    samples += [(0.266 * q, h) for q in (-1, 1) for h in (-0.018, -0.047, -0.079, -0.111)]
    samples += [(q * s, 0.0) for q in (-1, 1) for s in (0.294, 0.331, 0.371)]
    samples += [(s, 0.046) for s in np.linspace(-0.24, 0.24, 9)]
    u, h = np.array(samples).T
    world = np.stack(
        [
            x[:, None] - np.sin(b[:, None]) * u,
            y[:, None] + np.cos(b[:, None]) * u,
            np.broadcast_to(z + h, (len(x), len(u))),
        ],
        2,
    )
    grades = []
    for v, im in zip(views, masks):
        coords = v.project(world).astype('f')
        value = cv2.remap(im, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        grades.append(
            0.48 * value[:, :19].mean(1)
            + 0.33 * value[:, 19:27].mean(1)
            - 0.11 * value[:, 27:33].mean(1)
            - 0.08 * value[:, 33:].mean(1)
        )
    grade = 0.61 * np.max(grades, axis=0) + 0.39 * np.mean(grades, axis=0)
    grade -= 0.094 * np.linalg.norm(candidates[:, :2] - prior[:2], axis=1)
    i = np.argmax(grade)
    if grade[i] < 0.385:
        return
    local = (grade >= grade[i] - 0.028) & (np.linalg.norm(candidates - candidates[i], axis=1) < 0.061)
    x, y, a = candidates[local].mean(0)
    return float(grade[i]), np.r_[x, y, z], float(a)


# Drive a high rolling load from either side of its back.
def carrier_edges(
    g,
    a,
    p,
    width=0.218,
    z=0.125,
    x=0.398,
    dx=0.01,
    turn=0.0,
    press=14.0,
    inset=0.014,
    bend=0.0,
    curl=1.0,
    swing=0.67,
    stiff=0.74,
    advance=0.098,
    yaw=1.0,
    step=0.083,
    period=27,
    together=16,
    lead=0,
    side=1.0,
    forward=1.0,
    bias=0.0,
    back=0.0,
    mass=0.0,
):
    p = p.copy()
    delta = np.r_[p[0] - x, p[1]]
    if np.linalg.norm(delta) > 0.033:
        shift = yield from g.walk_to(delta, 0.0)
        p[:2] -= shift[:2]
    p[0] += dx
    p[2] -= z
    b = g.b
    active = g.d.active
    g.pad = servo_PAD
    mat = balance_yawmat(turn)
    q = action_folded()
    q[servo_ARM] = action_symmetric([-0.33, 0.42, -0.13, 0.26, -0.1, 0.0, 0.13])
    q[14] = 0.18
    grasp, R = brace_alignment(turn, knuckle=curl, pitch=bend)
    q[servo_HAND] = grasp
    yield from g.compact_start(active, q)
    g.stage = 'reach'
    initial = b.q.copy()
    target = action_lateral(p, width + advance, turn)
    q = b.aim(q, target, R, active=active, tilt=[0.062, 0.0], iters=28)
    b.q[:] = initial
    yield from g.joints(q, 109, tilt=[0.062, 0.0])
    g.stage = 'grip'
    grip = action_lateral(p, width - inset, turn)
    force = -balance_SIDES[:, None] * press * mat[:, 1]
    yield from g.reach(grip, R, 71, active, force=force)
    yield from g.wait(22)
    theta = a.base[2] * yaw
    target = (
        a.sweep[:2] * np.r_[forward, side]
        + np.r_[bias, 0.0]
        - (balance_yawmat(theta)[:2, :2] - np.eye(2)) @ p[:2]
    )
    options = dict(
        stiffness=stiff,
        sway=swing,
        step=step,
        swing=int(period),
        transfer=int(together),
        height=0.032,
        T=0.302,
        maxturn=0.266,
        init=27,
        end=39,
        ramp=23,
        lead=int(lead),
        mass=mass,
    )
    if back > 0.03:
        yield from g.loaded(active, [-back, 0.0], 0.0, **options)
        target[0] += back
        options['mass'] = 0.0
    yield from g.loaded(active, target, theta, **options)
    g.stage = 'release'
    current, rot = b.tools(g.pad)
    away = current.copy()
    away[:, 1] += balance_SIDES * 0.106
    yield from g.reach(away, rot.copy(), 56, active, force=np.zeros((2, 3)))
    yield from g.reach(away + [-0.143, 0.0, 0.0], rot.copy(), 55, active)
    yield from g.wait(62)


# Use the downward finger arcs to tow a thin, sloped, upholstered back.
def swivel_hook(
    g,
    a,
    center,
    standoff=0.431,
    dx=0.039,
    dy=0.0,
    z=1.003,
    span=0.099,
    tip=0.078,
    curl=0.77,
    thumb=0.23,
    second=1.08,
    press=0.0,
    spin=0.0,
    move=1.03,
    duration=24,
    stride=0.087,
    heading=1.08,
    retreat=1.05,
    mass=0.0,
    sway=0.94,
    pivot=0.69,
    forward=-0.123,
    side=0.08,
    slow=0.92,
):
    act = (0, 1)
    g.pad = CAGE
    p = center.copy()
    step = p[:2] - [standoff, 0.0]
    if np.linalg.norm(step) > 0.047:
        shift = yield from g.walk_to(step, 0.0)
        p[:2] -= shift[:2]
    g.stage = 'clear'
    q = action_folded()
    q[servo_ARM] = action_symmetric([-0.79, 0.44, -0.14, -0.43, 1.0, 0.0, -0.17])
    q[14] = 0.085
    q[servo_HAND] = balance_SIDES[:, None] * [-0.03, 0.0, 0.08, -0.02, -0.075, -0.02, -0.075]
    b = g.b
    yield from g.compact_start(act, q)
    g.stage = 'reach'
    Q = servo_exp(np.array([0.0, tip, 0.0])) @ servo_exp(
        np.column_stack((balance_SIDES * np.pi / 2, np.zeros((2, 2))))
    )
    delta = spin
    Q = balance_yawmat(delta) @ Q
    P = action_lateral(np.array([p[0] + dx, p[1] + dy, z]), span, delta)
    g.log.append(('crest', g.steps, *p, *P.mean(0), delta))
    tilt = [0.083, 0.0]
    start = b.q.copy()
    q = b.aim(q, P + [0.0, 0.0, 0.156], Q, act, CAGE, tilt=tilt, iters=36)
    b.q[:] = start
    yield from g.joints(q, 114, tilt=tilt)
    g.stage = 'lower'
    yield from g.reach(P + [0.0, 0.0, 0.033], Q, 56, act)
    g.stage = 'enclose'
    grip = balance_SIDES[:, None] * [-0.02, thumb, 0.52, -curl, -second, -curl, -second]
    force = np.stack([[0.0, 0.0, -press]] * 2)
    yield from g.reach(P, Q, 68, act, grip=grip, force=force)
    yield from g.wait(22)
    g.log.append(('hook', g.steps, *g.ob[servo_HAND[0]], *g.ob[servo_HAND[1]]))
    theta = a.base[2] * heading
    aim = a.sweep[:2] * move - (balance_yawmat(theta)[:2, :2] - np.eye(2)) @ P.mean(0)[:2]
    options = dict(
        stiffness=0.986,
        sway=sway,
        step=stride,
        swing=int(duration),
        transfer=17,
        height=0.032,
        T=0.301,
        maxturn=0.227,
        init=32,
        end=34,
        ramp=21,
        mass=mass,
    )
    aim += np.r_[forward, side]
    if retreat > 0.0:
        yield from g.loaded(act, [-retreat, 0.0], 0.0, **options)
        aim[0] += retreat
    if pivot:
        first = pivot * theta
        options['step'] *= slow
        options['maxturn'] = 0.174
        yield from g.loaded(act, [0.0, 0.0], first, **options)
        aim = balance_yawmat(-first)[:2, :2] @ aim
        theta -= first
    yield from g.loaded(act, aim, theta, **options)
    yield from g.free_bar(act)
    yield from g.wait(72)


# Find a round recessed door from the visible arc in several exposures.
def porthole_estimate(shots, p, heading=-0.046):
    # Template of the strongest inner contrast in an approaching view.
    # The door centre is below the demonstrators' contact height.
    heading = np.clip(heading, -0.125, 0.125)
    images = [(s, cv2.cvtColor(s.rgb, cv2.COLOR_RGB2GRAY)) for s in shots]

    def score(x, y, t, w):
        x, y, t = np.array(np.meshgrid(x, y, t, indexing='ij')).reshape(3, -1, 1)
        a = np.linspace(0.02, 3.136, 66)
        d = -0.014 * np.square(np.cos(a))

        def project(r):
            dy = r * np.cos(a)
            return np.stack(
                [
                    x + d * np.cos(t) - dy * np.sin(t),
                    y + d * np.sin(t) + dy * np.cos(t),
                    0.455 + r * np.sin(a) + 0.0 * x,
                ],
                -1,
            )

        q = np.concatenate((project(0.207 + w), project(0.207 - w)), 1)
        grades = 0.0
        for s, gray in images:
            u = s.project(q).astype('f')
            field = cv2.remap(gray, u, None, cv2.INTER_LINEAR).astype('f')
            dark, light = np.split(field, 2, 1)
            vals = dark - light

            def samples(u, dz):
                v = u * np.cos(a)
                q1 = np.stack(
                    [
                        x + dz * np.cos(t) - v * np.sin(t),
                        y + dz * np.sin(t) + v * np.cos(t),
                        0.455 + u * np.sin(a) + 0.0 * x,
                    ],
                    -1,
                )
                return cv2.remap(gray, s.project(q1).astype('f'), None, cv2.INTER_LINEAR).astype('f')

            extra = np.clip(abs(samples(0.231 + w, 0.014) - samples(0.231 - w, 0.014)), 0.0, 40.0).mean(1)
            grades += np.clip(vals, -13.0, 34.0).mean(1) + 0.68 * extra
        grades /= len(images)
        grades -= 95.0 * np.abs(x[:, 0] - 0.514) + 5 * np.abs(y[:, 0]) + 18.0 * np.abs(t[:, 0] - heading)
        i = int(np.argmax(grades))
        return np.r_[x[i], y[i], t[i], grades[i]]

    x, y, a, q = score(np.arange(0.429, 0.592, 0.008), np.arange(-0.146, 0.139, 0.008), [heading], 0.008)
    x, y, a, q = score(
        x + np.arange(-6, 7) * 0.002, y + np.arange(-7, 8) * 0.002, heading + np.arange(-1, 2) * 0.021, 0.0037
    )
    return np.r_[np.r_[x, y] + survey_basis(a) @ [-0.005, -0.137], 0.634], q, a


# Check vertical ridges for a narrow protruding grip in front of the cabinet.
def doorrail_upright(q, p, yaw, d, meta=False):
    h = d.active[0]
    s = 1 - 2 * h
    # A vertical rail can be much longer than the visible aperture.
    x = q[(q[:, 3] > 1.35) & (np.abs(q[:, 7]) > np.abs(q[:, 8]) * 0.65), :3] - p
    x = x[(abs(x) < [0.36, 0.49, 0.294]).all(1) & (x[:, 0] + p[0] > 0.295)]
    if len(x) < 60:
        return None
    ijk = np.rint(x / [0.008, 0.008, 0.011]).astype('i') + [55, 65, 31]
    occ = np.zeros((110, 131, 63), np.uint8)
    occ[tuple(ijk.T)] = 1
    count = cv2.dilate(occ, np.ones((5, 5), np.uint8)).sum(-1, dtype='f')
    density = cv2.GaussianBlur(count, (5, 5), 0.93)
    centers = np.argwhere((cv2.dilate(density, np.ones((11, 11), np.uint8)) == density) & (density > 10))
    peaks = []
    for k in centers[np.argsort(-density[tuple(centers.T)])[:27]]:
        point = (k - [55, 65]) * 0.008
        local = x[(np.abs(x[:, :2] - point) < [0.027, 0.022]).all(1)]
        if len(local) < 24:
            continue
        lo, hi = np.percentile(local, [3.0, 97.0], axis=0)
        length = hi[2] - lo[2]
        if length < 0.139 or abs((lo[2] + hi[2]) * 0.5) > 0.142:
            continue
        body = local[np.abs(local[:, 2]) < 0.155]
        if len(body) < 21:
            continue
        low, high = np.percentile(body, [5, 95], axis=0)
        width = high[1] - low[1]
        mid = 0.5 * (high + low)
        mid[0] = low[0] + 0.011
        mid[2] = 0.24 * (lo[2] + hi[2])
        if length > 0.345:
            mid[2] = 0.0
        span = high[0] - low[0]
        fill = len(np.unique(np.rint(local[:, 2] / 0.011))) * 0.011
        vx, vy, vz = (x - mid).T
        sides = (np.abs(vz) < 0.155) & (np.abs(vy) < 0.056)
        front = (vx < -0.028) & (vx > -0.175) & sides
        wall = (vx > 0.021) & (vx < 0.124) & sides
        score = 1.3 + 0.76 * min(1.0, fill / 0.38) + 0.26 * min(1.0, len(local) / 259)
        score += 0.13 * min(1.0, wall.sum() / 171.0) - 0.34 * min(1.0, front.sum() / 120.0)
        score -= 1.61 * abs(mid[1]) + 1.53 * abs(mid[0]) + 0.83 * mid[0] + 1.7 * abs(mid[2]) + 3.0 * span
        if length < 0.18:
            score -= 0.25
        if (p[1] + mid[1]) * s < -0.04:
            score -= 0.13
        peaks.append([float(score), *(p + mid), length, width, span, fill])
    if not peaks:
        return None
    rows = np.array(peaks)
    for i, r in enumerate(rows):
        dx, dy = (r[1:3] - rows[:, 1:3]).T
        pair = (abs(dx) < 0.082) & (s * dy > 0.081) & (s * dy < 0.208) & (abs(r[4] - rows[:, 4]) < 0.078)
        if pair.any():
            rows[i, 0] += 0.23
    rows = rows[np.argsort(-rows[:, 0])]
    if meta:
        return rows
    out = rows[0]
    dx, dy = (out[1:3] - rows[:, 1:3]).T
    pair = (abs(dx) < 0.072) & (s * dy > 0.081) & (s * dy < 0.208) & (abs(out[4] - rows[:, 4]) < 0.07)
    if pair.any():
        yaw = np.median(np.arctan(-dx[pair] / dy[pair]))
    else:
        yaw *= 0.54
    return np.r_[out, np.clip(yaw, -0.45, 0.45)]


# Read the narrow bright strips on a reflective cabinet.
def led(e):
    b, g, r = cv2.split(e.rgb.astype('f'))
    for threshold in (194, 159):
        # A floor highlight is broad and seldom collinear with a vertical frame.
        mask = (np.minimum(np.minimum(r, g), b) > threshold).astype('B')
        n, label, rect, center = cv2.connectedComponentsWithStats(mask)
        ed = []
        U, f = sight_axes(e.r, e.pitch)
        vz = U.T[:, 2]
        for i in np.where((rect[:, 3] > 26) & (rect[:, 4] > 51))[0]:
            x, y, w, h, p = rect[i]
            if not i or y > 389 or y + h > 479 or p > h * 16 or p < h * 1.1:
                continue
            v, u = np.nonzero(label[y : y + h, x : x + w] == i)
            u += x
            v += y
            line = np.array([np.median(u[v >= y + h - 6]), y + h - 1.0])
            ray = vz[:2] * f - vz[2] * (line - [319.5, 239.5])
            if abs(ray[1]) < 4:
                continue
            slope = ray[0] / ray[1]
            diff = u - line[0] - (v - line[1]) * slope
            no = np.percentile(diff, [8, 50, 92])
            if no[2] - no[0] > 15:
                continue
            line[0] += no[1]
            ed.append((h, *line, slope, p / h))
        group = []
        for a in ed:
            h, u, v, s, d = a
            peers = [k for k in ed if k[2] < v and abs(u + s * (k[2] - v) - k[1]) < 5.7]
            tall = sum(k[0] for k in peers) + h
            if v > 122 and tall >= 107 and min([v - h] + [k[2] - k[0] for k in peers]) < 115:
                group.append((tall, u, v, s, d))
        if group:
            return sorted(group, reverse=True)
    return []


def glass_steer(e, head, d):
    strips = led(e)
    if not strips:
        return
    h, u, v, s, w = strips[0]
    # Resolve the 90 degree ambiguity of horizontal lines, facing into the cabinet.
    phi = head if head > 0.255 else head + np.pi * 0.5
    if not 0.32 < phi < 1.468:
        return
    c = np.cos(phi)
    r = np.sin(phi)
    N = np.array([[c, r], [-r, c]])
    end = sight_unproject(u, v, 0.177, e.eye, e.r, e.pitch)
    local = N @ end[:2] - [0.286, 0.035]
    if not 0.054 < local[0] < 1.22 or not -1.664 < local[1] < -0.42:
        return
    return phi, local, N


def glass_approach(g, pose, mode=0, angle=0.196, x=0.497, y=0.112):
    phi, local, N = pose
    z = g.d.target[2]
    g.log.append(('glass_pose', g.steps, phi, *local))
    goal = np.r_[x, y]
    if mode == 0:
        # First move closer to the handle side while staying clear of the glass.
        stand = np.r_[0.641, -0.125]
        delta = local - stand
        delta[0] = min(delta[0], 0.035)
        yield from g.walk_to(N.T @ delta, phi, True)
        p = np.r_[local - delta, z]
    else:
        back = np.r_[min(0.0, local[0] - 0.64), 0.0]
        yield from g.walk_to(N.T @ back, phi)
        move = np.r_[0.0, local[1] + 0.19]
        yield from g.walk_to(move, 0.0, True)
        p = np.r_[local - back - move, z]
    g.normal = 0.0
    center, quality = yield from g.probe_panel(p, 0.0)
    if quality < 1.16 or np.linalg.norm(center[:2] - p[:2]) > 0.421:
        center = p
    # Turn a little past the cabinet normal. The door should pass outside
    # the elbow rather than getting caught between torso and upper arm.
    c, s = np.cos(angle), np.sin(angle)
    N = np.array([[c, s], [-s, c]])
    delta = center[:2] - N.T @ goal
    delta = np.clip(delta, [-0.174, -0.654], [0.44, 0.37])
    travelled = yield from g.walk_to(delta, angle, True)
    hint = center.copy()
    hint[:2] = N @ (hint[:2] - travelled[:2])
    fix, score = yield from g.probe_panel(hint, 0.0, True)
    if score > 0.95 and np.linalg.norm(fix - hint) < 0.22:
        hint = fix
    if not 0.409 < hint[0] < 0.557 or abs(hint[1] - goal[1]) > 0.07:
        delta = np.clip(hint[:2] - goal, [-0.227, -0.288], [0.25, 0.22])
        moved = yield from g.walk_to(delta, 0.0, True)
        hint[:2] -= moved[:2]
        x, s = yield from g.probe_panel(hint, 0.0, True)
        if s > 1.0 and np.linalg.norm(x - hint) < 0.148:
            hint = x
    hint[:2] = np.clip(hint[:2], [0.429, 0.095], [0.533, 0.215])
    hint[2] = z
    g.geometric = None
    return hint


def glass_rod(features, p):
    if features is None:
        return
    keep = []
    for score, x, y, z, h, w, depth, fill in features:
        if h < 0.263 or fill < 0.32 or w > 0.081 or depth > 0.089 or x < 0.235:
            continue
        # A handle projects towards the robot. Look for the tall vertical frame
        # behind it as well as both sides of the handle itself.
        behind = features[:, 1] - x
        margin = y - features[:, 2]
        side = (
            (behind > 0.029) & (behind < 0.14) & (margin > 0.012) & (margin < 0.198) & (features[:, 4] > 0.239)
        )
        level = 0.32 * score + min(w / 0.018, 1.0) * 0.54 + 0.48 * min(h / 0.49, 1.0) + 0.47 * side.any()
        level -= 0.61 * abs(y - p[1]) + 1.9 * (x - p[0]) + 0.78 * abs(x - p[0])
        level -= np.clip((depth - 0.035) * 7, 0.0, 0.31)
        keep.append((level, x, y))
    if not keep:
        return
    level, x, y = max(keep)
    if level < 0.92:
        return
    return np.r_[level, x, y, p[2], 0.48, 0.024, 0.011, 0.47, 0.0]


def glass_broad(e, a):
    r, g, b = [v.astype('f') for v in cv2.split(e.rgb)]
    m = ((r > 13) & (r > 1.67 * g + 3) & (r > 1.49 * b + 4)).astype('B')
    n, _, rect, ctr = cv2.connectedComponentsWithStats(m)
    use = (rect[:, 4] > 119) & (rect[:, 4] < 7000) & (rect[:, 3] > 10) & (rect[:, 3] < 89) & (rect[:, 2] > 9)
    if use.sum() < 3:
        return False
    uv = ctr[use]
    p = sight_unproject(uv[:, 0], uv[:, 1], 0.854, e.eye, e.r, e.pitch)
    q = p[(p[:, 0] > 0.59) & (p[:, 0] < 1.65), :2]
    if len(q) < 3:
        return False
    d = np.linalg.norm(q[:, None] - q[None, :], axis=2)
    dist = (d + np.eye(len(q)) * 10).min(1)
    return np.median(dist) > 0.166


def glass_side_start(head):
    phi = head if head > 0 else head + np.pi / 2
    c, s = np.cos(phi), np.sin(phi)
    return phi, np.r_[0.498, -1.017], np.array([[c, s], [-s, c]])


# Pass a hinged entry.
PULSE = (0.192, 0.018, -0.014, 31, 0.27, 0.121, 0.14, 0.57, 0.016, 5, 37, 0.94, 0.014, 0.01, 0.0, 117)


def gate_enter(g, a, h, p, U):
    dx, dy, dz, n, lean, yaw, bend, close, press, pause, free, length, angle, cross, shift, wait = getattr(
        g, 'gate_motion', PULSE
    )
    g.stage = 'push'
    approach = p + np.r_[dx, dy, dz]
    grip = servo_TUCKED[h] * close
    yield from g.move_tool(
        h,
        approach,
        U,
        int(n),
        grip,
        tilt=[lean, 0.0],
        waist=[yaw, 0.0, bend],
        com=servo_STAND[3] + [press, 0.0],
    )
    yield from g.wait(int(pause))
    g.stage = 'unhook'
    yield from g.move_tool(
        h, approach + [-0.171, -0.024, 0.094], U, int(free), np.zeros(7), tilt=[0.091, 0.0], com=servo_STAND[3]
    )
    narrow = action_folded()
    narrow[12:15] = 0.0
    narrow[servo_ARM] = action_symmetric([0.186, 0.108, 0.0, -0.511, 0.0, 0.0, 0.0])
    yield from g.joints(narrow, 83, tilt=[0.0, 0.0])
    g.stage = 'opening'
    yield from g.wait(int(wait), True)
    g.stage = 'cross'
    # The hand initially stood near one edge, the torso closer to centre.
    side = np.clip(p[1] + 0.186, -0.134, 0.138)
    yield from g.walk_to([length + np.clip(p[0] - 0.44, -0.068, 0.087), side + shift + cross], angle, True)
    yield from g.wait(104, True)


def gate_jamb(v):
    # A vertical bar alone can give the complementary yaw. Accumulate line
    # votes on the visible foot of the leaf, in a plane fixed to the soles.
    unproject = sight_unproject
    r, g, b = v.rgb.astype('f').transpose(2, 0, 1)
    blue = (g > 1.21 * r) & (b > 1.09 * g) & (b > 19) & (b > r + 12)
    idx = (np.arange(480)[:, None] * blue).max(0)
    x = np.flatnonzero((idx > 82) & (idx < 478))
    p = unproject(x, idx[x], 0.012, v.eye, v.r, v.pitch)[:, :2]
    p = p[(p[:, 0] > 0.04) & (p[:, 0] < 1.42) & (abs(p[:, 1]) < 1.2)]
    if len(p) < 77:
        return
    a = np.arange(-1.26, 1.26, 0.008)
    n = np.stack([np.cos(a), np.sin(a)], 1)
    hist = (p @ n.T * 100).astype('i')
    valid = hist.clip(0, 151)
    hits = np.bincount((valid + np.arange(len(n)) * 152).ravel(), minlength=len(n) * 152).reshape(-1, 152)
    hits[:, :23] = 0
    hits[:, 133:] = 0
    score = hits[:, 1:-1] + 0.6 * (hits[:, 2:] + hits[:, :-2])
    i, dd = np.unravel_index(score.argmax(), score.shape)
    # A metal kick plate can split the bottom into two parallel lines.
    # Prefer the stripe closer to the robot when both have support.
    alt = np.flatnonzero((score[i] > max(0.47 * score[i, dd], 40.0)) & (np.arange(score.shape[1]) < dd - 11))
    if len(alt):
        dd = alt[np.argmax(score[i, alt])]
    q = p[np.abs(hist[:, i] - dd - 1) <= 1]
    if len(q) < 52:
        return
    x = np.median(q @ n[i])
    T = np.array([-n[i, 1], n[i, 0]])
    lo, hi = np.percentile(q @ T, [0.7, 99.3])
    if not 0.238 < hi - lo < 1.117:
        return
    y = lo + 0.210
    return np.r_[n[i] * (x - 0.101) + T * y, 1.0], a[i], len(q)


# Reorient the torso when the anticipated receiving surface is missing or peripheral.
def facing(edge, extra=0.0):
    _, x, y, z, a, lo, hi, *_ = edge
    return np.r_[survey_basis(a) @ np.r_[x + extra, 0.5 * (lo + hi)], z]


def lookround_bearing(x):
    return np.arctan2(x[1], x[0])


def turn_distance(a, b):
    return abs(np.arctan2(np.sin(a - b), np.cos(a - b)))


def lookround_support_level(d, p):
    if d.target[2] < 0.47 and d.target[2] > 0.20:
        return float(np.clip(p[2] - d.target[2], 0.415, 0.99))
    return expected_floor(d, p)


def lookround_panorama(g, final, turn, edge=None, cloud=None):
    d = g.d
    two = len(d.active) > 1
    z = lookround_support_level(d, final)
    falloff = np.linalg.norm(final[:2])
    yaw = lookround_bearing(final)
    range_error = 0.58 if two and falloff > 1.6 else 0.32
    if hasattr(d.effects[0], 'travel'):
        range_error = np.clip(d.effects[0].travel[4], 0.22, 0.79)
    if edge is not None and edge[0] > 0.49:
        return edge
    possible = []
    if edge is not None:
        possible.append((edge[0], edge))

    def test(view, prior):
        heading = lookround_bearing(prior)
        candidates = frontiers(view, prior, heading, z, two)
        for pick in candidates[:7]:
            point = facing(pick, 0.221)
            dev = np.linalg.norm(point[:2] - final[:2])
            dist = np.linalg.norm(point[:2])
            if dist < max(0.48, 0.29 * falloff) or dist > 1.7 * falloff + 0.27:
                continue
            if (two and pick[6] - pick[5] < 0.309) or pick[8] < -0.48:
                continue
            score = pick[0] + 0.14 * min(0.95, pick[6] - pick[5])
            score -= 0.13 * dev / (0.31 + range_error)
            score -= 0.077 * turn_distance(turn, pick[4])
            score -= 0.38 * abs(point[2] - z)
            possible.append((score, pick))

    if cloud is not None:
        test(cloud, final)
    # The direction estimate is more reliable at short range. With a long,
    # poorly constrained traverse, also probe beyond the first field of view.
    angles = [0.58, -0.58]
    if two and range_error > 0.4 and falloff > 1.66:
        angles = [0.65, -0.65, 1.08, -1.08]
    span = np.clip(0.86 * falloff, 0.54, 4.0)
    seen = [float(np.clip(yaw, -2.23, 2.23))]
    for delta in angles:
        a = np.arctan2(np.sin(yaw + delta), np.cos(yaw + delta))
        look = float(np.clip(a, -2.23, 2.23))
        if min(abs(x - look) for x in seen) < 0.25:
            continue
        seen.append(look)
        prior = np.r_[span * np.cos(a), span * np.sin(a), z + 0.073]
        pair = yield from survey_survey(g, prior)
        view = destination_cloud(pair, prior)
        test(view, prior)
        test(view, prior * [0.70, 0.70, 1.0])
        g.log.append(('panorama', g.steps, a, len(view), max([s for s, e in possible], default=-1.0)))
        if possible and max(s for s, e in possible) > 0.84:
            break
    if not possible:
        return edge
    score, top = max(possible, key=lambda r: r[0])
    if score < 0.27:
        return edge
    g.log.append(('surface', g.steps, score, *top, *facing(top, 0.22)))
    return top


# Look along the aisle before occupying the field of view with a load.
def warehouse_directions(e, uv):
    A, f = sight_axes(e.r, e.pitch)
    vec = np.column_stack((uv - [319.5, 239.5], np.full(len(uv), f))) @ A.T
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)


def triangulate(e, f, a, b):
    x, y = warehouse_directions(e, a), warehouse_directions(f, b)
    z = f.eye - e.eye
    p = x @ z
    q = y @ z
    k = (x * y).sum(1)
    den = np.maximum(1.0 - k * k, 1.0e-7)
    d = (p - k * q) / den
    h = (k * p - q) / den
    left = e.eye + x * d[:, None]
    right = f.eye + y * h[:, None]
    loss = np.sqrt(((left - right) ** 2).sum(1))
    return 0.5 * (left + right), loss


def warehouse_orange(im):
    r, g, b = im.astype('i').transpose(2, 0, 1)
    return (r > 10) & (r > 1.74 * g) & (g > 1.36 * b) & (r > 2.25 * b)


def boards(e):
    mask = cv2.morphologyEx(warehouse_orange(e.rgb).astype('uint8'), cv2.MORPH_CLOSE, np.ones((4, 4), 'uint8'))
    n, i, stats, m = cv2.connectedComponentsWithStats(mask, 8)
    found = []
    for j, (x, y, w, h, area) in enumerate(stats):
        if j == 0 or area < 76 or max(w, h) < 45:
            continue
        yy, xx = np.where(i == j)
        v = np.stack([xx, yy], 1) - m[j]
        l, B = np.linalg.eigh(v.T @ v / area)
        if l[1] < 19.0 * l[0]:
            continue
        a = B[:, 1].copy()
        if a[0] < 0.0:
            a *= -1
        s = v @ a
        ends = (
            np.stack([v[s < np.percentile(s, 2.0)].mean(0), v[s > np.percentile(s, 98.0)].mean(0)]) + m[j] - 1.0
        )
        if not np.isfinite(ends).all():
            continue
        found.append(ends)
    return found


def armature(pair, prior):
    e, f = pair
    A, B = boards(e), boards(f)
    poses = []
    for a in A:
        for b in B:
            points, err = triangulate(e, f, a, b)
            if err.max() > 0.067:
                continue
            delta = points[1] - points[0]
            span = np.linalg.norm(delta[:2])
            cropped = (
                (np.minimum(a[:, 0], b[:, 0]) < 8.0)
                | (np.maximum(a[:, 0], b[:, 0]) > 629.0)
                | (np.minimum(a[:, 1], b[:, 1]) < 7.0)
            )
            if np.all(cropped):
                continue
            origin = points[~cropped].mean(0)
            height_error = 0.068 if np.any(cropped) else abs(delta[2])
            if not (
                0.58 < span < 3.3
                and height_error < 0.172
                and origin @ e.r[:, 0] > 0.24
                and 0.49 < origin[2] < 1.025
            ):
                continue
            # A horizontal beam. Recompute its endpoints on the same height.
            level = 0.15 * origin[2] + 0.85 * np.clip(prior[2] - 0.263, 0.732, 0.768)
            sides = np.stack(
                [sight_unproject(t[:, 0], t[:, 1], level, c.eye, c.r, c.pitch) for t, c in ((a, e), (b, f))]
            )
            p = sides.mean(0)
            if np.any(cropped):
                p = sides[np.argmax(np.linalg.norm(sides[:, 0] - sides[:, 1], axis=1))]
            span = np.linalg.norm(p[0] - p[1])
            o = p.mean(0)
            q = p[1] - p[0]
            theta = np.arctan2(q[0], -q[1])
            n = survey_basis(theta)[:, 0]
            if n @ o[:2] < 0.314:
                continue
            diff = np.linalg.norm(prior[:2] - o[:2] - n * 0.214)
            h = np.clip(prior[2] - 0.210, 0.696, 0.855)
            conf = (
                min(1.0, span / 1.2)
                - 6.0 * err.mean()
                - 1.9 * abs(level + 0.032 - h)
                - 0.245 * diff
                - 1.43 * height_error
            )
            poses.append((conf, np.r_[o[:2], level + 0.035, theta, span, err.mean()]))
    return sorted(poses, key=lambda z: z[0], reverse=True)


def warehouse_opening(pair, edge):
    x, y, z, a, span, _ = edge
    B = survey_basis(a)
    q = np.linspace(-span * 0.50, span * 0.50, 129)
    u = np.linspace(0.057, 0.215, 15)
    cols = np.repeat(q, len(u))
    levels = np.tile(u, len(q))
    rows = []
    for e in pair:
        points = np.column_stack(([x, y] + np.stack([np.full_like(cols, 0.09), cols], 1) @ B.T, z + levels))
        uv = e.project(points)
        col = cv2.remap(e.rgb, uv.astype('f').reshape(len(q), -1, 2), None, cv2.INTER_LINEAR)
        r, g, b = col.astype(float).transpose(2, 0, 1)
        brown = (r > 1.19 * b) & (g > 1.085 * b) & (r > 1.08 * g) & (r > 12.0)
        rows.append((brown + 0.26 * ((r < 12) | (b > r * 1.29))).mean(1))
    filled = np.mean(rows, 0)
    d = q[None, :] - q[:, None]
    broad = abs(d) < 0.276
    local = abs(d) < 0.176
    possible = abs(q) < span * 0.5 - 0.32
    if not possible.any():
        return 0.0, -1.0
    occupied = 0.82 * (broad @ filled) / np.maximum(1, broad.sum(1)) + 0.18 * (local @ filled) / np.maximum(
        1, local.sum(1)
    )
    # Keep fingers away from an occupied neighbour as well as the upright posts.
    a0 = np.maximum(0.0, 0.41 - 0.5 * span + abs(q))
    penalty = occupied + 2.0 * a0 + 0.12 * abs(q)
    j = int(np.argmin(penalty + 10.0 * (~possible)))
    return q[j], 1.0 - penalty[j]


def belt(pair, prior):
    strips = []
    for e in pair:
        gray = cv2.cvtColor(e.rgb, cv2.COLOR_RGB2GRAY)
        l = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
        if l is None:
            continue
        pair2 = l[:, 0].reshape(-1, 2, 2)
        u = pair2.mean(1).astype('i')
        colors = e.rgb[u[:, 1].clip(0, 479), u[:, 0].clip(0, 639)].astype('f')
        x = sight_unproject(pair2[..., 0], pair2[..., 1], 0.757, e.eye, e.r, e.pitch)[..., :2]
        c = x.mean(1)
        length = np.linalg.norm(x[:, 1] - x[:, 0], axis=1)
        ok = (
            (length > 0.28)
            & (length < 1.13)
            & (np.ptp(colors, axis=1) < 42.0)
            & (np.linalg.norm(c, axis=1) > 1.19)
            & (np.linalg.norm(prior[:2] - c, axis=1) < 1.95)
            & (np.linalg.norm(pair2[:, 0] - pair2[:, 1], axis=1) > 19.0)
        )
        if ok.any():
            strips.append(x[ok])
    if not strips:
        return []
    x = np.vstack(strips)
    if len(x) < 7:
        return []
    cv = x.mean(1)
    vec = x[:, 1] - x[:, 0]
    phi = np.arctan2(vec[:, 1], vec[:, 0])
    along = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    x0 = (along * cv).sum(1)
    same = (abs(np.sin(phi[None, :] - phi[:, None])) < 0.074) & (abs(along @ cv.T - x0[:, None]) < 0.131)
    group = same[np.argmax(same.sum(1))]
    if group.sum() < 7:
        return []
    a = 0.5 * np.arctan2(np.sin(2.0 * phi[group]).sum(), np.cos(2.0 * phi[group]).sum())
    normal = survey_basis(a)[:, 0]
    distance = np.median(cv[group] @ normal)
    if distance < 0:
        a += np.pi
        distance = -distance
    B = survey_basis(a)
    projected = cv[group] @ B
    low, high = np.percentile(projected[:, 1], [3, 97])
    width = high - low
    if width < 0.262:
        return []
    # A roller bed can also be seen from its end.
    if min(abs(low), abs(high)) > distance * 0.86 and low * high > 0:
        s = np.sign(low)
        point = B @ np.r_[distance, s * min(abs(low), abs(high)) + 0.207 * s]
        a += s * np.pi * 0.5
    else:
        # Use the near-side section that leaves headroom for the outer elbow.
        margin = min(0.29, width * 0.4)
        shift = np.clip(0.0, low + margin, high - margin)
        point = B @ np.r_[distance - 0.125, shift]
    a = np.arctan2(np.sin(a), np.cos(a))
    confidence = min(1.0, 0.043 * group.sum()) * np.clip(
        1.53 - 0.42 * np.linalg.norm(point - prior[:2]), 0.38, 1.0
    )
    return [(confidence, np.r_[point, 0.757, a, width, len(cv)])]


def stack(cloud, prior):
    v = cloud
    r, g, b = v[:, 4:7].T
    brown = (r > 1.12 * g) & (g > 1.16 * b) & (r > 16.0)
    pts = v[brown & (abs(v[:, 2] - prior[2] + 0.07) < 0.208) & (np.linalg.norm(v[:, :2], axis=1) > 1.08), :3]
    if len(pts) < 240:
        return []
    W, V = np.linalg.eigh(np.cov(pts[:, :2].T))
    vector = V[:, 0]
    if vector @ pts[:, :2].mean(0) < 0:
        vector = -vector
    a = np.arctan2(vector[1], vector[0])
    oriented = pts[:, :2] @ survey_basis(a)
    lo, hi = np.percentile(oriented[:, 1], [4, 96])
    if not 0.48 < hi - lo < 2.88 or W[0] > 0.46 * W[1]:
        return []
    d = np.median(oriented[:, 0])
    sel = abs(oriented[:, 0] - d) < 0.126
    if np.sum(sel) < 95:
        return []
    level = np.percentile(pts[:, 2], 63)
    span = hi - lo
    u = np.linspace(lo + 0.23, hi - 0.23, 21)
    diff = abs(oriented[sel, 1, None] - u[None, :])
    mass = (diff < 0.25).sum(0)
    over = ((pts[sel, 2, None] > level + 0.071) & (diff < 0.266)).sum(0) / np.maximum(mass, 1)
    penalty = 1.25 * over + 0.25 * abs(u - 0.5 * (lo + hi)) + 0.15 * (mass < 0.50 * np.median(mass))
    position = u[np.argmin(penalty)]
    point = survey_basis(a) @ [d + 0.144, position]
    return [(min(1.0, 0.4 + len(pts) / 4400.0) * (1.0 - 0.56 * W[0] / W[1]), np.r_[point, level, a, span, 0.0])]


def warehouse_goods(words):
    # Last mention describes the receiving surface in a source-to-goal instruction.
    if not {'box', 'cardboard'} <= set(words):
        return ''
    if 'carry' not in words and 'place' not in words and 'conveyor' not in words:
        return ''
    return next((x for x in reversed(words) if x in ('conveyor', 'pallet', 'rack', 'shelf')), '')


def warehouse_landing(kind, views, cloud, prior):
    if kind == 'conveyor':
        found = belt(views, prior)
    elif kind == 'pallet':
        approach = floorline_approach
        marked = approach(views, prior)
        if marked is not None:
            return marked
        found = stack(cloud, prior)
        if found:
            # With no visible aisle, the broad face may be the wrong row.
            # Request a wider view before committing to a route.
            found = [(min(0.577, score), row) for score, row in found]
    else:
        found = armature(views, prior)
        if not found:
            return
        weight, r = found[0]
        x, u = warehouse_opening(views, r)
        if abs(x) < 0.126:
            x *= 0.29
        r[:2] += survey_basis(r[3]) @ [0.253, x]
        found = [(weight * (0.78 + 0.23 * u), r)]
    if found:
        weight, r = found[0]
        if weight < 0.389 or abs(r[3]) < 0.31 and abs(prior[1]) > 1.0:
            return
        if np.linalg.norm(r[:2] - prior[:2]) > 2.16:
            return
        r[3] += np.rint((np.arctan2(*prior[:2][::-1]) - r[3]) / (2 * np.pi)) * 2 * np.pi
        return np.r_[r[:4], weight]


def warehouse_track(room, move):
    if room is None:
        return
    r = room.copy()
    r[:2] = survey_basis(-move[2]) @ (room[:2] - move[:2])
    r[3] -= move[2]
    return r


def warehouse_adjust(g):
    x, y, z, a, score = g.room
    if g.destination == 'conveyor':
        span = 0.515
    elif g.destination == 'pallet':
        span = 0.544
    else:
        span = 0.521
    d = np.r_[x, y] - survey_basis(a)[:, 0] * span
    return np.r_[x, y, z + 0.135], d, a


# Estimate a coloured open receiver from its two colour outlines and the visible rim.
def chroma(rgb, palette):
    f = palette_features(rgb)[..., :2]
    mag = np.linalg.norm(f, axis=-1)
    ref = palette[0, :2]
    n = max(0.01, np.linalg.norm(ref))
    dot = (f @ ref) / (mag * n + 1.0)
    m = (dot > 0.826) & (mag > np.clip(0.482 * n, 26.0, 71.0)) & (np.linalg.norm(f - ref, axis=-1) < 108.0)
    if n > 68:
        for x in palette[1:]:
            r = np.linalg.norm(x[:2])
            if x[4] > 0.196 and r >= 68 and np.dot(x[:2], ref) / (n * r) > 0.635:
                m |= ((f @ x[:2]) > 0.913 * mag * r) & (mag > 43.0) & (abs(mag - r) < 62.0)
    return m


def distinct(palette):
    return palette is not None and np.linalg.norm(palette[0, :2]) > 59 and palette[0, 4] > 0.462


def receiving_regions(e, colors, height, p, wide=0.85):
    im = cv2.resize(e.rgb, (320, 240), interpolation=cv2.INTER_AREA)
    mask = chroma(im, colors)
    closed = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((9, 9), 'uint8'))
    cnt, ids, info, mid = cv2.connectedComponentsWithStats(closed)
    out = []
    for j in np.argsort(-info[:, 4])[:22]:
        if not j:
            continue
        x, y, w, h, n = info[j]
        if w < 16 or h < 10 or n < 115:
            continue
        border = x < 3 or y < 3 or x + w > 317 or y + h > 237
        v, u = np.nonzero(mask & (ids == j))
        if len(v) < 64:
            continue
        pts = sight_unproject(2 * u + 0.5, 2 * v + 0.5, height, e.eye, e.r, e.pitch)
        q = np.percentile(pts[:, :2], [2, 98], axis=0)
        center = q.mean(0)
        err = np.linalg.norm(center - p[:2])
        span = q[1] - q[0]
        if np.max(span) > 1.05 or min(span) < 0.105 or err > wide:
            continue
        merit = (
            0.77
            - 0.49 * (err / wide) ** 2
            - 0.19 * abs(max(span) - 0.49)
            - 0.21 * border
            + 0.12 * min(1.0, len(v) / 1791.0)
        )
        out.append((merit, center, span, border))
    return sorted(out, key=lambda x: -x[0])


def receiving_receiver(shots, cloud, p, colors, base):
    if not distinct(colors) or len(cloud) < 160:
        return
    z = cloud[:, 2]
    keep = (abs(z - base) < 0.249) & (np.linalg.norm(cloud[:, :2] - p[:2], axis=1) < 0.81)
    pts = cloud[keep]
    pts = pts[chroma(pts[:, 4:7], colors)]
    if len(pts) < 94:
        return
    # A surface below a coloured object can be visible through the opening.
    lo, hi = np.percentile(pts[:, 2], [6, 95])
    height = np.clip((hi + lo) * 0.5, base - 0.11, base + 0.09)
    a, b = [receiving_regions(e, colors, height, p) for e in shots]
    if not (a and b):
        return
    merit = -10.0
    result = None
    for sa, pa, wa, ba in a[:2]:
        for sb, pb, wb, bb in b[:2]:
            diff = np.linalg.norm(pa - pb)
            if diff > 0.225:
                continue
            center = 0.5 * (pa + pb)
            span = 0.5 * (wa + wb)
            if ba != bb:
                center = (0.2 * pa + 0.8 * pb) if ba else (0.8 * pa + 0.2 * pb)
            # A truncated outline in both views bounds the centre from one side only.
            fit = 0.5 * (sa + sb) - diff - 0.39 * np.linalg.norm(wa - wb)
            if fit <= merit:
                continue
            nearby = pts[(abs(pts[:, :2] - center) < 0.61 * span + 0.036).all(1)]
            if len(nearby) < 56:
                continue
            merit = fit
            result = np.r_[center, np.percentile(nearby[:, 2], 89), span, merit, int(ba) + int(bb), height]
    return result


def receiving_desire(g, rim, goal, turn):
    basis = survey_basis
    SIDES = balance_SIDES
    x, y, h, du, dv, merit, border, mean = rim
    if merit < 0.38 or min(du, dv) < 0.134:
        return
    side = SIDES[g.d.active[0]]
    p = rim[:2].copy()
    if border == 2:
        # The camera crops a target outside the waist range. The edge of
        # the field of view cuts away the part furthest from straight ahead.
        direction = np.arctan2(p[1], p[0])
        if abs(direction) > 2.26:
            p += (
                np.sign(direction)
                * basis(direction)[:, 1]
                * np.clip(0.56 * (0.71 - min(0.69, min(du, dv))), 0.082, 0.256)
            )
    distance = np.linalg.norm(p)
    if distance < 0.56 or np.linalg.norm(goal[:2] - p) > 1.22:
        return
    ray = np.arctan2(p[1], p[0])
    angle = turn + np.arctan2(np.sin(ray - turn), np.cos(ray - turn))
    # Allow clearance for the arm nearest the source shelf.
    angle += np.clip(-side * 0.045, -0.14, 0.14)
    along = side * 0.157
    foot = p - basis(angle) @ np.r_[0.527, along]
    if foot[0] > 0.0 and abs(foot[1]) > 0.22:
        angles = angle + np.linspace(-1.15, 1.15, 117)
        xy = p - np.stack(
            [0.527 * np.cos(angles) - along * np.sin(angles), 0.527 * np.sin(angles) + along * np.cos(angles)],
            1,
        )
        j = np.argmin(9.0 * np.maximum(xy[:, 0] + 0.068, 0.0) + np.abs(angles - angle))
        foot, angle = xy[j], angles[j]
    z = np.clip(h + 0.095, goal[2] - 0.134, goal[2] + 0.105)
    return np.r_[p, z], foot, angle


# Use both standing views to find the inner opening or the adjacent table corner.
def landedge_spans(view, z):
    V = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2GRAY)
    raw = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(V, (3, 3), 0.72))[0]
    if raw is None:
        return []
    seg = raw[:, 0, :].reshape(-1, 2, 2)
    pixels = np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1)
    keep = np.flatnonzero(pixels > 48)
    pair = sight_unproject(*seg[keep].reshape(-1, 2).T, z, view.eye, view.r, view.pitch).reshape(-1, 2, 3)[
        :, :, :2
    ]
    out = []
    for pts, width, i in zip(pair, pixels[keep], keep):
        if pts[:, 0].min() < 0.04 or pts[:, 0].max() > 1.52:
            continue
        v = pts[1] - pts[0]
        length = np.linalg.norm(v)
        if not 0.058 < length < 1.41:
            continue
        angle = np.arctan2(-v[0], v[1])
        normal = (angle + np.pi * 0.5) % np.pi - np.pi * 0.5
        a = (angle + np.pi * 0.25) % (np.pi * 0.5) - np.pi * 0.25
        if abs(a) > 0.53:
            continue
        out.append((abs(normal - a) > 0.7, a, pts, float(width), float(length)))
    return out


def families(views, z):
    rows = sum([landedge_spans(v, z) for v in views], [])
    if not rows:
        return
    angles = np.array([q[1] for q in rows])
    strength = np.array([min(280.0, q[3]) ** 1.19 * min(0.47, q[4]) for q in rows])
    dist = angles[:, None] - angles
    votes = np.exp(-0.5 * (dist / 0.043) ** 2) @ strength
    ref = angles[np.argmax(votes)]
    w = np.exp(-0.5 * ((angles - ref) / 0.041) ** 2) * strength
    phi = np.average(angles, weights=w)
    lines = [[], []]
    for cross, a, pts, width, length in rows:
        if abs(a - phi) > 0.074:
            continue
        xy = pts @ bed_turn(phi)
        if cross:
            xy = xy[:, ::-1]
        pos = np.mean(xy[:, 0])
        lo, hi = sorted(xy[:, 1])
        lines[int(cross)].append((pos, lo, hi, min(width / 150.0, 1.6) * min(length / 0.21, 1.0)))
    return phi, *lines


def dining(views, phi, x, l, h):
    project = sight_project
    # Sample inside the edge on the fitted plane. The upholstered chairs can
    # have better defined lines than the table but lack its wood colour.
    yy = np.linspace(l + 0.03, h - 0.03, 21)
    xx = np.linspace(x + 0.026, x + 0.305, 8)
    grid = np.column_stack([a.ravel() for a in np.meshgrid(xx, yy)]) @ bed_turn(phi).T
    p = np.column_stack([grid, np.full(len(grid), 0.757)])
    values = []
    for view in views:
        uv = np.rint(project(p, view.eye, view.r, view.pitch)).astype(int)
        u, v = uv[(uv[:, 0] >= 1) & (uv[:, 0] <= 638) & (uv[:, 1] >= 1) & (uv[:, 1] <= 478)].T
        if len(u) < 35:
            continue
        r, g, b = view.rgb[v, u].astype(float).T
        values.append(np.mean((r > g * 1.048) & (r > b * 1.21) & (r - b > 16.0)))
    return np.mean(values) if values else 0.0


def corner(views):
    d = families(views, 0.757)
    if d is None:
        return
    phi, across, along = d
    choices = []
    for x, l, h, w in across:
        if not 0.12 < x < 0.74 or h - l < 0.122:
            continue
        woody = dining(views, phi, x, l, h)
        if woody < 0.28:
            continue
        near = [
            (a, b)
            for q, a, b, k in across
            if abs(q - x) < 0.026 and k > 0.26 and dining(views, phi, q, a, b) > 0.36
        ]
        if not near:
            continue
        bottom = min(l, min(a for a, b in near))
        top = max(h, max(b for a, b in near))
        if top - bottom < 0.19:
            continue
        # Either side of the same table may be visible. Locate the two
        # ends of the exposed front instead of assuming an approach side.
        margin = 0.17
        out = np.clip(
            -0.065, bottom + min(margin, 0.45 * (top - bottom)), top - min(margin, 0.45 * (top - bottom))
        )
        for y, front, back, u in along:
            if back - front < 0.094 or not -0.77 < y < 0.68 or back < x + 0.069:
                continue
            miss = min(abs(bottom - y), abs(top - y)) + abs(front - x)
            if miss > 0.167:
                continue
            extension = sum(k for yt, f, b, k in along if abs(yt - y) < 0.032 and b > front + 0.13)
            score = u + w + 0.39 * min(3.0, extension) - 10 * miss - 1.46 * abs(x - 0.32) + 1.34 * woody
            if score > 1.03:
                choices.append((score, x, out - 0.092))
        if woody > 0.64 and h - l > 0.255:
            choices.append((1.42 + w + woody - 3 * abs(x - 0.32), x, out - 0.092))
    if not choices:
        return
    score, x, y = max(choices)
    return np.r_[x, y], phi, float(score)


def trough(views):
    d = families(views, 0.998)
    if d is None:
        return
    phi, across, along = d
    choices = []
    for x, l, h, w in across:
        if not 0.225 < x < 0.766 or h - l < 0.18:
            continue
        for y, ll, hh, u in across:
            gap = y - x
            if not 0.337 < gap < 0.545 or hh - ll < 0.135:
                continue
            # Smooth metal rims are slightly recessed behind the cabinet front.
            roots = [a for a, b, c, k in across if 0.133 < x - a < 0.291 and c - b > 0.155 and k > 0.43]
            q = u + w - 7.0 * abs(gap - 0.437) + 0.75 * bool(roots) + 0.34 * min(3, len(roots))
            if q < 1.21:
                continue
            cy = 0.5 * (l + h)
            estimates = []
            for lat, near, far, good in along:
                if near > y - 0.14 or far < x + 0.094 or far - near < 0.129:
                    continue
                est = lat + (0.37 if lat < cy else -0.37)
                if abs(cy - est) < 0.25:
                    estimates.append((good, est))
            if estimates:
                cy = max(estimates)[1]
            choices.append((float(q), 0.5 * (x + y), np.clip(cy, -0.36, 0.15), x))
    if not choices:
        return
    q, x, y, r = max(choices)
    return np.r_[x, y], phi, q


def landedge_plan(views, kind):
    if kind == 'sink':
        row = trough(views)
        if row is None:
            return
        pt, phi, q = row
        return bed_turn(phi) @ pt, phi, q
    if kind == 'wood':
        row = corner(views)
        if row is None:
            return
        p, phi, q = row
        x, y = p
        goal = np.r_[x + 0.226, y]
        return bed_turn(phi) @ goal, phi, q


def landedge_opposite_table(shots, a, level):
    # The corner can be on the left border when turning one way and the
    # opposite border when turning the other way. Accumulate in the sole frame.
    phi = a - np.pi
    U = bed_turn(phi)
    rows = []
    for i, v in enumerate(shots):
        seg = cv2.createLineSegmentDetector().detect(cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY))[0]
        if seg is None:
            continue
        pix = seg[:, 0].reshape(-1, 2, 2)
        s = pix[np.linalg.norm(pix[:, 1] - pix[:, 0], axis=1) > 49.0]
        if not len(s):
            continue
        p = sight_unproject(*s.reshape(-1, 2).T, level, v.eye, v.r, v.pitch)[:, :2].reshape(-1, 2, 2) @ U
        for points in p:
            x, y = points.mean(0)
            dx, dy = abs(points[1] - points[0])
            if not (0.55 < x < 1.95 and abs(y) < 1.45 and 0.115 < dy < 1.83 and dx < 0.11 * dy + 0.01):
                continue
            lo, hi = sorted(points[:, 1])
            rows.append((x, lo, hi, i, min(0.46, dy)))
    choices = []
    for x, l, h, i, w in rows:
        close = [r for r in rows if abs(r[0] - x) < 0.086]
        if len({r[3] for r in close}) < 2:
            continue
        u = np.asarray(close)
        lo = u[:, 1].min()
        hi = u[:, 2].max()
        if hi - lo < 0.385 or hi - lo > 1.81:
            continue
        chord = hi - lo
        d = np.average(u[:, 0], weights=u[:, 4])
        cross = 0.5 * (hi + lo)
        score = u[:, 4].sum() + 0.36 * chord - 0.45 * abs(d - 1.05)
        choices.append((score, d, cross, lo, hi))
    if not choices:
        return
    quality, d, cross, lo, hi = max(choices)
    if quality < 0.68:
        return
    return (0.81, d, cross, level, phi, lo, hi, quality, 1.0)


# A two-sided grasp through a gap.
def thread(
    g,
    p,
    phi,
    half,
    dx=0.014,
    dz=0.0,
    shift=0.012,
    inset=0.024,
    spread=0.067,
    press=24.0,
    lean=0.113,
    bend=0.19,
    entry=0.147,
    raise_by=0.102,
    take=0.048,
    curve=1.0,
    roll=0.0,
    turn=0.0,
    bend_tip=None,
    lead=None,
    lead_tip=None,
    saddle=0.0,
    base=0.70,
    tip=0.70,
    rake=0.0,
    pitch=0.0,
):
    b = g.b
    active = (0, 1)
    g.pad = servo_PAD
    q = action_folded()
    q[servo_ARM] = action_symmetric([-0.33, 0.42, -0.13, 0.26, -0.1, 0.0, 0.13])
    q[14] = bend
    closure, R = brace_alignment(phi, knuckle=curve, roll=roll, wrist=turn, pitch=pitch)
    closure[:, :3] = balance_SIDES[:, None] * np.r_[saddle, base, tip]
    if bend_tip is not None:
        closure[:, 4] = -balance_SIDES * bend_tip
    if lead is not None:
        closure[:, 5] = -balance_SIDES * lead
    if lead_tip is not None:
        closure[:, 6] = -balance_SIDES * lead_tip
    q[servo_HAND] = closure
    v = balance_yawmat(phi)
    near = p + v @ [dx, 0.0, dz]
    outside = action_lateral(near, half + spread, phi)
    g.stage = 'clear'
    initial = b.q.copy()
    start = outside.copy()
    start[:, 0] = entry
    start[:, 2] += shift
    attitude = (lean, 0.0)
    q = b.aim(q, start, R, active=active, tilt=attitude, iters=27)
    b.q[:] = initial
    yield from g.joints(q, 99, tilt=attitude)
    yield from g.wait(11)
    g.stage = 'reach'
    yield from g.reach(outside, R, 71, active)
    g.stage = 'grip'
    gap = half - inset
    target = action_lateral(near, gap, phi)
    force = -balance_SIDES[:, None] * press * v[:, 1]
    yield from g.reach(target, R, 63, active, force=force)
    yield from g.wait(20)
    g.stage = 'lift'
    small = target + v @ [-take, 0.0, raise_by]
    yield from g.reach(small, R, 73, active)
    yield from g.wait(19)
    if rake:
        R = R @ servo_exp(np.r_[0.0, rake, 0.0])
        yield from g.reach(small, R, 44, active)
    g.stage = 'hold'
    return near, gap, small, R


def pickup(g, p, phi, half, settings=None):
    if settings is None:
        settings = dict(
            dx=0.020111,
            dz=-0.006871,
            shift=0.018017,
            inset=0.034858,
            spread=0.054082,
            press=29.622033,
            lean=0.21353,
            bend=0.239019,
            entry=0.192347,
            raise_by=0.100551,
            take=0.071052,
            curve=0.808599,
            roll=0.02691,
            turn=0.047025,
        )
    center, gap, m, R = yield from thread(g, p, phi, half, **settings)
    g.carry_R = R
    g.drawer_extract = True
    return gap


def insertion_draw_back(g, tx=0.337, tz=1.077, spare=0.0, tilt=0.104, bend=0.169, add=0.0, up=0.0):
    b = g.b
    points = b.tools(g.pad)[0].copy()
    g.stage = 'clearance'
    points[:, 2] = np.clip(max(tz, points[0, 2]), tz, 1.195)
    points[:, 0] += tx - points[:, 0].mean()
    points[:, 1] += balance_SIDES * spare
    R = g.carry_R @ servo_exp(np.r_[0.0, add, 0.0])
    yield from g.reach(
        points, R, 74, (0, 1), tilt=[tilt, 0.0], waist=[0.0, 0.0, bend], force=g.force + [0.0, 0.0, up]
    )
    yield from g.wait(17)


def insertion_bridge_path(goal, angle, back):
    route = routing_route
    way = list(route(goal, angle, back, True))
    if len(way) == 1:
        way.insert(0, np.r_[-0.322, 0.0, 0.0])
    else:
        way[0] = np.r_[min(-0.332, way[0][0]), 0.0, 0.0]
    if len(way) > 2 and abs(goal[1]) > 1.13 and goal[0] > 0.0:
        direction = np.sign(goal[1])
        # Stay in the aisle until most of the load has cleared the end.
        way[1] = np.r_[min(-0.218, way[1][0]), direction * min(0.85, 0.58 * abs(goal[1])), direction * 1.175]
    return way


# Use adjacent aisle space while extracting a load and taking it to the chosen bay.
def shuttle_withdraw(g, anchor, phi, half, profile, style):
    p = anchor.copy()
    if p[0] > 0.376:
        p[0] -= min(0.067, p[0] - 0.367)
    a = profile
    from types import SimpleNamespace

    if len(a) == 29:
        gap = yield from pickup(
            g,
            p,
            phi,
            half,
            dict(
                zip(
                    'dx dz shift inset spread press lean bend entry raise_by take curve roll turn bend_tip lead lead_tip saddle base tip rake pitch'.split(),
                    a[:22],
                )
            ),
        )
    else:
        pivot_under = scoop_pivot_under
        gap = yield from pivot_under(g, p, phi, half, *a[:23])
    g.box_route = (a[-7:], style)
    return gap


def marks(g, end, a, clear):
    yield np.r_[-clear, 0.0, 0.0]
    right = np.sign(a)
    delta = end - [-clear, 0.0]
    norm = np.linalg.norm(delta)
    direct = np.arctan2(delta[1], delta[0])
    direct += np.rint((a - direct) / (np.pi * 2)) * 2 * np.pi
    if abs(a) > 1.79 or delta[0] < -0.67:
        face = np.clip(direct, min(-0.1, a) - 0.61, max(0.1, a) + 0.61)
        yield np.r_[[-clear, 0.0] + min(0.26, 0.40 / norm) * delta, face]
    elif norm > 0.85:
        # Keep the near hand clear of the rack while turning.
        pose = np.array([-clear + 0.028, np.sign(end[1]) * min(0.521, 0.50 * abs(end[1]))])
        face = np.arctan2(*(end - pose)[::-1])
        face = np.clip(face, a - 0.40, a + 0.40)
        yield np.r_[pose, face]
        if abs(end[0]) > 0.24 and abs(a - face) > 0.29 and end[0] > 0.05:
            mid = np.array([-0.052, end[1] * 0.774])
            yield np.r_[mid, face]
    yield np.r_[end, a]


def line_up(g, end, a, clear, room, corner=None):
    yield np.r_[-clear, 0.0, 0.0]
    distance = np.linalg.norm(end - [-clear, 0.0])
    if distance < 0.41:
        yield np.r_[end, a]
        return
    F = balance_yawmat(a)[:2, 0]
    # The last sweep should be perpendicular to the shelf face.
    q = end - F * room
    if corner is not None and abs(q[1]) > 0.58:
        yaw, amount, start, offset = corner
        step = np.r_[-clear + 0.034, np.sign(q[1]) * amount]
        yield np.r_[step, np.sign(q[1]) * yaw]
        if offset > 0:
            mid = step + (q - step) * offset
            mid[1] += np.sign(q[1]) * 0.025
            yield np.r_[mid, np.sign(q[1]) * start]
    elif q[0] > 0.12 and abs(q[1]) > 0.58:
        step = np.r_[-clear + 0.045, np.sign(q[1]) * min(0.685, abs(q[1]) * 0.68)]
        face = np.arctan2(*(q - step)[::-1])
        yield np.r_[step, np.clip(face, a - 0.93, a + 0.93)]
    else:
        disp = q - [-clear, 0.0]
        step = np.r_[-clear, 0.0] + min(0.42 / max(np.linalg.norm(disp), 0.32), 0.55) * disp
        direct = np.arctan2(*disp[::-1])
        face = direct + np.rint((a - direct) / (2.0 * np.pi)) * 2.0 * np.pi
        yield np.r_[step, 0.74 * face + 0.26 * a]
    if room > 0.117:
        yield np.r_[q, a]
    yield np.r_[end, a]


def shuttle_passage(g, target, a):
    rec, style = g.box_route
    clear, swing, transfer, stride, maxturn, sway, mass = style[:7]
    g.stage = 'transport'
    at = np.zeros(3)
    nav = style[7:]
    if nav:
        extra, room, twist, speed, aim = nav[:5]
        end = target + balance_yawmat(a)[:2, :2] @ np.r_[-extra, aim]
        seq = line_up(g, np.asarray(end), a, clear, room, None if len(nav) == 5 else nav[5:])
    else:
        seq = marks(g, np.asarray(target), a, clear)
    for i, p in enumerate(seq):
        goal = balance_yawmat(-at[2])[:2, :2] @ (p[:2] - at[:2])
        amount = p[2] - at[2]
        if abs(amount) < 0.045 and np.linalg.norm(goal) < 0.029:
            continue
        if nav:
            if not i:
                goal *= 0.925
            else:
                goal *= speed
                amount *= twist if abs(amount) > 0.61 else 1.0
        start_time = 13
        transfer_time = transfer
        stride_scale = stride
        if i == 2 and g.destination == 'rack':
            # Approach an offset bay in short steps and avoid a sudden
            # change of stance just before the final approach.
            # Near a shallow turn the second-to-last step bears the
            # entire outward load. Leave another few cm around the post.
            shallow = goal[1] > -0.034 and goal[0] > 1.07
            profile = (
                (-0.043, -0.056, -0.013, 19, 9, 1.29) if shallow else (0.0, 0.0, 0.0, swing, transfer, stride)
            )
            dx, dy, turn_delta, swing, transfer_time, stride_scale = getattr(g, 'pace_motion', profile)
            goal += np.r_[dx, dy]
            amount += turn_delta
        if i >= 3 and g.destination == 'rack' and abs(amount) < 0.06 and abs(goal[1]) < 0.05:
            # A low rail can catch a toe on the last stride. First leave
            # extra room for the foot, use the arms for the last few cm.
            shorten, drift, angle = getattr(g, 'stop_motion', (0.0, 0.0, 0.0))
            goal += np.r_[-shorten, drift]
            amount += angle
            swing, transfer_time, stride_scale, start_time = getattr(
                g, 'toe_motion', (swing, transfer, stride, 13)
            )
        sl = curve_step(goal, amount, side=0.073)
        yield from g.loaded(
            (0, 1),
            goal,
            amount,
            step=stride_scale * sl,
            swing=int(swing),
            transfer=int(transfer_time),
            init=int(start_time),
            end=18,
            ramp=13,
            height=0.033,
            pause=5,
            lead=1,
            sway=sway,
            stiffness=1.093,
            mass=mass if i == 0 else 0.0,
            T=0.30,
            maxturn=maxturn,
        )
        if getattr(g, 'watch', None) is not None and g.watch.lost:
            return compose(at, g.stopped)
        if i == 0:
            yield from insertion_draw_back(g, *rec)
        at = p
    return np.r_[target, a]


def shuttle_dock(g, active, local, grip, ang, rot, duration):
    put, variant = seating_put, seating_variant
    v = variant(g)
    if v is not None:
        yield from put(g, active, local, grip, ang, rot, duration, v)
        return
    if g.destination != 'conveyor':
        deliver, SLOT, PILE = unloading_deliver, unloading_SLOT, unloading_PILE
        yield from deliver(
            g, active, local, grip, ang, rot, duration, PILE if g.destination == 'pallet' else SLOT
        )
        return
    g.stage = 'deliver'
    R = rot
    y = np.clip(local[1], -0.115, 0.115)
    x = np.clip(local[0] - 0.008, 0.377, 0.539)
    if len(g.box_route[1]) > 7:
        y = 0.0
        x = 0.551
    upright = g.destination != 'conveyor'
    target = np.r_[x, y, np.clip(local[2] + np.clip(duration * 0.000072, 0.044, 0.12), 0.838, 1.085)]
    over = target.copy()
    over[2] += np.clip(1.109 - target[2], 0.049, 0.118)
    later = np.clip((1.14 - over[2]) * 0.65 + 0.12, 0.15, 0.235)
    high = action_lateral(over, grip, ang)
    yield from g.reach(high, R, 71, active, tilt=(later, 0.0), waist=[0.0, 0.0, 0.127])
    yield from g.reach(action_lateral(target, grip, ang), R, 48, active, tilt=(later + 0.027, 0.0))
    g.stage = 'release'
    yield from g.reach(
        action_lateral(target, grip + 0.103, ang), R, 46, active, force=np.zeros((2, 3)), com=servo_STAND[3]
    )
    yield from g.wait(11)
    g.stage = 'withdraw'
    yield from g.reach(
        action_lateral(target + [-0.193, 0.0, 0.022], grip + 0.112, ang), R, 59, active, tilt=(0.086, 0.0)
    )
    yield from g.wait(71)


shuttle_CLAMP = (
    0.006762,
    0.004737,
    0.051124,
    0.029346,
    0.038,
    29.109284,
    0.211,
    0.188609,
    0.21,
    0.097365,
    0.076625,
    0.475104,
    -0.011834,
    0.076114,
    1.166137,
    0.728382,
    0.946566,
    0.00487,
    0.714459,
    0.99586,
    -0.126138,
    -0.127508,
    0.287024,
    1.127341,
    -0.003612,
    0.114803,
    0.178004,
    0.021251,
    3.911519,
)


def shuttle_gait(g):
    # Longer final alignment for a recessed shelf, shorter for a low stack.
    if g.destination == 'conveyor':
        # Back clear of neighbouring stock before carrying the far corner sideways.
        return getattr(
            g,
            'roller_motion',
            (0.754, 19, 9, 1.29, 0.333, 0.688, 0.42, 0.054, 0.287, 0.989, 0.997, 0.015, 1.19, 0.506, 0.0, 0.0),
        )
    if g.destination == 'rack':
        # The control pedestal extends into the aisle. Walk backwards with
        # both arms still straight, making turning space for the far corner.
        return (
            0.754,
            19,
            9,
            1.29,
            0.333,
            0.688,
            0.42,
            0.039,
            0.287,
            0.989,
            0.997,
            0.015,
            1.19,
            0.506,
            0.0,
            0.0,
        )
    if g.destination == 'pallet':
        return (0.389, 18, 8, 1.318, 0.343, 0.681, 0.428, 0.051, 0.0, 0.948, 0.954, 0.041)
    if g.room is not None and g.room[0] > -0.04 and abs(g.room[1]) > 1.20:
        return (0.391, 18, 9, 1.272, 0.34, 0.7, 0.398, 0.106, 0.257, 0.944, 0.942, 0.028, 0.91, 0.453, 0.0, 0.0)
    return (0.389, 18, 8, 1.318, 0.343, 0.681, 0.428, 0.108, 0.315, 0.981, 0.944, 0.0)


# Keep a thin package from slipping when a slow or distant transfer loads the fingers.
def steady_adjust(g, active, x):
    if max(abs(np.asarray(x))) < 1.0e-8:
        return
    # Changes are relative to the grasp just established in this trial.
    dx, dy, dz, rx, ry, rz, spread, thumb, grip, tip, press, add, speed = x
    p, r = g.b.tools(g.pad)
    p = p.copy()
    r = r.copy()
    force = g.force.copy()
    fingers = g.b.q[servo_HAND].copy()
    for h in active:
        s = balance_SIDES[h]
        p[h] += np.r_[dx, s * dy, dz]
        r[h] = r[h] @ servo_exp(np.r_[s * rx, ry, s * rz])
        fingers[h] += s * np.r_[spread, thumb, add, -grip, -tip, -grip, -tip]
        fingers[h] = np.clip(fingers[h], *g.b.lim[servo_HAND[h]].T)
        if len(active) > 1:
            force[h, 1] += -s * press
    g.stage = 'stabilize'
    yield from g.reach(p, r, int(np.clip(42 + speed, 19.0, 88.0)), active, force=force, grip=fingers)
    yield from g.wait(9)


HIGHER = (
    -0.031429,
    -0.023873,
    0.091895,
    -0.311982,
    0.062948,
    -0.015159,
    -0.192572,
    0.064641,
    0.164169,
    0.169543,
    0.903659,
    -0.143509,
    21.003708,
)


def steady_stabilize(g, active, box, program=HIGHER):
    yield from steady_adjust(g, active, program)
    p, r = g.b.tools(g.pad)
    w, a, h = box
    g.carry_R = r.copy()
    w = max(0.02, w + program[1])
    g.log.append(('regrip', g.steps, w, *p.mean(0)))
    return (w, a, h + program[2])


steady_ROLL = (
    -0.053825,
    -0.064954,
    -0.064147,
    -0.39639,
    -0.566367,
    0.202515,
    -0.217144,
    0.045042,
    -0.165084,
    0.094917,
    0.0,
    0.106365,
    1.773121,
)
steady_ELEVATE = (
    0.019682,
    0.006658,
    -0.016238,
    -0.106333,
    0.002398,
    0.06326,
    0.512601,
    0.054782,
    -0.24313,
    -0.237674,
    0,
    -0.238597,
    1.774739,
)


def steady_tuck(g, h, program=steady_ROLL):
    yield from steady_adjust(g, (h,), program)
    p, r = g.b.tools(g.pad)
    g.log.append(('tuck', g.steps, *p[h]))
    return p[h].copy(), r[h].copy()


# Use a single support interval when a disposal instruction requires a foot control.
def spot(g, prior, limit=0.66):
    shot = yield from g.scan(prior, 0.187, 0.087)
    q = stereo_points(*shot, prior, extent=limit)
    x = q[
        (q[:, 3] > 2.0)
        & (abs(q[:, 2] - prior[2]) < 0.121)
        & (q[:, 0] > 0.166)
        & (abs(q[:, 1] - prior[1]) < 0.574),
        :3,
    ]
    choices = []
    for patch in shapes_components(x, 0.014, 2):
        if len(patch) < 41:
            continue
        lo, hi = np.percentile(patch, [2, 98], axis=0)
        size = hi - lo
        if max(size[:2]) > 0.573 or max(size[:2]) < 0.169:
            continue
        point = 0.5 * (hi + lo)
        if size[0] < 0.273:
            point[0] = lo[0] + 0.186
        point[2] = hi[2]
        score = min(1.0, len(patch) / 480.0) + 0.85 * np.linalg.norm(size[:2]) - np.linalg.norm(prior - point)
        score -= 2.0 * abs(size[1] - 0.323)
        choices.append((score, point, size))
    if not choices:
        g.log.append(('no_lid', g.steps, len(x), *prior))
        return prior
    score, best, extent = max(choices, key=lambda v: v[0])
    g.log.append(('lid', g.steps, *best, score, *extent))
    return best if score > 0.038 else prior


def near_bin(g, a, origin, U, h, standoff=0.51, side=0.118):
    lift = yield from g.lift_clear(a, h, origin, U)
    angle = a.base[2]
    direction = float(np.clip(angle, -np.pi, np.pi))
    first = np.clip(direction, -0.454, 0.454)
    dest = origin + a.net
    start = np.r_[-0.199, 0.0]
    active = (h,)
    yield from g.loaded(
        active,
        start,
        first,
        sway=0.756,
        step=0.102,
        stiffness=0.96,
        mass=0.258,
        pause=13,
        swing=24,
        transfer=15,
        height=0.034,
        T=0.298,
        maxturn=0.277,
        init=24,
        end=26,
        ramp=18,
    )
    yield from g.loaded(
        active,
        [0.0, 0.0],
        direction - first,
        sway=0.737,
        step=0.095,
        stiffness=0.962,
        mass=0.0,
        pause=12,
        swing=23,
        transfer=16,
        height=0.033,
        T=0.301,
        maxturn=0.257,
        init=21,
        end=31,
        ramp=19,
    )
    dest[:2] = balance_yawmat(-direction)[:2, :2] @ (dest[:2] - start)
    dest[2] = np.clip(a.exit[2], 0.46, 0.667)
    pt, R = g.b.tools(g.pad)
    g.stage = 'inspect'
    # Rotate the loaded arm clear of the work area before looking down.
    yield from g.move_tool(
        h,
        np.r_[0.246, 0.372 * balance_SIDES[h], 1.084],
        R[h].copy(),
        69,
        waist=[0.0, 0.0, 0.0],
        tilt=[0.045, 0.0],
    )
    seen = yield from spot(g, dest)
    step = seen[:2] - np.r_[standoff, balance_SIDES[h] * side]
    step[0] = np.clip(step[0], 0.0, 0.835)
    step[1] = np.clip(step[1], -0.52, 0.52)
    yield from g.loaded(
        active,
        step,
        0.0,
        sway=0.731,
        step=0.097,
        stiffness=0.956,
        mass=0.0,
        pause=17,
        swing=26,
        transfer=16,
        height=0.033,
        T=0.301,
        maxturn=0.271,
        init=19,
        end=31,
        ramp=19,
    )
    hint = seen.copy()
    hint[:2] -= step
    spot2 = yield from spot(g, hint, 0.428)
    correction = spot2[:2] - np.r_[standoff, balance_SIDES[h] * side]
    if np.linalg.norm(correction) > 0.041 and np.linalg.norm(correction) < 0.33:
        yield from g.loaded(
            active,
            correction,
            0.0,
            sway=0.75,
            step=0.082,
            stiffness=0.96,
            mass=0.0,
            pause=17,
            swing=26,
            transfer=16,
            height=0.033,
            T=0.301,
            maxturn=0.271,
            init=19,
            end=31,
            ramp=19,
        )
        spot2[:2] -= correction
    g.log.append(('step_on', g.steps, *spot2))
    return spot2


def pattern(h, point, extent=0.244, heel=0.11, down=0.004, up=0.139, left=0.976, dz=0.0):
    v = servo_STAND[0].copy()
    pos = point[:2] - np.r_[extent + heel, 0.0]
    pos[0] = np.clip(pos[0], 0.036, 0.168)
    pos[1] = balance_SIDES[h] * np.clip(balance_SIDES[h] * pos[1], 0.069, 0.192)
    initial = v[h].copy()
    other = 1 - h
    section = []
    load = 0.5

    def hold(to, n, stage):
        nonlocal load
        start = load
        for t in phase(n):
            load = mix(start, to, t)
            section.append((v.copy(), load, stage, t))

    def foot(target, n, stage):
        start = v[h].copy()
        for t in phase(n):
            v[h] = mix(start, target, t)
            section.append((v.copy(), load, stage, t))

    hold(0.5, 23, 'shift')
    hold(float(h), 43, 'shift')
    foot(initial + [0.0, 0.0, up, 0.0], 26, 'lift_foot')
    foot(np.r_[pos, initial[2] + up, 0.0], 27, 'step')
    foot(np.r_[pos, initial[2] + down, 0.0], 35, 'press')
    fraction = left if h else 1.0 - left
    hold(fraction, 22, 'keep')
    hold(fraction, 109, 'lower')
    hold(fraction, 39, 'release')
    hold(fraction, 42, 'pause')
    hold(fraction, 82, 'retract')
    hold(float(h), 16, 'keep')
    foot(np.r_[pos, initial[2] + up, 0.0], 31, 'let_go')
    foot(initial + [0.0, 0.0, up, 0.0], 27, 'retract_foot')
    foot(initial, 34, 'reset_foot')
    hold(0.5, 44, 'balance')
    hold(0.5, 43, 'done')
    feet = np.stack([v[0] for v in section])
    load = np.array([v[1] for v in section])
    zmp = feet[:, 1, :2] + (feet[:, 0, :2] - feet[:, 1, :2]) * load[:, None] + np.r_[0.032, 0.0]
    kernel = np.exp(-np.abs(np.arange(-100, 101)) * 0.02 / 0.293)
    kernel /= kernel.sum()
    com = np.column_stack([np.convolve(np.pad(z, 100, mode='edge'), kernel, mode='valid') for z in zmp.T])
    for j, (v, l, k, t) in enumerate(section):
        yield v, l, zmp[j], com[j], k, t


def press(g, p, h, U, dx=-0.012, dy=0.0, dz=0.211, twist=0.0, lean=0.153, yaw=0.035, slant=0.0, **options):
    b = g.b
    side = balance_SIDES[h]
    q = b.q.copy()
    xyz0, rot = b.tools(g.pad)
    tool = xyz0[h].copy()
    R = rot[h].copy()
    old = q[servo_HAND[h]].copy()
    final = p + np.r_[dx, -side * dy, dz]
    A = U @ servo_exp(np.r_[0.0, twist, slant])
    w = q[12:15].copy()
    base = g.tilt.copy()
    desired = np.r_[-side * yaw, 0.0, 0.157]
    goaltilt = np.r_[lean, 0.0]
    placed = False
    for feet, l, zmp, com, k, t in pattern(h, p, **options):
        if k == 'lower' and not placed:
            # Recompute the starting grip after the weight shift onto one
            # foot. A pre-step reference would jerk the hand sideways.
            pose, frame = b.tools(g.pad)
            tool = pose[h].copy()
            R = frame[h].copy()
            placed = True
        g.stage = k
        if k in ('shift', 'lift_foot', 'step', 'press'):
            u = 0.0
            op = 0.0
        elif k == 'lower':
            u = t
            op = 0.0
        elif k == 'release':
            u = 1.0
            op = t
        elif k == 'pause':
            u = 1.0
            op = 1.0
        elif k == 'retract':
            u = 1.0 - t
            op = 1.0
        elif k == 'keep':
            u = 0.0
            op = 1.0 if np.linalg.norm(q[servo_HAND[h]]) < 0.01 else 0.0
        else:
            u = 0.0
            op = 1.0
        q[12:15] = mix(w, desired, u)
        q[servo_HAND[h]] = mix(old, np.zeros(7), op)
        tilt = mix(base, goaltilt, u)
        if u > 0.0 or k in ('lower', 'retract'):
            goal = mix(tool, final, u)
            goal[2] += 0.12 * 4.0 * u * (1.0 - u)
            Q = action_blend(R, A, u)
            prev = q[servo_ARM[h]].copy()
            q = b.aim(
                q,
                xyz(goal),
                np.stack([Q, Q]),
                (h,),
                g.pad,
                g.alt,
                tilt,
                com,
                iters=3,
                feet=feet,
                regular=0.031,
                orient=0.085,
            )
            q[servo_ARM[h]] = prev + np.clip(q[servo_ARM[h]] - prev, -0.045, 0.045)
        yield b.command(g.ob, feet, l, zmp, com, 0.0, g.alt, tilt, q[12:])
    yield from g.wait(50)


def pedal_dispose(g, a, p, U, h):
    z = yield from near_bin(g, a, p, U, h)
    yield from press(g, z, h, U, **getattr(g, 'foot_options', {}))


# Remember a receiver seen before turning away to reach the first piece.
def relay_remember(g, d):
    if len(d.effects) < 2:
        return
    a, b = d.effects[:2]
    if len(a.active) != 1 or not a.released or len(b.active) != 2 or b.spread < 0.245 or b.rise < 0.081:
        return
    if abs(d.offset) < 0.85 or not distinct(a.destination):
        return
    e = stereo_expose(g.b, g.ob, g.image, d.pitch)
    prior = d.target + balance_yawmat(d.offset) @ a.net
    level = np.clip(a.exit[2] - 0.061, 0.60, 1.06)
    regions0 = receiving_regions(e, a.destination, level, prior)
    if not regions0:
        return
    s, p, w, border = regions0[0]
    if s < 0.46 or not 0.19 < np.min(w) < 0.86:
        return
    point = np.r_[p, level + 0.045]
    g.log.append(('cached', g.steps, *point, *w, s))
    return point


def relay_return_to(g, p):
    sign = balance_SIDES[g.d.active[0]]
    theta = np.arctan2(p[1], p[0])
    angle = theta + 0.146 * sign
    delta = np.r_[0.485, sign * 0.127]
    final = p + [0.0, 0.0, 0.164]
    goal = p[:2] - balance_yawmat(angle)[:2, :2] @ delta
    return final, goal, angle


def relay_unload(
    g,
    a,
    h,
    U,
    lift,
    goal,
    angle,
    reach=0.458,
    bias=-0.048,
    sideway=0.003,
    level=0.124,
    speed=0.077,
    move=0.0,
    rotate=0.0,
):
    """Turn clear of the first support, let go over the opening and bring the arm back."""
    exp, symmetric, folded, ARM, HAND, TUCKED = (
        servo_exp,
        action_symmetric,
        action_folded,
        servo_ARM,
        servo_HAND,
        servo_TUCKED,
    )
    sign = balance_SIDES[h]
    p = g.cached.copy()
    angle += rotate
    local = np.r_[reach, sign * 0.12]
    goal = p[:2] - balance_yawmat(angle)[:2, :2] @ local

    def leg(step, turn, first):
        yield from g.loaded(
            (h,),
            step,
            turn,
            sway=0.712,
            step=speed,
            stiffness=0.96,
            mass=0.22 if first else 0.0,
            pause=15,
            swing=28,
            transfer=18,
            height=0.033,
            T=0.303,
            maxturn=0.237,
            init=23,
            end=32,
            ramp=20,
        )

    if move:
        first = np.r_[-move, 0.0]
        yield from leg(first, 0.0, True)
        yield from leg(goal - first, angle, False)
    else:
        yield from leg(goal, angle, True)
    g.stage = 'survey'
    yield from g.wait(22, True)
    dest = np.r_[local, p[2]]
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    seen = receiving_regions(e, a.destination, p[2] - 0.036, dest, 0.386)
    if seen:
        s, x, w, b = seen[0]
        g.log.append(('ring', g.steps, *x, *w, s))
        dest[:2] += np.clip(x - dest[:2], [-0.115, -0.106], [0.094, 0.145]) * (0.65 if b else 0.9)
    target = dest + [bias, sideway, level]
    g.last_center = dest
    g.last_heading = angle
    g.stage = 'deliver'
    yield from g.move_tool(h, target, U, 81, tilt=[0.085, 0.0], waist=[-0.124 * sign, 0.0, 0.091])
    yield from g.wait(16)
    g.stage = 'release'
    yield from g.move_tool(h, target, U, 42, grip=np.zeros(7))
    yield from g.wait(21)
    g.stage = 'retract'
    yield from g.move_tool(h, np.r_[target[0] - 0.07, sign * 0.29, max(1.04, target[2] + 0.087)], U, 61)
    q = folded()
    q[ARM[h]] = np.r_[0.653, 0.356 * sign, 0.0, -0.866, 0.0, 0.0, 0.0]
    yield from g.joints(q, 90, tilt=(0.0, 0.0))
    yield from g.joints(folded(), 81)
    yield from g.wait(33, True)


def relay_with_payload(g, p, turn, half):
    pair = grasp_pair_pair
    # Oppose the fingers to the thumb around the side panel, below the rim.
    height = 0.263234
    yield from pair(
        g,
        p,
        turn,
        half,
        height,
        'straight',
        x=-0.089797,
        z=0.001688,
        offset=-0.016958,
        press=22.246621,
        draw=-0.010928,
        pitch=-0.108435,
        roll=0.215397,
        wrist=-0.1396,
        grip=(0.906483, 1.72, 0.652669, 1.136232, 0.212332),
        pre=0.0,
        support=-1.140892,
        lean=0.149976,
    )
    g.bulky = True
    yield from g.transfer(g.d.effects[0], p, None, (0, 1), box=(half - 0.0275, turn, height))
    g.bulky = False


# After turning out of an aisle, use a fresh RGB measurement in the foot frame.
def lip(e, height, pred):
    # Find plausible segments, then intersect their viewing rays with the
    # work plane. Suppress a contrast edge on the hand or the head of the load.
    im = cv2.cvtColor(e.rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(im)[0]
    if lines is None or len(lines) == 0:
        return
    u = lines[:, 0].reshape(-1, 2, 2)
    v = sight_unproject(u[..., 0], u[..., 1], height, e.eye, e.r, e.pitch)[..., :2]
    valid = np.max(np.abs(v), axis=(1, 2)) < 3.6
    space = np.linalg.norm(v[:, 0] - v[:, 1], axis=1)
    pixels = np.linalg.norm(u[:, 0] - u[:, 1], axis=1)
    valid &= (space > 0.159) & (pixels > 45.0) & (np.min(v[:, :, 0], axis=1) > 0.15)
    if not valid.any():
        return
    w = v[valid]
    delta = w[:, 1] - w[:, 0]
    normals = np.column_stack((delta[:, 1], -delta[:, 0])) / space[valid, None]
    normals *= np.where(normals[:, :1] > 0.0, 1.0, -1.0)
    width = space[valid]
    center = w.mean(1)
    xs = np.einsum('ij,ij->i', normals, center)
    dist = abs(xs - pred[0] + 0.21)
    side = np.maximum(abs(center[:, 1] - pred[1]) - 0.5 * width, 0.0)
    ok = (normals[:, 0] > 0.72) & (xs > 0.286) & (xs < max(1.08, pred[0] + 0.385))
    if not ok.any():
        return
    quality = (
        np.clip(pixels[valid] / 251.0, 0.0, 1.0)
        + 0.35 * np.clip(width / 0.6, 0.0, 1.0)
        + 0.41 * normals[:, 0]
        - 0.22 * dist
        - 0.54 * side
        - 0.44 * xs
    )
    k = np.argmax(quality - 100.0 * (~ok))
    if quality[k] < 0.69:
        return
    return np.r_[xs[k], np.arctan2(*normals[k][::-1]), center[k], width[k], quality[k]]


def opposite_crossing(g, a, h, p, angle, hold, reach=0.516, margin=0.155, nudge=0.0):
    active = (h,)
    # Make a little room to swing the elbow, then face the receiving side.
    face = angle
    turn = np.arctan2(a.net[1], a.net[0])
    steep = np.arctan2(np.sin(turn - face), np.cos(turn - face))
    face = np.clip(face + 0.46 * steep, -3.19, 3.19)
    start = np.r_[-margin, 0.0]
    yaw = np.clip(face, -0.426, 0.426)
    yield from g.loaded(
        active,
        start,
        yaw,
        sway=0.749,
        step=0.111,
        stiffness=0.95,
        mass=0.20,
        pause=18,
        swing=28,
        transfer=18,
        height=0.03276,
        T=0.30279,
        maxturn=0.254,
        init=26,
        end=36,
        ramp=21,
    )
    yield from g.loaded(
        active,
        np.zeros(2),
        face - yaw,
        sway=0.715,
        step=0.091,
        stiffness=0.95,
        mass=0.0,
        pause=18,
        swing=29,
        transfer=19,
        height=0.03276,
        T=0.30279,
        maxturn=0.242,
        init=26,
        end=36,
        ramp=21,
    )
    g.stage = 'focus'
    yield from g.wait(22, True)
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    # Desired location after the two turns, in local coordinates.
    point = p.copy()
    point[:2] = survey_basis(-face) @ (p[:2] - start)
    floor = np.clip(a.exit[2] - (0.06 if abs(g.d.hand[h, 2, 1]) > 0.65 else 0.093), 0.513, 1.18)
    color = distinct(a.destination)
    T = lip(e, floor, point)
    r = receiving_regions(e, a.destination, floor, point, 1.13) if color else []

    offset = np.array([reach, balance_SIDES[h] * 0.158])
    heading = 0.0
    if r:
        merit, mid, span, cropped = r[0]
        g.log.append(('receiver2', g.steps, *mid, *span, merit, int(cropped)))
        if merit > 0.295 and max(span) > 0.25:
            point[:2] = mid
            point[0] += 0.026 + nudge
            if not cropped:
                point[0] = max(point[0], 0.461)
            if cropped and T is not None and T[4] > 0.52:
                point[0] = np.clip(point[0], T[0] + 0.145, T[0] + 0.315)
            heading = np.clip(np.arctan2(point[1], point[0]) * 0.53, -0.51, 0.51)
            point[2] = floor + 0.086
    elif T is not None:
        g.log.append(('lip2', g.steps, *T))
        lipx, heading, cx, cy, span, _ = T
        adjusted = np.clip(point[1], cy - 0.34 * span, cy + 0.34 * span)
        adjusted = np.clip(adjusted, -0.433, 0.433)
        point[0] = (lipx + 0.191 - adjusted * np.sin(heading)) / np.cos(heading) + nudge
        point[1] = adjusted
        point[2] = floor + 0.124
    else:
        point[0] = np.clip(point[0], 0.431, 0.5 + np.linalg.norm(a.net[:2]) * 0.59)
        point[1] = np.clip(point[1], -0.48, 0.48)
    shelf = a.net[2] < -0.143 and g.d.hand[h, 2, 2] > 0.74
    if shelf:
        landing = merchandise_landing
        measured = landing(g, h)
        if measured is not None:
            point, heading = measured
        # A second plank can lie immediately above the landing zone. Lower
        # the article in the aisle before walking a projecting hand under it.
        d, lat, before, slow = getattr(g, 'return_motion', (0.504, 0.153, 0.0, 1.0))
        offset[:] = d, balance_SIDES[h] * lat
        if before:
            hold[:] = [0.301, balance_SIDES[h] * 0.208, before]
            pose, R = g.b.tools(g.pad)
            g.stage = 'lower_load'
            yield from g.move_tool(
                h, hold, R[h].copy(), 86, waist=[-0.084 * balance_SIDES[h], 0.0, 0.148], tilt=[0.085, 0.0]
            )
            yield from g.wait(15)
    travel = point[:2] - survey_basis(heading) @ offset
    g.log.append(('lastwalk', g.steps, *point, *travel, heading))
    if np.linalg.norm(travel) > 0.042 or abs(heading) > 0.087:
        length = curve_step(travel, heading, side=0.066)
        if shelf:
            yield from g.loaded(
                active,
                travel,
                heading,
                sway=0.731,
                step=0.91 * length * slow,
                stiffness=1.019,
                mass=0.0,
                pause=19,
                swing=24,
                transfer=16,
                height=0.031,
                T=0.298,
                maxturn=0.237,
                init=22,
                end=31,
                ramp=21,
            )
        else:
            yield from g.loaded(
                active,
                travel,
                heading,
                sway=0.724,
                step=0.965 * length,
                stiffness=0.95,
                mass=0.0,
                pause=19,
                swing=28,
                transfer=19,
                height=0.03276,
                T=0.30279,
                maxturn=0.237,
                init=26,
                end=36,
                ramp=21,
            )
    else:
        travel *= 0.0
        heading = 0.0
    p[:2] = start + survey_basis(face) @ point[:2]
    p[2] = point[2]
    return np.r_[start + survey_basis(face) @ travel, face + heading]


# A small payload on its way to another tray.
def exchange_options(d, h):
    technique, BRIDGE, HUB = suspension_technique, suspension_BRIDGE, suspension_HUB
    hold = technique(d, h)
    if hold is BRIDGE:
        return dict(reach=0.464, raise_view=0.19, nudge=0.052, face_weight=0.69, tilt=-0.04)
    if hold is HUB:
        return dict(
            reach=0.489,
            raise_view=0.263,
            lift_first=0.0,
            tilt=0.03,
            nudge=0.157,
            bias=-0.22,
            face_weight=0.65,
            stride=0.83,
            bounds=(0.75, 0.664),
        )
    return dict(reach=0.45, raise_view=0.263, lift_first=0.094, tilt=0.039)


def exchange_cart(
    g,
    a,
    h,
    final,
    angle,
    reach=0.509,
    face_weight=0.77,
    raise_view=0.285,
    nudge=0.0,
    stride=1.0,
    bias=0.0,
    lift_first=0.0,
    tilt=0.0,
    bounds=None,
    correct=0.0,
):
    # The first sway points toward the corridor, the second one toward the tray.
    side = balance_SIDES[h]
    turn = np.arctan2(a.net[1], a.net[0])
    direction = angle + face_weight * np.arctan2(np.sin(turn - angle), np.cos(turn - angle))
    direction = np.arctan2(np.sin(direction), np.cos(direction))
    start = np.r_[-0.188, 0.0]
    yaw = np.clip(direction, -0.52, 0.52)
    active = (h,)
    if lift_first:
        tool, Q = g.b.tools(g.pad)
        yield from g.move_tool(h, tool[h] + [0.0, 0.0, lift_first], Q[h].copy(), 53)
    yield from g.loaded(
        active,
        start,
        yaw,
        sway=0.764,
        step=0.109,
        stiffness=0.957,
        mass=0.23,
        pause=12,
        swing=23,
        transfer=15,
        height=0.034,
        T=0.298,
        maxturn=0.287,
        init=20,
        end=27,
        ramp=18,
    )
    yield from g.loaded(
        active,
        [0.0, 0.0],
        direction - yaw,
        sway=0.712,
        step=0.097,
        stiffness=0.949,
        mass=0.0,
        pause=10,
        swing=23,
        transfer=14,
        height=0.03276,
        T=0.298,
        maxturn=0.294,
        init=18,
        end=26,
        ramp=18,
    )
    g.stage = 'focus'
    tool, Q = g.b.tools(g.pad)
    q0 = g.b.q[12:15].copy()
    pose = tool[h].copy()
    R = Q[h].copy()
    if raise_view:
        yield from g.move_tool(
            h, pose, R, 51, waist=q0 - [0.0, 0.0, raise_view * 0.76], tilt=[0.046 - raise_view * 0.24, 0.0]
        )
    yield from g.wait(17, True)
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    p = final.copy()
    p[:2] = survey_basis(-direction) @ (p[:2] - start)
    floor = np.clip(g.d.rel[2] - 0.004, 0.693, 0.914)
    candidates = receiving_regions(e, a.destination, floor, p, 1.26)
    T = lip(e, floor, p)
    allow = False
    if candidates:
        strength, point, extent, cropped = candidates[0]
        g.log.append(('receptacle', g.steps, *point, *extent, strength, int(cropped)))
        if strength > 0.238 and min(extent) > 0.12:
            p[:2] = point
            if cropped and abs(point[1]) < 0.26:
                p[0] += 0.092
            if abs(p[1]) > 0.58:
                p[1] *= 0.78
            allow = True
    if not allow and T is not None:
        x, theta, ox, oy, length, _ = T
        p[:2] = [ox + 0.234, oy]
        if length > 0.62:
            p[1] = np.clip(p[1], -0.31, 0.31)
        g.log.append(('border', g.steps, *T))
    elif not allow:
        p[0] = np.clip(p[0], 0.519, 1.11)
        p[1] = np.clip(p[1], -0.51, 0.51)
    if raise_view:
        yield from g.move_tool(h, pose, R, 46, waist=q0, tilt=[0.046, 0.0])
    p[0] += nudge
    p[1] += bias
    if bounds is not None:
        p[0] = min(p[0], bounds[0])
        p[1] = np.clip(p[1], -bounds[1], bounds[1])
    g.tray_correction = correct
    p[2] = floor + 0.159 + tilt
    angle2 = np.clip(np.arctan2(p[1], p[0]) * 0.73, -0.51, 0.51)
    xy = p[:2] - survey_basis(angle2) @ np.r_[reach, 0.169 * side]
    xy[0] = np.clip(xy[0], -0.14, 0.779)
    g.log.append(('tray', g.steps, *p, *xy, angle2))
    if np.linalg.norm(xy) > 0.039 or abs(angle2) > 0.08:
        length = curve_step(xy, angle2, side=0.07)
        yield from g.loaded(
            active,
            xy,
            angle2,
            sway=0.747,
            step=stride * length,
            stiffness=0.95,
            mass=0.0,
            pause=15,
            swing=24,
            transfer=16,
            height=0.034,
            T=0.30279,
            maxturn=0.266,
            init=22,
            end=31,
            ramp=19,
        )
    else:
        xy *= 0.0
        angle2 = 0.0
    final[:2] = start + survey_basis(direction) @ p[:2]
    final[2] = p[2]
    return np.r_[start + survey_basis(direction) @ xy, direction + angle2]


# Retrieve a coloured object through an open aperture using the last hinge as a reference.
def recess_cupboard(prev):
    return (
        prev.level_fraction > 0.655
        and 0.14 < prev.level_motion < 0.79
        and prev.sweep[0] < -0.106
        and abs(prev.sweep[1]) > 0.092
    )


def recess_intermediate(a, following):
    # Often a second short adjustment of an already opened door.
    return (
        len(following) == 1
        and a.released > 0.5
        and a.move < 0.34
        and a.rise < 0.17
        and abs(a.net[0]) < 0.135
        and following[0].relative[2] < a.relative[2] - 0.135
    )


def recess_shape(d):
    c = d.colors
    if c is None:
        return 'solid'
    # Relative red/blue and green/blue contrasts estimated at the demonstrated grasp.
    if c[0, 0] < -28:
        return 'spine'
    if c[0, 0] > 94 and c[0, 1] < 34:
        return 'label'
    if c[0, 0] > 62 and c[0, 1] > 34:
        return 'round'
    return 'solid'


def expected(panel, d, side):
    kind = recess_shape(d)
    p = np.r_[panel[:2], d.rel[2]]
    if kind == 'spine':
        p[:2] += [0.137, -side * 0.154]
    elif kind == 'label':
        p[:2] += [0.223, side * 0.243]
    else:
        p[:2] += [0.205, side * 0.036]
    return p


def recess_detect(q, kind, p):
    mx = np.array([0.228, 0.327 if kind != 'round' else 0.197, 0.162])
    patch = q[(np.abs(q[:, :3] - p) < mx).all(1)]
    r, g, b = patch[:, 4:7].T
    if kind == 'label':
        mask = (r > 32) & (r > 1.56 * g + 5) & (r > 1.44 * b + 6)
    elif kind == 'round':
        mask = (r > 65) & (r > 1.21 * g + 3) & (r > 1.47 * b + 14)
    else:
        mask = (b > 1.37 * r + 5) & (b > 1.03 * g) & (r < 92)
    xyz = patch[mask, :3]
    choices = []
    for u in shapes_components(xyz, 0.008, 2):
        low, high = np.percentile(u, [5, 95], axis=0)
        span = high - low
        if span[1] > 0.142 or span[2] < 0.018 or len(u) < 29:
            continue
        mid = 0.5 * (high + low)
        if kind == 'spine':
            if span[0] > 0.256:
                continue
            front = u[u[:, 0] < low[0] + 0.023]
            mid[1] = np.median(front[:, 1])
            mid[0] = low[0] + 0.017
            mid[2] = p[2] + np.clip(mid[2] - p[2], -0.019, 0.021)
        elif kind == 'label':
            if span[2] > 0.191:
                continue
            mid[0] = low[0] + 0.034
            mid[2] += 0.007
        else:
            mid[0] = low[0] + 0.039
            mid[2] = high[2] - 0.041
            if span[0] > 0.164:
                continue
        penalty = np.linalg.norm((mid - p) * [1.0, 0.79, 1.3])
        score = min(1.0, len(u) / 170) + min(0.44, 4.7 * span[2]) - penalty * 2.4
        choices.append((score, mid, span))
    return max(choices, key=lambda v: v[0]) if choices else None


def fix(g, p, kind, zoom=False):
    views = yield from g.scan(p, angle=0.144 if zoom else 0.21, slope=0.055)
    if zoom and kind == 'round':
        g.close_shots = views
    if kind == 'label':
        select = leading_select
        row = select(views, p, g.d)
        if row is not None:
            score, c, details = row
            if not zoom or np.linalg.norm(c[:2] - p[:2]) < 0.178:
                g.row_observed = True
                g.log.append(('ahead', g.steps, *c, score, *details[2:]))
                return c
    if kind == 'spine' and (zoom or getattr(g, 'sight_far', False)):
        edge = spine_edge
        c = edge(views, p, g.d.rel[2])
        if c is not None:
            c = c[:3] + [-0.004, 0.006, -0.001]
            g.log.append(('bookedge', g.steps, *c))
            return c
    q = stereo_points(*views, p, extent=0.333 if zoom else 0.46)
    c = recess_detect(q, kind, p)
    if c is None:
        g.log.append(('occluded', g.steps, *p))
        return p
    score, mid, span = c
    g.log.append(('interior', g.steps, *mid, score, *span))
    if score < 0.12 or np.linalg.norm(mid[:2] - p[:2]) > (0.141 if zoom else 0.288):
        return p
    return mid


def recess_locate(g, d, side):
    kind = recess_shape(d)
    p = expected(g.panel, d, side)
    h = d.active[0]
    point = yield from fix(g, p, kind)
    # Stay a little farther away than an open tabletop to clear the upper shelf.
    dest = np.r_[0.432 if kind == 'spine' else 0.451, balance_SIDES[h] * 0.166]
    adjust = getattr(g, 'enter_by', None)
    if adjust is not None:
        dest += np.asarray(adjust[:2])
    move = point[:2] - dest
    move[0] = np.clip(move[0], -0.07, 0.293)
    move[1] = np.clip(move[1], -0.283, 0.52 if kind == 'label' else 0.399)
    if kind == 'label' and getattr(g, 'row_observed', False):
        move = np.clip(point[:2] - dest, [-0.073, -0.277], [0.381, 0.913])
        if move[1] > 0.462:
            offset = yield from g.walk_to(np.r_[0.0, move[1] - 0.13], 0.0)
            point[:2] -= offset[:2]
            move -= offset[:2]
    if np.linalg.norm(move) > 0.047:
        if adjust is not None and adjust[2] and abs(move[1]) > 0.126:
            # Slide clear of the swinging leaf before entering the opening.
            lateral = np.r_[min(0.0, move[0]), move[1] * adjust[2]]
            delta = yield from g.walk_to(lateral, 0.0)
            point[:2] -= delta[:2]
            move -= lateral
        shift = yield from g.walk_to(move, 0.0)
        point[:2] -= shift[:2]
    fine = yield from fix(g, point, kind, True)
    if kind == 'spine' and 0.495 < fine[0] < 0.658 and g.log[-1][0] == 'bookedge':
        delta = np.r_[min(0.126, fine[0] - 0.438), np.clip(fine[1] - dest[1], -0.114, 0.117)]
        moved = yield from g.walk_to(delta, 0.0)
        fine[:2] -= moved[:2]
        fine = yield from fix(g, fine, kind, True)
    if kind == 'label' and getattr(g, 'row_observed', False) and fine[0] > 0.509:
        extra = yield from g.walk_to([np.clip(fine[0] - 0.472, 0.045, 0.137), 0.0], 0.0)
        fine[:2] -= extra[:2]
        fine = yield from fix(g, fine, kind, True)
    if kind == 'label' and fine[2] < d.rel[2] - 0.052:
        fine[2] = float(d.rel[2]) - 0.022
    fine[:2] = dest + np.clip(fine[:2] - dest, [-0.046, -0.141], [0.077, 0.121])
    g.log.append(('aperture', g.steps, *fine))
    return fine


def pull(
    g,
    d,
    p,
    dx=0.0,
    dy=0.0,
    dz=0.0,
    turn=0.0,
    bank=0.0,
    tip=0.0,
    pre=0.121,
    up=0.02,
    openf=0.0,
    fold=1.0,
    extend=0.0,
    retreat=0.125,
    raise_by=0.042,
    hinge=0.09,
    lean=0.296,
    waist=0.071,
    pitch=0.092,
    alt=0.715,
):
    h = d.active[0]
    s = balance_SIDES[h]
    R = balance_yawmat(-s * turn) @ d.hand[h] @ servo_exp(np.r_[-s * bank, tip, 0.0])
    p = p + [dx, -s * dy, dz]
    yield from g.upper(
        h,
        p,
        R,
        displace=[-pre, 0.0, up],
        opened=openf,
        alt=alt,
        lean=lean,
        waist=[-s * waist, 0.0, pitch],
        clear=False,
    )
    yield from g.grip(h, p, R, bias=[extend, 0.0, 0.0], close=servo_TUCKED[h] * fold)
    p[0] += extend
    g.stage = 'extract'
    out = p + [-retreat, 0.0, raise_by]
    A = servo_exp(np.r_[0.0, -hinge, 0.0]) @ R
    yield from g.move_tool(h, out, A, 90, tilt=[0.142, 0.0], waist=[-0.065 * s, 0.0, 0.104])
    end = np.r_[0.296, s * 0.194, max(p[2] + 0.16, 0.916)]
    yield from g.move_tool(h, end, A, 81, tilt=[0.057, 0.0], waist=[-0.125 * s, 0.0, 0.113], alt=0.746)
    yield from g.wait(72)
    g.hoisted = end
    return p, R, gripfeedback_resistance(g, h)


def recess_retrieve_from(g, d, side):
    if recess_shape(d) == 'label':
        yield from hold_open(g, side, 0.331078, 0.007801, 0.907055, 0.695871, 0.134868, 0.216409, -0.044854)
    p = yield from recess_locate(g, d, side)
    grip = ENCLOSED.get(recess_shape(d))
    if recess_shape(d) == 'label' and getattr(g, 'row_observed', False):
        grip = FRONT
        g.aisle_options = dict(back=1.43, bend=1.50, clear=1.37, offset=-0.128)
    if grip is None:
        q, R, g.gripped = yield from pull(g, d, p)
    else:
        q, R, g.gripped = yield from recess_insert(g, d, p, grip)
    if grip is not None and not g.gripped:
        second = regain_second
        retry = yield from second(g, d, p, grip)
        if retry is not None:
            q, R, g.gripped = retry
        if not g.gripped:
            g.stage = 'search_end'
            yield from g.wait(88, True)
            return
    a = d.effects[0]
    if a.released > 0.5:
        if recess_shape(d) == 'label' and a.move > 2.75:
            # Pitch a slender item across the hand before a long walk.
            # With less downward force along its axis it can rest against a finger.
            h = d.active[0]
            g.stage = 'orient'
            x, A = g.b.tools(g.pad)
            B = servo_exp(np.r_[0.03 * balance_SIDES[h], 0.74, 0.0]) @ A[h]
            yield from g.move_tool(h, x[h].copy(), B, 61, grip=g.b.q[servo_HAND[h]].copy())
        g.aperture_departure = True
        yield from g.transfer(a, q, R, d.active)
        g.aperture_departure = False
    else:
        yield from g.wait(83)


def hold_open(g, side, x=0.29, drift=0.072, z=0.829, to=0.613, y=0.123, tip=0.16, t=0.194):
    # A wide door is initially pushed only partway round by the hooked grip.
    # Enter near the body then press the inner face with the back of a bent hand.
    h = 0 if side > 0 else 1
    g.stage = 'widen'
    r = balance_yawmat(side * tip)
    yield from g.move_tool(h, np.r_[x, side * y, z], r, 73, tilt=[0.073, 0.0], waist=[0.07 * side, 0.0, 0.073])
    yield from g.move_tool(
        h,
        np.r_[x + drift, side * to, z + 0.065],
        balance_yawmat(side * (tip + 0.85)),
        83,
        tilt=[0.078, 0.0],
        waist=[side * t, 0.0, 0.055],
    )
    yield from g.wait(10)
    yield from g.move_tool(h, np.r_[x - 0.043, side * 0.237, z + 0.022], r, 71, waist=[0.06 * side, 0.0, 0.09])
    yield from g.joints(action_folded(), 74, tilt=[0.0, 0.0])


def recess_insert(g, d, p, u):
    if recess_shape(d) == 'spine':
        draw = crease_draw
        q, V = yield from draw(g, d, p, u)
        return q, V, gripfeedback_resistance(g, d.active[0])
    if recess_shape(d) == 'round':
        curl, seek = scoopfruit_curl, scoopfruit_seek
        center = p + [-0.015, 0.003, -0.009]
        if getattr(g, 'close_shots', None):
            expected = p.copy()
            expected[2] = round(float(d.rel[2]) - 0.010, 3)
            candidate = seek(g.close_shots, expected)
            if candidate is not None and np.linalg.norm(candidate[:2] - p[:2]) < 0.144:
                g.log.append(('curve', g.steps, *candidate))
                center = candidate + [0.002, -0.016, -0.003]
            g.close_shots = None
        q, V = yield from curl(g, center, u)
        return q, V, gripfeedback_resistance(g, d.active[0])
    (
        x,
        y,
        z,
        yaw,
        bank,
        tip,
        lean,
        waist,
        bend,
        alt,
        spread,
        spread2,
        thumb,
        curl,
        fold,
        strong,
        drive,
        delta,
        up,
        dist,
        dy,
        dz,
        turn,
        tilt,
        roll,
        high,
        spin,
        spin2,
        spin3,
    ) = u
    h = d.active[0]
    s = balance_SIDES[h]
    R = balance_yawmat(-s * yaw) @ d.hand[h] @ servo_exp(np.r_[-s * bank, tip, 0.0])
    anchor = p + [x, -s * y, z]
    opening = np.r_[spread, spread2, 0.01, 0.0, 0.0, 0.0, 0.0] * s
    close = servo_TUCKED[h] * fold
    close[:3] = np.r_[thumb, curl, strong] * s
    advance = 0.222 if recess_shape(d) == 'label' else 0.117
    if recess_shape(d) == 'label':
        g.stage = 'fold'
        q = action_folded()
        q[servo_ARM[h]] = np.r_[0.997, 0.299 * s, 0.0, -0.899, 0.0, 0.012, 0.0]
        yield from g.joints(q, 83)
        yield from g.wait(11)
    yield from g.upper(
        h,
        anchor,
        R,
        displace=[-advance, 0.0, up],
        opened=opening,
        alt=alt,
        lean=lean,
        waist=[-s * waist, 0.0, bend],
        clear=False,
    )
    yield from g.grip(h, anchor, R, bias=[drive, -s * delta, 0.0], close=close)
    anchor += np.r_[drive, -s * delta, 0.0]
    g.stage = 'extract'
    mid = anchor + [-dist, -s * dy, dz]
    A = balance_yawmat(-s * turn) @ R @ servo_exp(np.r_[-s * roll, tilt, 0.0])
    yield from g.move_tool(h, mid, A, 88, tilt=[0.174, 0.0], waist=[0.025, 0.0, 0.074], alt=0.729)
    g.stage = 'clear'
    end = np.r_[0.275, s * 0.22, high]
    B = A @ servo_exp(np.r_[-s * spin, spin2, -s * spin3])
    yield from g.move_tool(h, end, B, 84, tilt=[0.043, 0.0], waist=[-0.125 * s, 0.0, 0.113], alt=0.746)
    yield from g.wait(76)
    g.hoisted = end
    return anchor, R, gripfeedback_resistance(g, h)


ENCLOSED = {
    'label': (
        -0.032207,
        -0.115824,
        0.047118,
        -0.579974,
        -0.190512,
        -0.056304,
        0.262126,
        0.159275,
        -0.049749,
        0.710271,
        -0.253262,
        -0.54425,
        -0.003472,
        0.653174,
        0.745895,
        0.975012,
        0.001396,
        0.012747,
        0.061819,
        0.128367,
        0.016998,
        0.033164,
        0.142512,
        0.113599,
        -0.160455,
        0.926048,
        -0.336355,
        0.227022,
        0.767597,
    ),
    'spine': (
        0.002861,
        -0.002105,
        -0.003682,
        -0.021242,
        -0.132076,
        0.403376,
        0.293982,
        0.278716,
        0.178577,
        0.709117,
        0.155689,
        0.029652,
        -0.040234,
        0.463303,
        0.607889,
        0.770884,
        0.029218,
        0.003928,
        0.040402,
        0.096545,
        0.030584,
        0.022615,
        0.029775,
        0.083864,
        -0.007926,
        0.870454,
        0.010123,
        0.496617,
        0.31991,
        0.125681,
        0.30892,
    ),
    'round': (
        0.006872,
        0.010907,
        0.005761,
        0.160146,
        0.321907,
        1.581818,
        0.322933,
        0.209761,
        0.080666,
        0.744838,
        -0.269607,
        -0.419656,
        0.86848,
        0.649507,
        1.159535,
        -0.002516,
        0.009292,
        -0.015684,
        0.154411,
        0.206687,
        -0.686952,
        -0.199888,
        0.053066,
    ),
}
FRONT = (
    -0.003878,
    0.021008,
    0.03279,
    -0.391385,
    -0.078668,
    -0.014118,
    0.267884,
    0.196556,
    -0.076424,
    0.711496,
    -0.41475,
    -0.629377,
    -0.082248,
    0.580928,
    0.799641,
    1.035117,
    0.009179,
    0.011175,
    0.080337,
    0.103165,
    0.03683,
    0.019507,
    -0.084141,
    0.072133,
    -0.152729,
    0.893182,
    -0.253788,
    0.152854,
    0.576753,
)


# Center an object over visible support while preserving a margin for the fingers.
def touchdown_region(view, z, color='navy'):
    # Motion frame is fixed to the soles. A filled silhouette lets the carried
    # object occlude a portion of a rim, provided its outer corners are visible.
    image, scale = bed_plane(view, z)
    r, g, b = [a.astype('f') for a in cv2.split(image)]
    if color == 'navy':
        bright = (b > 112) & (b > 1.08 * g) & (b > 1.35 * r)
        # deep blue basket surrounded by a light blue trolley
        mask = (b > 8) & (b > 1.045 * g) & (b > 1.237 * r) & (b > r + 4.0) & ~bright & (r < 0.341 * b)
    elif color == 'moss':
        mask = (g > 22) & (g > 1.064 * r) & (g > 1.043 * b) & (b > r * 0.74) & (b > 0.47 * g)
    elif color == 'gold':
        mask = (r > 68) & (r > 1.21 * g) & (g > b * 1.40) & (r > b * 1.96) & (g > r * 0.39)
    else:
        return
    mask = cv2.morphologyEx(mask.astype('B'), cv2.MORPH_CLOSE, np.ones((10, 10), 'B'))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 4), 'B'))
    edges = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    alternatives = []
    for edge in edges:
        area = cv2.contourArea(edge) / scale**2
        if area < 0.013 or area > 0.73:
            continue
        hull = cv2.convexHull(edge)
        a = cv2.minAreaRect(hull)
        short, long = sorted(np.array(a[1]) / scale)
        if not (0.058 < short < 0.765 and 0.143 < long < 1.03):
            continue
        fill = area / (short * long)
        hull_fill = area * scale**2 / cv2.contourArea(hull)
        local = uv2xy(a[0], scale)
        if not 0.16 < local[0] < 1.18:
            continue
        # Check how much of the outline is cropped by the current field of view.
        u, v, w, h = cv2.boundingRect(hull)
        center = uv2xy(hull[:, 0], scale)
        pixels = view.project(np.c_[center, np.full(len(center), z)])
        left = float(pixels[:, 0].min() < 5)
        right = float(pixels[:, 0].max() > 634)
        top = float(pixels[:, 1].min() < 5)
        cropped = bool(left or right or top)
        # Lightly prefer the section clear of all observed boundaries.
        roi = np.zeros((h + 2, w + 2), 'B')
        cv2.fillConvexPoly(roi, hull[:, 0] - [u - 1, v - 1], 1)
        dist = cv2.distanceTransform(roi, cv2.DIST_L2, 3)
        radius = dist.max() / scale
        if radius < 0.026:
            continue
        iy, ix = np.nonzero(dist > dist.max() * 0.70)
        deepest = uv2xy([u - 1 + np.mean(ix), v - 1 + np.mean(iy)], scale)
        weight = 0.26 if cropped else 0.12
        point = local + weight * (deepest - local)
        if cropped:
            point += np.r_[min(0.087, 0.31 * max(0.0, 0.43 - short)) * top, 0.064 * (left - right)]
        # Resolve a nearly hidden bin from its table when only one edge survives.
        score = (
            1.04
            + 0.49 * min(1.0, area / 0.16)
            + 0.31 * fill
            + 0.23 * hull_fill
            - 0.41 * cropped
            - 0.35 * abs(long - 0.54)
        )
        if short < 0.164:
            score -= 0.37
        alternatives.append((float(score), point, float(radius), short, long, float(fill), cropped))
    if not alternatives:
        return
    return max(alternatives, key=lambda r: r[0])


def touchdown_inspect_area(g, h, az=-0.33, el=-0.103, bend=0.021, t=53, dx=0.0, dy=0.0, dz=0.0):
    # Aim the torso above and to one side; keep the hand in place.
    g.stage = 'look_past'
    p, r = g.b.tools(g.pad)
    x = p[h].copy()
    R = r[h].copy()
    initial = (x, R, g.tilt.copy(), g.b.q[12:15].copy())
    yield from g.move_tool(
        h,
        x + np.r_[dx, (-dy if h else dy), dz],
        R,
        int(t),
        tilt=[bend, 0.0],
        waist=[az * (-1.0 if h == 0 else 1.0), 0.0, el],
    )
    yield from g.wait(17, True)
    return initial


def in_sight(g, prior, kind):
    result = touchdown_region(stereo_expose(g.b, g.ob, g.image, g.d.pitch), 0.846, 'navy')
    if result is None:
        return
    conf, point, radius, width, length, fill, cropped = result
    g.log.append(('bin_see', g.steps, *point, radius, width, length, fill, int(cropped)))
    if radius < 0.073 or conf < 1.01 or length < 0.238 or width < 0.159 or abs(point[1]) > 0.724:
        return
    # Width of a shallow container is understated when one side is hidden.
    if cropped:
        point[0] += np.clip(0.36 * (0.40 - width), 0.0, 0.071)
    return point


def touchdown_place(
    g,
    h,
    pre,
    R,
    az=-0.436,
    el=-0.111,
    extend=0.129,
    x0=0.41,
    y0=-0.188,
    reach=0.495,
    dx=0.019,
    dy=0.013,
    z=0.853,
    top=1.06,
    turn=0.42,
    w=1.0,
    gap=0.205,
    face=0.142,
    floor=0.754,
    stride=0.071,
    back=0.0,
    limit=0.159,
    slow=25,
    shift_y=0.0,
    tall=0.017,
    open_t=42,
    slide=0.0,
    spin=0.0,
    lean=0.169,
    clearance=0.0,
    ease=0.0033,
    settle=18,
    down=0.0,
    elbow=0.111,
    restore=True,
    low=0.0,
    direct=0.0,
    first_back=0.0,
):
    yaw = bed_turn
    shape = detail_shape
    yawmat = balance_yawmat
    descend = yielding_descend
    kind = shape(g.d, h)
    pour = binview_pour
    if (yield from pour(g, h, R, kind, pre)):
        return
    p = in_sight(g, pre, kind) if direct else None
    if p is not None and p[0] < direct and abs(p[1] - y0) < 0.132:
        p0, r0 = g.b.tools(g.pad)
        p0, r0, t0, q0 = p0[h].copy(), r0[h].copy(), g.tilt.copy(), g.b.q[12:15].copy()
        if first_back:
            step = min(-0.046, p[0] - first_back)
            yield from g.loaded(
                (h,),
                [step, 0.0],
                0.0,
                sway=0.733,
                step=0.084,
                stiffness=0.95,
                mass=0.0,
                pause=21,
                swing=28,
                transfer=18,
                height=0.033,
                T=0.302,
                maxturn=0.246,
                init=25,
                end=31,
                ramp=18,
            )
            p[0] -= step
        g.log.append(('close_bin', g.steps, *p))
    else:
        p0, r0, t0, q0 = yield from touchdown_inspect_area(g, h, az, el, 0.022, 79, -0.042, extend, -0.003)
        p = in_sight(g, pre, kind)
    if p is None:
        p = pre[:2].copy()
    else:
        p = (1.0 - w) * pre[:2] + w * p
    if clearance and p[0] < clearance and abs(p[1] - y0) <= limit:
        delta = np.array([np.clip(p[0] - x0, -0.192, -0.066), 0.0])
        if restore:
            yield from g.move_tool(h, p0, r0, 57, tilt=t0, waist=q0)
        yield from g.loaded(
            (h,),
            delta,
            0.0,
            sway=0.749,
            step=0.085,
            stiffness=0.946,
            mass=0.0,
            pause=19,
            swing=26,
            transfer=18,
            height=0.033,
            T=0.302,
            maxturn=0.245,
            init=25,
            end=29,
            ramp=18,
        )
        g.log.append(('clear_bin', g.steps, *delta))
        p -= delta
    elif p[0] > reach + 0.025 or p[0] < 0.294 or abs(p[1] - y0) > limit:
        a = np.clip(turn * np.arctan2(p[1] - y0, p[0]), -0.265, 0.265)
        step = p - yaw(a) @ np.r_[x0, y0]
        find_lip, palette = bed_find_lip, bed_palette
        im, s = bed_plane(stereo_expose(g.b, g.ob, g.image, g.d.pitch), floor)
        e = find_lip(palette(im)[0], s)
        side = False
        if e is not None:
            front, phi, level = e
            across = yaw(-phi) @ p
            if level > 0.38 and 0.018 < front < 0.632 and 0.12 < across[0] - front < 0.535:
                a = np.clip(phi - face * np.sign(phi), -0.39, 0.533)
                step = p - yaw(a) @ np.r_[x0, y0]
                shift = yaw(-phi) @ step
                shift[0] = np.clip(min(shift[0], front - gap), front - gap - 0.102, front - gap)
                step = yaw(phi) @ np.clip(shift, [-0.205, -0.51], [0.327, 0.38])
                side = abs(shift[1]) > 0.16
                g.log.append(('rail', g.steps, front, phi, level, *shift))
        step = np.clip(step, [-0.243, -0.474], [0.519, 0.32])
        if np.linalg.norm(step) > 0.045:
            yield from g.move_tool(h, p0, r0, 67, tilt=t0, waist=q0)
            if side and back and e[0] < gap + tall and phi > -0.05:
                delta = np.clip((e[0] - gap - tall) / np.cos(phi), -back, -0.046)
                yield from g.loaded(
                    (h,),
                    [delta, 0.0],
                    0.0,
                    sway=0.758,
                    step=0.092,
                    stiffness=0.951,
                    mass=0.0,
                    pause=18,
                    swing=23,
                    transfer=16,
                    height=0.034,
                    T=0.30,
                    maxturn=0.265,
                    init=22,
                    end=29,
                    ramp=18,
                )
                p[0] -= delta
                step[0] -= delta
            yield from g.loaded(
                (h,),
                step,
                a,
                sway=0.731,
                step=(stride if side else 0.092),
                stiffness=0.95,
                mass=0.0,
                pause=19,
                swing=int(slow),
                transfer=18,
                height=0.033,
                T=0.302,
                maxturn=0.255,
                init=24,
                end=32,
                ramp=19,
            )
            p = yaw(-a) @ (p - step)
            yield from touchdown_inspect_area(g, h, az, el, 0.022, 72, -0.038, extend, -0.003)
            other = in_sight(g, p, kind)
            if other is not None and np.linalg.norm(other - p) < 0.258:
                p = 0.31 * p + 0.69 * other
    p = np.r_[np.clip(p + [dx, dy + shift_y], [0.297, -0.335], [reach, 0.015]), z]
    g.stage = 'deliver'
    g.log.append(('land', g.steps, *p))
    g.last_center = p.copy()
    R = yawmat(spin) @ R
    direction = np.clip((p[1] + 0.18) * 1.08 + 0.12, -0.185, 0.33)
    yield from g.move_tool(h, np.r_[p[:2], top], R, 103, tilt=[elbow, 0.0], waist=[direction, 0.0, 0.16])
    yield from descend(g, g.move_tool, h, p, R, 89, tilt=[lean, 0.0], ease=ease)
    if down > 0 and p[2] > low:
        # Wrist may transiently lag the plan before reaching support.
        # Ramp the last few millimetres and stop at a sustained deflection.
        start = p[2]
        for i in range(4):
            yield from g.wait(5)
            actual = g.b.tools(g.pad, g.b.measure(g.ob))[0][h]
            residual = actual[2] - g.b.tools(g.pad)[0][h, 2]
            if residual > 0.006:
                break
            p[2] = max(start - down, p[2] - down * 0.25)
            yield from g.move_tool(h, p, R, 8)
        g.log.append(('seated', g.steps, start, p[2], residual))
    yield from g.wait(settle)
    g.stage = 'release'
    yield from g.move_tool(h, p + [0, 0, slide], R, int(open_t), np.zeros(7))
    yield from g.wait(25)
    g.stage = 'withdraw'
    yield from g.move_tool(h, p + [-0.012, 0.0, 0.153], R, 47)
    yield from g.move_tool(h, p + [-0.097, -0.063, 0.211], R, 37)
    g.stage = 'inspect'
    yield from g.wait(63, True)


def touchdown_settling(kind):
    setup = {
        "x0": 0.45,
        "y0": -0.199,
        "reach": 0.504,
        "gap": 0.153,
        "face": 0.119,
        "stride": 0.077,
        "lean": 0.274,
        "back": 0.157,
        "slow": 24,
        "limit": 0.279,
        "dx": 0.025,
        "shift_y": 0.028,
        "z": 0.766,
        "open_t": 49,
        "dy": 0.003,
    }
    if kind == 'block':
        setup.update(direct=0.438, ease=-0.0015, settle=38)
    return setup


# Use a fresh camera bearing when a small table is more than several strides away.
def tabletop(e, z, prior, palette):
    # Seek a compact light top with four supported sides, at the height
    # suggested by carrying examples. Avoid the nearby hand in the image.
    im = cv2.resize(e.rgb, (320, 240), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    chrom = np.ptp(im, axis=2)
    choices = []
    for cut in (135, 177, 211):
        area = ((chrom < 58) & (y > cut)).astype('uint8')
        area = cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((5, 5), 'uint8'))
        area = cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((9, 9), 'uint8'))
        contours, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            if cv2.contourArea(c) < 323:
                continue
            border = cv2.convexHull(c)[:, 0]
            v = sight_unproject(border[:, 0] * 2 + 0.5, border[:, 1] * 2 + 0.5, z, e.eye, e.r, e.pitch)[:, :2]
            mid, wh, deg = cv2.minAreaRect(v.astype('f'))
            short, long = sorted(wh)
            if short < 0.227 or long > 1.38 or short / long < 0.382 or short > 0.986:
                continue
            fill = cv2.contourArea(v.astype('f')) / (short * long)
            if fill < 0.665:
                continue
            d = np.linalg.norm(np.array(mid) - prior[:2])
            if d > 0.95 or mid[0] < 0.294:
                continue
            score = 1.4 * fill - 0.52 * d - 0.59 * (abs(short - 0.508) + abs(long - 0.68))
            if score > 0.55:
                choices.append((score, *mid, short, long))
    if choices:
        return max(choices)


def stride(g, h, goal, yaw, init=False):
    length = curve_step(goal, yaw, side=0.057)
    yield from g.loaded(
        (h,),
        goal,
        yaw,
        step=0.886 * length,
        stiffness=0.957,
        sway=0.725,
        mass=0.20 if init else 0.0,
        pause=23,
        swing=28,
        transfer=18,
        height=0.03276,
        T=0.30279,
        maxturn=0.243,
        init=26,
        end=36,
        ramp=21,
    )


def final_leg_advance(g, a, h, p, angle):
    side = balance_SIDES[h]
    # Turn the feet before the long straight walk. Retain clearance from the source.
    departure = np.r_[-0.286, 0.0]
    angle = np.clip(np.arctan2(p[1], p[0] - departure[0]), -1.756, 1.756)
    approach = angle + np.clip(0.21 * side, -0.22, 0.22)
    first = np.sign(angle) * 0.395
    yield from stride(g, h, departure, first, True)
    yield from stride(g, h, np.zeros(2), approach - first)
    ray = survey_basis(-approach) @ (p[:2] - departure)
    ahead = ray - np.r_[1.07, side * 0.124]
    ahead[1] = np.clip(ahead[1], -0.34, 0.34)
    yield from stride(g, h, ahead, 0.0)
    g.stage = 'focus'
    yield from g.wait(25, True)
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    predict = ray - ahead
    floor = np.clip(a.exit[2] - 0.079, 0.402, 0.84)
    table = tabletop(e, floor, predict, a.destination)
    if table is not None:
        g.log.append(('table', g.steps, *table))
        center = np.asarray(table[1:3])
    else:
        center = predict.copy()
        cut = lip(e, floor, predict)
        if cut is not None:
            x, yaw, cx, cy, w, score = cut
            g.log.append(('lip3', g.steps, *cut))
            if 0.287 < w < 1.124 and abs(x + 0.263 - predict[0]) < 0.423:
                center[1] = np.clip(cy, predict[1] - 0.24, predict[1] + 0.24)
                center[0] = (x + 0.276 - np.sin(yaw) * center[1]) / np.cos(yaw)
    heading = float(np.clip(np.arctan2(center[1] - 0.148 * side, center[0]), -0.62, 0.62))
    travel = center - survey_basis(heading) @ np.r_[0.523, 0.133 * side]
    if np.linalg.norm(travel) > 0.046 or abs(heading) > 0.058:
        yield from stride(g, h, travel, heading)
    else:
        travel[:] = 0.0
        heading = 0.0
    p[:2] = departure + survey_basis(approach) @ (ahead + center)
    p[2] = floor + 0.080
    g.log.append(('park', g.steps, *predict, *center, *travel, heading))
    return np.r_[departure + survey_basis(approach) @ (ahead + travel), approach + heading]


def final_leg_aisle(
    g,
    a,
    h,
    p,
    angle,
    back=0.75,
    extra=0.015,
    aim=-0.216,
    speed=1.18,
    raise_hand=0.102,
    bias=0.05,
    bend=0.0,
    clear=0.0,
    offset=0.0,
    adjust=0.0,
):
    # Clear the width of an open hinged door before moving along the aisle.
    if a.move <= 2.75:
        return (yield from final_leg_alongside(g, a, h, p, angle))
    s = balance_SIDES[h]
    back = -back
    departure = np.r_[back, 0.0]
    if raise_hand:
        tool, rot = g.b.tools(g.pad)
        yield from g.move_tool(h, tool[h] + np.r_[0.0, 0.0, raise_hand], rot[h].copy(), 52)
    yield from stride(g, h, departure, 0.0, True)
    orient = np.clip(angle + aim, 1.006, 1.64)
    if bend:
        # Leave sufficient room for both the outside hand and the tip of the leaf.
        yield from stride(g, h, np.zeros(2), bend)
        cross = np.r_[clear, 0.0]
        yield from g.loaded(
            (h,),
            cross,
            0.0,
            sway=0.736,
            step=speed * 0.105,
            stiffness=0.964,
            mass=0.0,
            pause=14,
            swing=24,
            transfer=14,
            height=0.033,
            T=0.301,
            init=18,
            end=27,
            ramp=18,
        )
        departure += survey_basis(bend) @ cross
        orient = np.clip(np.arctan2(p[1] - departure[1], p[0] - departure[0]) + offset, 0.63, 1.62)
        yield from stride(g, h, np.zeros(2), orient - bend)
    else:
        yield from stride(g, h, np.zeros(2), orient)
    ray = survey_basis(-orient) @ (p[:2] - departure)
    ahead = np.r_[max(0.0, ray[0] - 1.21), 0.0]
    ray[1] = np.clip(ray[1], -0.26, 0.26)
    ahead[0] = np.clip(ahead[0] + adjust, 0.0 if bend else 1.42, 2.55)
    if ahead[0] > 0.04:
        yield from g.loaded(
            (h,),
            ahead,
            0.0,
            sway=0.736,
            step=speed * 0.105,
            stiffness=0.964,
            mass=0.0,
            pause=14,
            swing=24,
            transfer=14,
            height=0.033,
            T=0.301,
            init=18,
            end=27,
            ramp=18,
        )
    g.stage = 'focus'
    yield from g.wait(22, True)
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    predict = ray - ahead
    base = np.clip(a.exit[2] - 0.137, 0.744, 0.875)
    face = lip(e, base, predict)
    center = predict.copy()
    if face is not None:
        x, yaw, cx, cy, w, quality = face
        g.log.append(('aisle', g.steps, *face))
        if abs(yaw) < 0.59 and x > 0.339 and abs(x + 0.26 - predict[0]) < 0.62:
            center[1] = np.clip(cy, -0.361, 0.361) if w > 0.38 else 0.5 * predict[1]
            center[0] = (x + 0.244 - np.sin(yaw) * center[1]) / np.cos(yaw)
    center[0] += bias
    goal = center - np.r_[0.465, 0.156 * s]
    goal[0] = np.clip(goal[0], -0.116, 0.993)
    goal[1] = np.clip(goal[1], -0.274, 0.274)
    if np.linalg.norm(goal) > 0.052:
        yield from stride(g, h, goal, 0.0)
    else:
        goal[:] = 0.0
    p[:2] = departure + survey_basis(orient) @ (ahead + center)
    p[2] = base + 0.168 + extra
    g.log.append(('checkpoint', g.steps, *predict, *center, *goal))
    return np.r_[departure + survey_basis(orient) @ (ahead + goal), orient]


# Clear the door laterally, then find the edge of the counter again.
def final_leg_alongside(g, a, h, p, angle, back=0.766, side=0.0, depth=0.0, hold=0.173, distance=0.0):
    start = np.r_[-back, 0.0]
    yield from stride(g, h, start, 0.0, True)
    tool, rot = g.b.tools(g.pad)
    yield from g.move_tool(h, tool[h] + np.r_[0.008, 0.0, hold], rot[h].copy(), 61)
    shift = np.r_[0.0, p[1] + 0.138 + side]
    yield from g.loaded(
        (h,),
        shift,
        sway=0.723,
        step=0.095,
        stiffness=0.972,
        pause=16,
        swing=26,
        transfer=15,
        height=0.036,
        T=0.30,
        init=19,
        end=26,
        ramp=18,
    )
    leg = np.r_[0.426 + distance, 0.0]
    yield from stride(g, h, leg, 0.0)
    g.stage = 'focus'
    yield from g.wait(22, True)
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    base = np.clip(a.exit[2] - 0.218, 0.764, 0.872)
    pred = p[:2] - (start + shift + leg) + np.r_[0.539, 0.0]
    face = lip(e, base, pred)
    center = pred.copy()
    if face is not None:
        x, yaw, cx, cy, w, quality = face
        if abs(yaw) < 0.48 and x > 0.439 and w > 0.472 and abs(x + 0.26 - pred[0]) < 0.37:
            center[1] = np.clip(cy, -0.311, 0.168) if w > 0.432 else pred[1]
            center[0] = (x + 0.245 - np.sin(yaw) * center[1]) / np.cos(yaw)
    goal = np.clip(center - np.r_[0.411, -0.152], [-0.111, -0.19], [0.802, 0.147])
    if np.linalg.norm(goal) > 0.044:
        yield from stride(g, h, goal, 0.0)
    else:
        goal[:] = 0.0
    center[0] += depth
    p[:2] = start + shift + leg + center + [0.138, 0.0]
    p[2] = base + 0.247
    g.log.append(('basin', g.steps, *pred, *center, *goal))
    return np.r_[start + shift + leg + goal, 0.0]


# Distinguish a circular coffee table from a square end table.
def disk(v, z=0.401):
    V = cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY)
    rows = []
    chrom = np.ptp(v.rgb, axis=2)
    # Rectify the boundary before testing circularity.
    edge = cv2.Canny(cv2.GaussianBlur(V, (5, 5), 0.9), 14, 44)
    y, x = np.where(edge)
    pts = sight_unproject(x, y, z, v.eye, v.r, v.pitch)[:, :2]
    pts = pts[(pts[:, 0] > 0.36) & (pts[:, 0] < 4.8) & (abs(pts[:, 1]) < 2.7)]
    if len(pts) < 41:
        return
    angles = np.linspace(0.0, 2 * np.pi, 68, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], 1)
    for thresh in (80, 106, 129, 148, 163, 177, 189, 202, 214, 227):
        white = ((V > thresh) & (chrom < 57)).astype('B')
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), 'B'))
        for c in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(c) < 378:
                continue
            p = sight_unproject(*c[:, 0].T, z, v.eye, v.r, v.pitch)[:, :2]
            if len(p) < 22 or np.ptp(p, 0).max() > 1.31:
                continue
            center = 0.5 * (np.percentile(p, 99, axis=0) + np.percentile(p, 1, axis=0))
            if center[0] < 0.48 or center[0] > 4.15 or abs(center[1]) > 2.3:
                continue
            for _ in range(3):
                offset = p - center
                dist = np.linalg.norm(offset, axis=1)
                radial = offset / np.maximum(dist[:, None], 0.01)
                center += 1.4 * np.mean(radial * np.clip(dist[:, None] - 0.402, -0.11, 0.11), axis=0)
            r = np.linalg.norm(p - center, axis=1)
            close = np.mean(abs(r - 0.402) < 0.062)
            if close < 0.53:
                continue
            border = pts - center
            good = border[np.abs(np.linalg.norm(border, axis=1) - 0.407) < 0.043]
            if len(good) < 27:
                continue
            covered = len(np.unique(np.floor(np.arctan2(good[:, 0], good[:, 1]) * 6.0))) / 38.0
            score = close + covered - 0.36 * abs(np.median(r) - 0.4) - 0.062 * center[0]
            if score > 1.06:
                rows.append((score, center))
    if rows:
        quality, center = max(rows, key=lambda x: x[0])
        return center, quality


def lounge_survey(g, h, az):
    p, R, t, w = yield from touchdown_inspect_area(g, h, az, -0.374, -0.066, 84, -0.01, 0.019, 0.028)
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    target = disk(v)
    yield from g.move_tool(h, p, R, 80, tilt=t, waist=w)
    if target:
        pt, score = target
        g.log.append(('roundtop', g.steps, *pt, score))
    return target


def lounge_coffee(g, h, U):
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    seen = yield from lounge_survey(g, h, 0.197)
    if seen is None:
        seen = yield from lounge_survey(g, h, 0.593)
    if seen is None:
        return False
    pos, _ = seen
    if pos[0] > 1.05:
        # Clear the side-table before going down the gap by the sofa.
        offset = np.r_[0.0, np.clip(pos[1] + 0.162, 0.256, 0.737)]
        yield from stride(g, h, offset, 0.0)
        pos = pos - offset
        yaw = np.clip(np.arctan2(pos[1] + 0.178, pos[0]), -0.49, 0.53)
        shift = pos - bed_turn(yaw) @ np.r_[1.194, -0.175]
        if np.linalg.norm(shift) > 0.078:
            yield from stride(g, h, shift, yaw)
            pos = bed_turn(-yaw) @ (pos - shift)
    g.stage = 'search'
    yield from g.wait(18, True)
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    here = disk(v)
    if here and np.linalg.norm(here[0] - pos) < 0.478:
        pos = here[0]
        g.log.append(('close_disk', g.steps, *pos, here[1]))
    delta = pos - [0.673, -0.183]
    if np.linalg.norm(delta) > 0.04:
        yield from stride(g, h, delta, 0.0)
        pos -= delta
    g.stage = 'deliver'
    yield from g.wait(19, True)
    g.last_center = np.r_[0.556, -0.171, 0.542]
    goal = g.last_center
    yield from g.move_tool(
        h, goal + [0.0, 0.0, 0.282], U, 109, tilt=[0.284, 0.0], waist=[0.125, 0.0, 0.144], alt=0.723
    )
    yield from g.move_tool(h, goal, U, 106, tilt=[0.541, 0.0], waist=[0.129, 0.0, 0.201], alt=0.677)
    yield from g.wait(19)
    yield from g.unclasp(h, goal, U, n=53, withdraw=(-0.026, 0.012, 0.167))
    g.stage = 'inspect'
    yield from g.wait(86, True)
    return True


# Estimate a writing plane and its ink from two head images before wiping.
def writing(cloud):
    c = cloud
    rgba = c[:, 4:7]
    black = (rgba.max(1) < 108) & (np.ptp(rgba, 1) < 37)
    x = c[
        black
        & (c[:, 3] > 2.0)
        & (c[:, 0] > 0.228)
        & (c[:, 0] < 0.954)
        & (c[:, 2] > 0.895)
        & (c[:, 2] < 1.34)
        & (abs(c[:, 1]) < 0.72),
        :3,
    ]
    if len(x) < 75:
        return
    if len(x) > 9000:
        x = x[:: 1 + len(x) // 9000]
    u, v, z = x.T
    result = None
    best = 0.0
    for a in np.linspace(-0.65, 0.65, 53):
        co = np.cos(a)
        si = np.sin(a)
        distance = u * co + v * si
        along = v * co - u * si
        ii = np.clip(np.rint(distance / 0.012).astype(int), 0, 95)
        jj = np.clip(np.rint(along / 0.016).astype(int) + 60, 0, 120)
        count = np.bincount(ii * 121 + jj, minlength=96 * 121).reshape(96, 121)
        sm = count[2:] + count[1:-1] + count[:-2]
        support = np.sqrt(sm.clip(0, 10)).sum(1)
        support[:21] = 0.0
        k = np.argmax(support) + 1
        if support[k - 1] < 15.0:
            continue
        band = abs(distance - 0.012 * k) < 0.024
        limits = np.percentile(along[band], [2, 98])
        mid = np.mean(limits)
        width = np.diff(limits)[0]
        low, high = np.percentile(z[band], [4, 96])
        height = high - low
        if not 0.087 < width < 0.787 or height > 0.259 or height < 0.028:
            continue
        merit = (
            support[k - 1] * min(1.0, height / 0.079)
            - 19 * abs(a)
            - 37 * abs(width - 0.48)
            - 55 * abs(height - 0.106)
        )
        if merit <= best:
            continue
        best = merit
        result = (
            *((balance_yawmat(a) @ np.r_[np.median(distance[band]), mid, 0.5 * (low + high)])),
            a,
            width,
            height,
            merit,
        )
    if result is not None:
        return np.asarray(result)


def watch(g, h, U):
    # Pull the tool back far enough to see the working face.
    g.stage = 'read'
    yield from g.move_tool(
        h, np.r_[0.258, balance_SIDES[h] * 0.323, 1.042], U, 63, tilt=[0.057, 0.0], waist=[0.0, 0.0, 0.0]
    )
    prior = np.r_[0.515, 0.009, 1.077]
    views = yield from g.scan(prior, 0.211, 0.058)
    cloud = stereo_points(*views, prior, extent=0.56)
    face = writing(cloud)
    if face is not None:
        g.log.append(('writing', g.steps, *face))
    else:
        g.log.append(('blank', g.steps, len(cloud)))
    return face


# Roll the eraser flat and keep the working side loaded across a full line.
def bufferpad_clean(g, h, local, U, a, mode=1):
    face = yield from watch(g, h, U)
    if face is None:
        center = np.r_[np.clip(local[0] + 0.048, 0.419, 0.535), 0.061, local[2] + 0.041]
        angle = 0.0
        width = 0.475
    else:
        center = face[:3]
        angle = face[3]
        width = np.clip(face[4], 0.403, 0.594)
    s = balance_SIDES[h]
    L = balance_yawmat(angle)
    t = L.T @ center
    far = center[0] > 0.54
    mag, turn, lean = (0.094, -0.167, 0.152) if far else (-0.07, 0.06, 0.095)
    options = [
        (-0.017, 0.041, 0.002, 0.261, 0.006, 0.011, 121, 0.01),
        (-0.022, 0.026, 0.004, 0.256, 0.024, -0.014, 135, 0.0),
        (-0.034, 0.028, 0.007, 0.263, 0.031, 0.010, 107, 0.0),
        (-0.023, 0.038, 0.015, 0.26, 0.012, -0.016, 96, 0.106),
        (-0.036, 0.033, 0.009, 0.253, 0.027, 0.023, 124, -0.08),
        (-0.017, 0.031, 0.012, 0.264, 0.021, -0.012, 162, -0.061),
        (-0.033, 0.035, -0.008, 0.241, 0.019, 0.016, 104, 0.097),
    ]
    motion = options[(mode - 1) % len(options)]
    if abs(angle) < 0.303:
        motion = (-0.012, 0.029, 0.003, 0.261, 0.001, 0.011, 121, 0.075)
    press, up, curvature, rad, lead, comp, n, spin = getattr(g, 'ink_options', motion)
    Q = L @ servo_exp(np.r_[0.0, 0.0, turn + spin]) @ servo_exp(np.r_[0.0, -np.pi * 0.5 + mag, 0.0]) @ U
    radius = np.clip(rad + 0.295 * (width - 0.481), rad - 0.018, rad + 0.02)

    def pose(y):
        return np.r_[np.clip(((center + L[:, 1] * y)[1] - s * 0.134) * 1.33 + 0.098, -0.55, 0.72), 0.0, 0.078]

    def point(y, lift, dx):
        return L @ (t + np.r_[press + dx, y, up + lift])

    g.stage = 'point'
    start = lead - radius
    end = lead + radius
    yield from g.move_tool(h, point(start, 0.0, -0.12), Q, 92, tilt=[lean, 0.0], waist=pose(start))
    g.stage = 'contact'
    yield from g.move_tool(h, point(start, 0.0, 0.0), Q, 63, tilt=[lean, 0.0], waist=pose(start))
    yield from g.wait(12)
    g.stage = 'sweep'
    yield from g.move_tool(h, point(end, curvature, comp), Q, n, tilt=[lean, 0.0], waist=pose(end))
    yield from g.wait(8)
    # When a pad twists, the lower edge lifts on a long outward sweep.
    # Trace a return path with a slight downstroke under the far letters.
    repeat = getattr(
        g, 'return_motion', (-0.066, 0.025, -0.062, -0.021, 0.018, 0.0, 174) if abs(angle) < 0.303 else None
    )
    if repeat is not None:
        low, high, depth, ease, lateral, back, duration = repeat
        g.stage = 'reverse'
        rate = int(duration)
        u = end + lateral
        yield from g.move_tool(h, point(u, low, comp + ease), Q, 48, tilt=[lean, 0.0], waist=pose(u))
        yield from g.move_tool(h, point(start, high, depth), Q, rate, tilt=[lean, 0.0], waist=pose(start))
        yield from g.wait(12)
        if back:
            g.stage = 'finish_line'
            yield from g.move_tool(h, point(start, back, depth), Q, 37, tilt=[lean, 0.0], waist=pose(start))
            yield from g.move_tool(
                h, point(end, low * 0.31, comp + ease * 0.5), Q, rate, tilt=[lean, 0.0], waist=pose(end)
            )
            yield from g.wait(12)
        else:
            end = start
    g.stage = 'withdraw'
    yield from g.move_tool(h, point(end, 0.008, -0.104), Q, 72, tilt=[0.043, 0.0])
    yield from g.wait(75)


# Edges of worktops and sink rims under a tilted view.
def bars(v, z):
    im, s = bed_plane(v, z)
    valid = np.max(im, 2) > 2
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(gray[valid], [7.0, 94.0]) if valid.any() else (0.0, 255.0)
    blur = cv2.GaussianBlur(gray, (5, 5), 0.97)
    edge = cv2.Canny(blur, max(9.0, 0.135 * (hi - lo)), max(19.0, 0.274 * (hi - lo)))
    # Camera boundaries are never receiving surfaces.
    edge[~cv2.erode(valid.astype('B'), np.ones((8, 8), 'B')).astype(bool)] = 0
    seg = cv2.HoughLinesP(edge, 1.0, np.pi / 360, 46, minLineLength=62, maxLineGap=11)
    if seg is None:
        return []
    out = []
    for row in seg[:, 0]:
        a, b = uv2xy(row.reshape(2, 2), s)
        d = b - a
        theta = np.arctan2(-d[0], d[1])
        theta = (theta + np.pi / 2) % np.pi - np.pi / 2
        phi = (theta + np.pi / 4) % (np.pi / 2) - np.pi / 4
        cross = abs(theta - phi) > 0.79
        p = (a + b) * 0.5
        out.append((float(np.linalg.norm(d)), int(cross), float(phi), p))
    return sorted(out, key=lambda e: -e[0])


def dominant(families):
    if not families:
        return
    a = np.array([r[2] for r in families])
    w = np.array([r[0] ** 1.49 * (1.0 - 0.24 * r[1]) for r in families])
    score = np.exp(-0.5 * ((a[:, None] - a[None, :]) / 0.036) ** 2) @ w
    p = a[np.argmax(score)]
    pick = np.abs(a - p) < 0.076
    return np.average(a[pick], weights=w[pick])


def groups(v, z):
    lines = bars(v, z)
    phi = dominant(lines)
    if phi is None:
        return
    levels = [[], []]
    for l, c, a, p in lines:
        if abs(a - phi) > 0.09:
            continue
        x, y = bed_turn(-phi) @ p
        if c:
            x, y = y, x
        entry = next((g for g in levels[c] if abs(g[0] - x) < 0.014), None)
        if entry:
            entry[1] = min(y - l / 2, entry[1])
            entry[2] = max(y + l / 2, entry[2])
        else:
            levels[c].append([x, y - l / 2, y + l / 2])
    return phi, *[np.asarray(sorted(ls), float).reshape(-1, 3) for ls in levels]


def drain(v):
    pack = groups(v, 0.949)
    if not pack:
        return
    phi, hor, vert = pack
    rows = [(x, l, r) for x, l, r in hor if r - l > 0.235 and 0.105 < x < 1.1]
    if not rows:
        return
    candidates = []
    for x, lo, hi in rows:
        if not 0.185 < x < 0.55:
            continue
        for y, ll, rr in rows:
            if not 0.325 < y - x < 0.602:
                continue
            q = min(hi - lo, 0.55) + 0.82 * min(rr - ll, 0.58) - 2.65 * abs(y - x - 0.473)
            near = [i for i, l, r in rows if 0.037 < x - i < 0.102]
            if near:
                q += 0.243
            u = (x + y) * 0.5
            side = []
            for s, a, b in vert:
                if b - a < 0.119 or a > y - 0.16 or b < x + 0.11:
                    continue
                if -0.072 < s < 0.38:
                    side.append((b - a - 1.33 * abs(s - max(hi, rr)), s - 0.336))
                elif -0.842 < s < -0.29 and min(lo, ll) < s + 0.09:
                    side.append((b - a - 0.146, s + 0.34))
            mid = max(side)[1] if side else min(0.0, max(hi, rr) - 0.302)
            q += 0.20 if side else 0.0
            candidates.append((q, u, np.clip(mid, -0.373, 0.09), x))
    if not candidates:
        return
    q, x, y, r = max(candidates)
    if q < 0.544:
        return
    return bed_turn(phi) @ np.r_[x, y], phi, r, q


def table(v, z):
    find_lip = bed_find_lip
    im, s = bed_plane(v, z)
    r, g, b = [a.astype('f') for a in cv2.split(im)]
    oak = (r > 37) & (r > g * 1.043) & (g > b * 1.046) & (b > r * 0.418) & (g > 0.612 * r)
    oak = cv2.morphologyEx(oak.astype('B'), cv2.MORPH_OPEN, np.ones((7, 7), 'B'))
    oak = cv2.morphologyEx(oak, cv2.MORPH_CLOSE, np.ones((14, 14), 'B'))
    c = cv2.findContours(oak, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not c:
        return
    e = max(c, key=cv2.contourArea)
    if cv2.contourArea(e) < s * s * 0.13:
        return
    mask = cv2.drawContours(np.zeros_like(oak), [e], -1, 1, -1)
    f = find_lip(mask, s)
    if f is None:
        return
    x, phi, q = f
    if x < 0.10 or x > 0.68 or abs(phi) > 0.655:
        return
    y = (uv2xy(e[:, 0], s) @ bed_turn(phi))[:, 1]
    return x, phi, q, np.percentile(y, 97)


# Unloading a vertical hold with joint and gravity feedback.
def yielding_descend(g, move, h, p, R, n, *args, gap=0.0022, ease=0.0033, gain=1.0, **kwargs):
    # The tool will usually move slightly ahead of its target on the way down.
    # Stop commanding compression as soon as it lags against a support.
    m = g.b
    old = None
    for k, cmd in enumerate(move(h, p, R, n, *args, **kwargs)):
        yield cmd
        actual = m.tools(g.pad, m.measure(g.ob))[0][h]
        plan = m.tools(g.pad)[0][h]
        z = actual[2]
        if (
            old is not None
            and k > n * 0.36
            and z < p[2] + 0.187
            and z - plan[2] > gap
            and z - old > -0.0019
            and abs(z - old) < 0.009
        ):
            measured = actual.copy()
            g.log.append(('support', g.steps, *p, *measured, k, z - plan[2]))
            p[2] = z + ease
            p[:2] += np.clip(measured[:2] - p[:2], -0.036, 0.036) * gain
            yield from move(h, p, R, 9)
            return
        old = z


# Set down a wide dish or a long-handled tool on a visible surface.
def tableware_estimate(g, h, kind, pre):
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    phi = 0.0
    if kind == 'sink':
        e = drain(v)
        if e is None:
            return np.r_[0.561, -0.167], 0.0
        p, phi, r, q = e
        g.log.append(('basin', g.steps, *p, phi, r, q))
        return p, phi
    if kind == 'wood':
        e = table(v, 0.756)
        if e is None:
            return np.r_[0.52, -0.216], 0.0
        x, phi, q, left = e
        g.log.append(('grain', g.steps, x, phi, q, left))
        # Leave enough clearance along the full handle and near table edge.
        return bed_turn(phi) @ np.r_[x + 0.205, min(-0.179, left - 0.385)], phi
    if kind == 'moss':
        e = touchdown_region(v, 0.89, kind)
        if e is None:
            return np.r_[0.528, -0.142], 0.0
        g.log.append(('woven', g.steps, *e[1], e[2], e[3], e[4]))
        g.rim_span = e[3], e[4]
        # The projected silhouette includes the near wall below the lip.
        # Pull the centre toward the far rim by a fraction of the visible depth.
        x, y = e[1]
        bias = getattr(g, 'moss_motion', (0.107, 0.202, 0.081, -0.049, 0.045))
        g.weave = bias
        return np.r_[x + min(bias[2], bias[0] * x), y + np.clip(y * bias[1], bias[3], bias[4])], 0.0
    return pre[:2].copy(), phi


def tableware_finish(
    g,
    h,
    pre,
    R,
    serve,
    spin=0.0,
    dx=0.0,
    dy=0.0,
    z=0.0,
    xmax=0.55,
    top=0.0,
    lean=0.0,
    bend=0.02,
    el=-0.12,
    az=-0.264,
    extend=0.095,
    slack=0.02,
    wrist=0.0,
    angle=0.165,
    high=0.0,
    actual=0.0,
    add=False,
    thick=0.228,
    open_t=43,
):
    if serve == 'auto':
        on_rim = dish_on_rim
        axis_style = spans_axis_style
        shape = detail_shape
        serve = (
            'sink'
            if on_rim(g.d, h)
            else 'wood'
            if axis_style(g.d, h) == 2
            else 'moss'
            if g.d.target[2] > 0.69 and g.d.hand[h, 2, 1] < -0.7
            else 'small'
        )
    base = dict(
        sink=(1.062, 1.181, 0.067),
        wood=(0.812, 1.063, 0.215),
        moss=(0.941, 1.11, 0.145),
        small=(0.617, 0.95, 0.436),
    )
    level, peak, tilt = base[serve]
    plan = landedge_plan
    initial = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    p0, r0, t0, q0 = yield from touchdown_inspect_area(g, h, az, el, bend, 74, -0.056, extend, 0.009)
    guess = plan([initial, stereo_expose(g.b, g.ob, g.image, g.d.pitch)], serve)
    if guess is not None:
        p, phi, confidence = guess
        g.log.append(('intersect', g.steps, serve, *p, phi, confidence))
        aligned = bed_turn(-phi) @ p
        if serve == 'wood':
            shift = np.clip(aligned - [0.49, -0.152], [-0.123, -0.491], [0.227, 0.49])
        else:
            shift = np.clip(aligned - [0.574, -0.146], [-0.05, -0.22], [0.181, 0.214])
        delta = bed_turn(phi) @ shift
        t = np.clip(phi, -0.31, 0.31)
        if np.linalg.norm(shift) > 0.054 or abs(t) > 0.136:
            target = p0.copy()
            if serve == 'sink':
                target[2] = max(target[2], 1.188)
            yield from g.move_tool(h, target, r0, 82, tilt=t0, waist=q0)
            yield from g.loaded(
                (h,),
                delta,
                t,
                sway=0.729,
                step=0.075,
                stiffness=0.96,
                mass=0.0,
                pause=25,
                swing=29,
                transfer=20,
                height=0.033,
                T=0.302,
                maxturn=0.22,
                init=28,
                end=33,
                ramp=21,
            )
            p = bed_turn(-t) @ (p - delta)
            phi -= t
            yield from g.wait(19, True)
            initial = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
            yield from touchdown_inspect_area(g, h, az, el, bend, 71, -0.052, extend, 0.01)
            update = plan([initial, stereo_expose(g.b, g.ob, g.image, g.d.pitch)], serve)
            if update is not None:
                pos, updated, score = update
                g.log.append(('verified', g.steps, serve, *pos, updated, score))
                if np.linalg.norm(pos - p) < 0.118:
                    p = 0.36 * p + 0.64 * pos
                    phi = updated
    else:
        p, phi = tableware_estimate(g, h, serve, pre)
    if serve == 'moss' and p[1] > 0.038 and getattr(g, 'rim_span', (1.0, 1.0))[1] < 0.388:
        # A desk mat and cup have a similar hue. A short strip on that
        # side is ambiguous, so expose the wall-side edge before stepping.
        yaw, roll, side, reach, skip = getattr(g, 'again_motion', (-0.76, -0.103, 0.118, 0.09, -0.44))
        yield from touchdown_inspect_area(g, h, yaw, roll, bend, 67, -0.014, side, 0.048)
        other, phi = tableware_estimate(g, h, serve, pre)
        g.log.append(('wide_view', g.steps, *other, *pre))
        g.beyond_desk = True
        if other[1] < -0.31 and g.rim_span[1] > 0.385:
            p = other.copy()
        else:
            p = np.array([0.44 + reach, skip - 0.178])
        p[1] = min(p[1], skip - 0.13)
    if serve == 'moss' and (p[1] < -0.284 or p[1] > 0.038):
        delta = np.r_[np.clip(p[0] - 0.44, -0.082, 0.137), np.clip(p[1] + 0.177, -0.451, 0.307)]
        yield from g.move_tool(h, p0, r0, 68, tilt=t0, waist=q0)
        yield from g.loaded(
            (h,),
            delta,
            0.0,
            sway=0.73,
            step=0.083,
            stiffness=0.96,
            mass=0.0,
            pause=22,
            swing=27,
            transfer=19,
            height=0.034,
            T=0.302,
            maxturn=0.245,
            init=29,
            end=31,
            ramp=19,
        )
        p = p - delta
        yield from touchdown_inspect_area(g, h, az, el, bend, 71, -0.05, extend, 0.012)
        seen, t = tableware_estimate(g, h, serve, pre)
        if np.linalg.norm(seen - p) < 0.27:
            p = 0.045 * p + 0.955 * seen
        elif (
            hasattr(g, 'rim_span')
            and min(g.rim_span) > 0.321
            and 0.31 < seen[0] < 0.66
            and -0.32 < seen[1] < 0.02
        ):
            # Two long visible sides after a lateral shift are more reliable
            # than a distant patch of similar hue in the preceding frame.
            g.log.append(('rim_reset', g.steps, *p, *seen))
            p = seen
            g.beyond_desk = True
    if guess is None and add and p[0] > xmax + slack:
        delta = (
            bed_turn(phi)
            @ np.r_[
                np.clip((bed_turn(-phi) @ p)[0] - xmax + 0.018, -0.03, thick),
                np.clip((bed_turn(-phi) @ p)[1] + 0.164, -0.16, 0.16),
            ]
        )
        dtheta = np.clip(phi, -0.285, 0.285)
        if np.linalg.norm(delta) > 0.061:
            yield from g.move_tool(h, p0, r0, 71, tilt=t0, waist=q0)
            yield from g.loaded(
                (h,),
                delta,
                dtheta,
                sway=0.725,
                step=0.087,
                stiffness=0.95,
                mass=0.0,
                pause=21,
                swing=26,
                transfer=18,
                height=0.032,
                T=0.302,
                maxturn=0.245,
                init=24,
                end=31,
                ramp=19,
            )
            p = bed_turn(-dtheta) @ (p - delta)
            phi -= dtheta
            yield from touchdown_inspect_area(g, h, az, el, bend, 72, -0.053, extend, 0.006)
            seen, t = tableware_estimate(g, h, serve, pre)
            if np.linalg.norm(seen - p) < 0.184:
                p = 0.22 * p + 0.78 * seen
                phi = t
    if serve == 'moss' and hasattr(g, 'weave'):
        dx += 0.011
        dy -= 0.015
        xmax += 0.024
    g.stage = 'deliver'
    p = np.r_[np.clip(p + bed_turn(phi) @ np.r_[dx, dy], [0.301, -0.33], [xmax, 0.03]), level + z]
    g.last_center = p.copy()
    g.log.append(('aim_drop', g.steps, *p, phi))
    direction = np.clip(wrist + (p[1] + 0.164) * 1.02 + 0.14, -0.385, 0.372)
    Q = balance_yawmat(spin + np.clip(phi, -0.43, 0.43) * actual) @ R
    if serve == 'moss' and getattr(g, 'beyond_desk', False):
        # A roll may rotate free if the wrist goes back to its unloaded
        # orientation directly from the second, wide torso view. Keep
        # the measured grip and let the hand settle above the aperture.
        a, b, c, yaw, lean2, pitch, speed, open_by = getattr(
            g, 'feed_motion', (0.014, 0.076, 1.048, -0.147, 0.11, 0.092, 136, 65)
        )
        Q = balance_yawmat(yaw) @ r0
        p[:] += np.r_[a, b, c - p[2]]
        g.log.append(('over_mouth', g.steps, *p))
        yield from g.move_tool(h, p, Q, int(speed), tilt=[lean2, 0.0], waist=[-0.147, 0.0, pitch])
        yield from g.wait(28)
        g.stage = 'release'
        yield from g.move_tool(h, p, Q, int(open_by), np.zeros(7))
        yield from g.wait(29)
        g.stage = 'withdraw'
        yield from g.move_tool(h, p + [-0.123, -0.035, 0.079], Q, 82)
        yield from g.wait(97, True)
        return
    yield from g.move_tool(
        h, np.r_[p[:2], peak + top], Q, 118, tilt=[0.115, 0.0], waist=[direction, 0.0, angle]
    )
    yield from yielding_descend(g, g.move_tool, h, p, Q, 106, tilt=[tilt + lean, 0.0])
    yield from g.wait(19)
    g.stage = 'release'
    yield from g.move_tool(h, p, Q, int(open_t), np.zeros(7))
    yield from g.wait(22)
    g.stage = 'withdraw'
    yield from g.move_tool(h, p + [-0.028, -0.017, 0.14 + high], Q, 56)
    yield from g.move_tool(h, p + [-0.124, -0.065, 0.184 + high], Q, 40)
    g.stage = 'inspect'
    yield from g.wait(67, True)


def tableware_scheme(g, h):
    on_rim = dish_on_rim
    axis_style = spans_axis_style
    if on_rim(g.d, h):
        return dict(serve='sink', dx=-0.042, z=0.011, xmax=0.572, add=True, lean=0.046)
    if axis_style(g.d, h) == 2:
        return dict(serve='wood', spin=-0.31, actual=0.83, dy=-0.04)
    if getattr(g, 'roll_to_basket', False):
        return dict(serve='moss', add=True, z=-0.048, xmax=0.525)


# Steer a held package into the clear part of a small container or above a flat surface.
def setdown_opening(g):
    region = touchdown_region
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    detection = region(v, 0.788, 'gold')
    prior = np.r_[0.459, 0.012]
    if detection is None:
        return prior
    confidence, p, r, short, long, fill, crop = detection
    if long < 0.224 or abs(p[1]) > 0.429 or confidence < 0.84:
        return prior
    p = p.copy()
    p[0] += 0.28 * max(0.0, 0.524 - long)
    off = (p - prior).clip([-0.127, -0.198], [0.193, 0.198])
    off *= min(1.0, r / 0.092) * np.r_[0.77, 0.966]
    g.log.append(('opening', g.steps, *p, r, short, long, *off))
    return prior + off


def setdown_slot(g, x):
    dx, dy, z, roll, tilt, spin, up, far, aside, w, step_y, yaw, lean, lift, extra, pressure, fade, out = x
    a = setdown_opening(g)
    hands = (0, 1)
    p, q = g.b.tools(g.pad)
    p = p.copy()
    q = q.copy()
    c = p.mean(0)
    u = np.clip(a + [dx, dy], [0.29, -0.218], [0.553, 0.218])
    high = np.r_[u + [far, aside], max(c[2] + up, 1.09)]
    last = np.r_[u, z]
    start = c + [0.02, step_y, lift]
    press = g.force.copy()
    press[:, 1] -= balance_SIDES * pressure
    spacing = (p[0] - p[1]) * 0.5
    spacing[1] = np.clip(spacing[1] + w, 0.022, 0.079)

    def reach(center, M, gap, n, f, tilt, twist):
        pos = center + balance_SIDES[:, None] * (M @ (spacing + np.r_[0.0, gap, 0.0]))
        return g.reach(pos, M @ q, n, hands, tilt=[tilt, 0.0], waist=[twist, 0.0, tilt], force=f)

    g.stage = 'deliver'
    yield from reach(start, np.eye(3), 0.0, 52, press, 0.073, yaw * 0.45)
    M = servo_exp(np.r_[roll, tilt, spin])
    yield from reach(high, M, 0.0, 79, press, lean, yaw)
    yield from reach(last, M, 0.0, 68, press, lean, yaw)
    yield from g.wait(12)
    g.stage = 'release'
    yield from reach(
        last + [extra, 0.0, out], M, 0.112, int(np.clip(42 + fade, 14, 83)), np.zeros_like(press), lean, yaw
    )
    g.stage = 'withdraw'
    yield from reach(last + [extra - 0.115, 0.0, out + 0.092], M, 0.144, 76, np.zeros_like(press), 0.08, 0.0)
    g.stage = 'inspect'
    yield from g.wait(79)


setdown_REACH = (
    -0.028115,
    0.068438,
    1.073925,
    -0.218062,
    -0.283456,
    0.338114,
    0.055622,
    0.005718,
    0.057099,
    -0.008742,
    0.042038,
    0.075057,
    0.169539,
    0.028915,
    -0.002617,
    -4.860539,
    -10.690823,
    -0.016638,
)


# Place tall loads on a shelf by feeling for the surface in the last few centimetres.
def bottle_upright(
    g,
    h,
    U,
    local,
    span=0.56,
    level=0.949,
    pitch=-0.135,
    roll=0.0,
    turn=0.19,
    lean=0.166,
    inset=-0.156,
    contact=0.0015,
    ease=0.0,
    pull=0.0,
    open_thumb=-0.06,
    leave=0.0,
):
    s = balance_SIDES[h]
    span, level, pitch, roll, turn, lean, inset, pull, leave = getattr(
        g, 'stand_motion', (0.514, 0.883, -0.082, 0.024, 0.036, 0.151, -0.149, 0.008, 0.048)
    )
    R = Rotation.from_euler('ZYX', [turn * (-s), pitch, roll * (-s)]).as_matrix()
    # Change the angle while the article is clear of both shelf faces.
    g.stage = 'straighten'
    front = np.r_[0.289, s * 0.195, level]
    waist = np.r_[-0.119 * s, 0.0, 0.179]
    yield from g.move_tool(h, front, R, 104, tilt=[0.093, 0.0], waist=waist)
    g.stage = 'deliver'
    top = np.r_[span, -s * inset, level]
    yield from g.move_tool(h, top, R, 102, tilt=[lean, 0.0], waist=waist)
    yield from g.wait(8)
    g.stage = 'test'
    p = top.copy()
    p[2] = np.clip(local[2] - 0.046, level - 0.213, level - 0.078)
    p[0] += pull
    yield from yielding_descend(
        g, g.move_tool, h, p, R, 101, gap=contact, ease=ease, gain=0.36, tilt=[lean + 0.042, 0.0]
    )
    yield from g.wait(13)
    g.stage = 'release'
    opening = np.array([0.0, open_thumb, 0.0, 0.0, 0.0, 0.0, 0.0]) * (-s)
    yield from g.move_tool(h, p, R, 46, grip=opening)
    yield from g.wait(17)
    back = p.copy()
    back[1] += s * 0.048
    back[2] += 0.067
    back[0] -= leave
    yield from g.move_tool(h, back, R, 35)
    yield from g.move_tool(h, back + [-0.214, s * 0.024, 0.0], R, 63, tilt=[0.083, 0.0])
    g.stage = 'inspect'
    yield from g.wait(69)


# Keep a suspended basket clear of obstacles during a sideways walk.
def leg(g, h, delta, yaw=0.0, mass=0.0, speed=0.875):
    length = curve_step(delta, yaw, side=0.075)
    yield from g.loaded(
        (h,),
        delta,
        yaw,
        sway=0.747,
        step=speed * length,
        stiffness=0.948,
        mass=mass,
        pause=23,
        swing=28,
        transfer=18,
        height=0.03276,
        T=0.30279,
        maxturn=0.246,
        init=26,
        end=36,
        ramp=21,
    )


def walkround_cross(
    g,
    a,
    h,
    final,
    goal,
    angle,
    clear=0.635,
    edge=0.229,
    reach=0.548,
    side=0.177,
    entry=-0.119,
    high=0.024,
    speed=0.875,
):
    s = balance_SIDES[h]
    angle = float(np.clip(angle, -1.04, 1.04))
    T = balance_yawmat(angle)[:2, :2]
    ends = T.T @ final[:2]
    front = ends[0] - 0.226
    end = ends[1] - s * side + entry
    # Change legs on the free side. The long edge can be quite near the feet.
    long = abs(end) > 1.30
    if long:
        # Approach the nearest free part of the counter. Long loaded
        # sidesteps drift away from the edge with the pelvis sway.
        end = np.sign(end) * np.clip(abs(end) - 0.49, 1.0, 1.20)
        clear = min(clear, 0.435)
    aisle = np.clip(front - clear, -1.085, -0.224)
    # Lift the basket's lower edge above the counter before turning in.
    if hasattr(g, 'transit_motion') or (long and abs(angle) > 0.31):
        altitude, dx, dy, early, adjust, take, slide, pace, progress = getattr(
            g, 'transit_motion', (1.473, 0.0, -0.047, 0.62, -0.14, 0.102, 0.0, 0.877, 1.52)
        )
        goal, r = g.b.tools(g.pad)
        target = goal[h].copy() + np.r_[dx, dy, 0.0]
        target[2] = altitude
        yield from g.move_tool(h, target, r[h].copy(), 69, tilt=[0.014, 0.0])
        yield from g.wait(16)
        delta = aisle + adjust
        first = angle * early
        yield from leg(g, h, [delta, slide], first, 0.225, pace)
        along = np.r_[aisle + adjust + take, end * progress]
        remain = T @ along - np.r_[delta, slide]
        other = balance_yawmat(-first)[:2, :2] @ remain
        yield from leg(g, h, other, angle - first, 0.0, pace)
        g.stage = 'focus'
        yield from g.wait(24, True)
        return front - along[0], float(np.clip(final[2] - g.d.target[2] - 0.014, 0.71, 0.957))
    if high:
        p, r = g.b.tools(g.pad)
        yield from g.move_tool(h, p[h] + np.r_[0.0, 0.0, high], r[h].copy(), 38)
    yield from leg(g, h, [aisle, 0.0], angle, 0.225, speed)
    position = T.T @ np.r_[aisle, 0.0]
    delta = np.r_[aisle - position[0], end - position[1]]
    if long:
        distance = abs(delta[1])
        delta[0] += np.clip(distance * 0.19, 0.091, 0.222)
        yield from leg(g, h, delta, 0.0, 0.0, speed * 0.96)
    elif np.linalg.norm(delta) > 1.16:
        yield from leg(g, h, 0.46 * delta, 0.0, 0.0, speed * 0.92)
        yield from leg(g, h, 0.47 * delta, 0.0, 0.0, speed * 0.85)
    else:
        yield from leg(g, h, delta, 0.0, 0.0, speed)
    g.stage = 'focus'
    yield from g.wait(24, True)
    expect = front - aisle
    plane = float(np.clip(final[2] - g.d.target[2] - 0.014, 0.71, 0.957))
    return expect, plane


# From the visible break between a light countertop and its darker front.
def surface(e, z, prior=0.8):
    gray = cv2.cvtColor(e.rgb, cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return
    u = lines[:, 0].reshape(-1, 2, 2)
    u = u[np.linalg.norm(u[:, 0] - u[:, 1], axis=1) > 56.0]
    if not len(u):
        return
    p = sight_unproject(u[..., 0], u[..., 1], z, e.eye, e.r, e.pitch)
    delta = p[:, 1, :2] - p[:, 0, :2]
    length = np.linalg.norm(delta, axis=1)
    normal = delta[:, ::-1] * np.r_[1.0, -1.0] / np.maximum(0.001, length)[:, None]
    normal *= np.sign(normal[:, 0])[:, None]
    mid = p.mean(1)
    x = (mid[:, :2] * normal).sum(1)
    keep = (length > 0.196) & (normal[:, 0] > 0.74) & (abs(x - prior) < 0.63) & (x > 0.129) & (x < 1.635)
    rows = []
    for i in np.flatnonzero(keep):
        a, b = u[i]
        d = b - a
        perp = np.r_[d[1], -d[0]] / np.linalg.norm(d)
        perp *= np.sign(perp[1])
        xy = a + d * np.linspace(0.08, 0.92, 28)[:, None]

        def gather(v):
            x, y = np.rint(xy + v * perp).astype(int).T
            return e.rgb[y.clip(0, 479), x.clip(0, 639)].astype('f')

        f = gather(-6.0)
        cb = gather(6.0)
        level = f.mean(1)
        hue = np.ptp(f, axis=1)
        top = (level > 43) & (hue < level * 0.28 + 6.0) & (f[:, 2] > 0.75 * f[:, 0])
        contrast = level - cb.mean(1)
        strong = top & (contrast > 12.0)
        if strong.mean() < 0.51:
            continue
        score = (
            0.41 * (strong.mean() + top.mean())
            + 0.58 * min(1.0, length[i] / 0.68)
            + 0.29 * normal[i, 0]
            - 0.45 * abs(x[i] - prior)
            + 0.12 * np.clip(np.median(contrast) / 50.0, 0.0, 1.0)
        )
        rows.append((float(score), x[i], np.arctan2(normal[i, 1], normal[i, 0]), *mid[i, :2], length[i]))
    if rows:
        return max(rows)


CONFIG = (
    0.242,
    0.547,
    0.19,
    1.374,
    0.256,
    0.286,
    0.082,
    0.75,
    0.927,
    0.043,
    0.071,
    0.0,
    0.0,
    0.064,
    0.143,
    0.031,
)


def cashier_approach(g, h, info, hint, plane, U, params=CONFIG, preview=False):
    (
        gap,
        reach,
        side,
        lift,
        inset,
        offset,
        stride,
        sway,
        stiff,
        tilt,
        lean,
        spin,
        roll,
        loose,
        pull,
        veer,
    ) = params
    s = balance_SIDES[h]
    if info is None:
        d = hint + 0.198
        ang = 0.0
    else:
        q, d, ang, mx, my, span = info
        g.log.append(('counter', g.steps, *info, hint))
        if abs(ang) > 0.525:
            ang = 0.0
    T = balance_yawmat(ang)
    x, r = g.b.tools(g.pad)
    R = r[h].copy()
    q = x[h].copy()
    # Keep suspended load close until the bottom has cleared the lip.
    g.stage = 'clearance'
    q[2] = max(q[2], lift + plane - 0.86)
    q[0] = inset
    q[1] = s * offset
    yield from g.move_tool(h, q, R, 61, tilt=[tilt, 0.0], waist=[-s * 0.124, 0.0, 0.022])
    yield from g.wait(19)
    step = T[:2, :2] @ np.r_[np.clip(d - gap, -0.18, 1.02), veer]
    yield from g.loaded(
        (h,),
        step,
        ang,
        sway=sway,
        step=stride,
        stiffness=stiff,
        mass=0.0,
        pause=28,
        swing=28,
        transfer=18,
        height=0.033,
        T=0.303,
        maxturn=0.23,
        init=26,
        end=36,
        ramp=21,
    )
    g.stage = 'deliver'
    B = servo_exp(np.array([roll, 0.0, spin])) @ R
    hand = np.r_[reach, side * s, q[2]]
    yield from g.move_tool(h, hand, B, 94, tilt=[lean, 0.0], waist=[-0.117 * s, 0.0, -0.036])
    low = hand.copy()
    low[2] = plane + g.d.target[2] + 0.003
    g.last_center = low
    if preview:
        yield from g.move_tool(h, low, B, 84, tilt=[lean + 0.014, 0.0])
    else:
        descend = yielding_descend
        yield from descend(g, g.move_tool, h, low, B, 84, tilt=[lean + 0.014, 0.0], ease=0.0013)
    yield from g.wait(37)
    g.stage = 'release'
    yield from g.move_tool(h, low + np.r_[0.0, 0.0, loose * 0.15], B, 53, np.zeros(7))
    yield from g.wait(23)
    g.stage = 'withdraw'
    yield from g.move_tool(h, low + np.r_[-0.03, s * 0.03, loose], B, 46)
    yield from g.move_tool(h, low + np.r_[-pull, s * 0.046, loose], B, 53)
    g.stage = 'inspect'
    yield from g.wait(85)


AIM = (
    0.158,
    0.527,
    0.245,
    1.489,
    0.315,
    0.291,
    0.087,
    0.759,
    0.949,
    -0.021,
    0.155,
    -0.36,
    0.09,
    0.117,
    0.16,
    0.012,
)


def cashier_see(g, h, U, angle, hint):
    expect, plane = hint
    info = surface(stereo_expose(g.b, g.ob, g.image, g.d.pitch), plane, expect)
    # With a short run-up the basket can still be swinging, so lift
    # higher and move the trailing corner clear of the counter first.
    short = (
        0.127,
        0.556,
        0.245,
        1.569,
        0.357,
        0.329,
        0.087,
        0.759,
        0.949,
        -0.021,
        0.155,
        -0.285,
        -0.087,
        0.117,
        0.16,
        -0.094,
    )
    motion = short if info is not None and info[1] < 0.716 else AIM
    yield from cashier_approach(g, h, info, expect, plane, U, getattr(g, 'sling_motion', motion))
    g.last_heading = angle


# Slow hand opening at a basin, using the exit posture as a prior.
def orchard_lower(g, h, pre, x, guard=True):
    (
        forward,
        across,
        level,
        rx,
        ry,
        rz,
        height,
        bend,
        twist,
        lean,
        dt,
        release,
        sag,
        dx,
        dy,
        turn,
        thumb,
        distance,
    ) = x
    position, axes = g.b.tools(g.pad)
    old = axes[h].copy()
    R = servo_exp(np.r_[rx, ry, rz]) @ old
    p = np.r_[np.clip(pre[0] + forward, 0.402, 0.576), np.clip(0.76 * pre[1] + across, -0.344, 0.0), level]
    g.stage = 'deliver'
    yield from g.move_tool(h, p + [0.0, 0.0, height], R, 86, tilt=[0.098, 0.0], waist=[twist, 0.0, bend])
    if guard:
        descend = yielding_descend
        yield from descend(g, g.move_tool, h, p, R, int(dt), gap=0.0046, ease=0.0021, tilt=[lean, 0.0])
    else:
        yield from g.move_tool(h, p, R, int(dt), tilt=[lean, 0.0])
    yield from g.wait(23)
    g.stage = 'release'
    free = g.b.q[servo_HAND[h]].copy()
    free[:3] *= thumb
    free[3:5] *= 0.32
    free[5:] *= 0.24
    goal = p + [dx, dy, sag]
    yield from g.move_tool(h, goal, servo_exp(np.r_[0.0, turn, 0.0]) @ R, int(release), free)
    yield from g.move_tool(h, goal + [0.0, 0.0, 0.033], R, 45, np.zeros(7))
    g.stage = 'withdraw'
    yield from g.move_tool(h, goal + [distance, 0.0, 0.187], R, 76, np.zeros(7), tilt=(0.061, 0.0))
    g.stage = 'inspect'
    yield from g.wait(127)


orchard_CUSHION = (
    -0.078443,
    -0.10956,
    0.933812,
    0.235412,
    0.491951,
    0.346324,
    0.16338,
    0.218202,
    -0.008273,
    0.090991,
    98.428488,
    71.984833,
    -0.01288,
    0.001435,
    0.011247,
    -0.167638,
    0.077594,
    -0.086718,
)


# Place a slender drink after clearing the door and approaching a different support.
countertop_BASE = (0.0, 0.0, 0.018, 0.0, 0.0, 0.0, 0.114, 0.044, 0.0033, 0.0, 0.0, 0.0, 0.0, 0.125, 0.082, 0.0)


countertop_CHOICE = (
    0.013796,
    -0.015037,
    0.035423,
    -0.118188,
    -0.067031,
    0.077698,
    0.120329,
    0.136982,
    0.000436,
    -0.019858,
    -0.004529,
    -0.005045,
    -0.00872,
    0.168835,
    0.085199,
    0.008738,
)


def countertop_tip(g, h, U, local, spin, params=countertop_BASE, preview=False):
    dx, dy, dz, rx, ry, rz, dz0, lean, ease, thumb, relax, sweep, drift, up, pull, side = params
    s = balance_SIDES[h]
    p = local.copy()
    p[:2] = np.clip(p[:2], [0.269, -0.334], [0.539, 0.334])
    direction = -s * 0.14 + np.clip((p[1] - s * 0.18) * 1.1, -0.25, 0.25)
    p += np.r_[dx, dy, dz]
    top = p + np.r_[0.0, 0.0, dz0]
    base = servo_exp(rotvec(spin) * 0.055) @ U
    R = servo_exp(np.r_[rx, ry, rz]) @ base
    g.stage = 'deliver'
    yield from g.move_tool(h, top, R, 94, tilt=[0.113, 0.0], waist=[direction, 0.0, 0.16])
    if preview:
        yield from g.move_tool(h, p, R, 96, tilt=[lean, 0.0])
    else:
        yield from yielding_descend(g, g.move_tool, h, p, R, 96, tilt=[lean, 0.0], ease=ease)
    yield from g.wait(19)
    g.stage = 'release'
    p = p + np.r_[sweep, drift, relax]
    yield from g.move_tool(h, p, R, 44, np.r_[0.0, thumb, 0.0, 0.0, 0.0, 0.0, 0.0])
    yield from g.wait(16)
    yield from g.move_tool(h, p + np.r_[-pull, side, up], R, 53)
    g.stage = 'inspect'
    yield from g.wait(64)


# Place thumb and fingers on opposite sides before moving into a narrow neck.
SLIM = (
    0.016,
    0.002,
    0.006,
    0,
    0,
    0.001,
    0.148,
    0.016,
    0.018,
    0.13,
    -0.027,
    0,
    0.78,
    1.15,
    0.003,
    0.009,
    0.002,
    0,
    0.111,
)


stem_ROUND = (
    0.018,
    -0.01,
    0.043,
    -0.234,
    0.011,
    0.147,
    0.149,
    0.012,
    0.019,
    0.01,
    -0.1,
    0.02,
    0.72,
    1,
    0.003,
    0.008,
    0,
    0,
    0.11,
)


def stem_insert(g, h, orig, j, reader):
    s = balance_SIDES[h]
    (
        dx,
        dy,
        dz,
        ang,
        roll,
        pitch,
        back,
        away,
        above,
        sp,
        base,
        tip,
        thumb,
        curl,
        sweep,
        squeeze,
        up,
        bend,
        rotor,
    ) = getattr(g, 'stem_motion', SLIM if reader else stem_ROUND)
    if j:
        dx += -0.012 if j == 1 else 0.009
        dy += -0.011 if j == 1 else 0.008
        ang += 0.14 if j == 1 else -0.085
        if reader:
            dz += 0.006
    p = orig + np.r_[dx, -s * dy, dz]
    R = balance_yawmat(-s * ang) @ g.d.hand[h] @ servo_exp(np.r_[-s * roll, pitch, 0.0])
    # Raise elbow, then drop in free space in front of the cylinder.
    f = R[:, 0].copy()
    f[2] = 0.0
    f /= max(0.1, np.linalg.norm(f))
    out = np.r_[-f[1], f[0], 0.0]
    free = p - back * f + s * away * out + np.r_[0.0, 0.0, above]
    opening = s * np.r_[sp, base, tip, 0.0, 0.0, 0.0, 0.0]
    close = s * np.r_[0.0, thumb, 0.7, -curl, -1.5 * curl**0.5, -curl, -1.5 * curl**0.5]
    bias = np.r_[sweep, -s * squeeze, up]
    arc = np.r_[0.0, bend, 0.0]
    waist = [-s * rotor, 0.0, 0.097]
    g.pad = CAGE
    high = free + np.r_[0.0, 0.0, 0.155]
    q = neutral_arm(h, g.d, opening)
    q[12:15] = waist
    raised = prelift_raised
    yield from raised(g, h, q, R, high, [0.055, 0.0], 0.746)
    g.stage = 'lower'
    yield from g.move_tool(h, free, R, 59, tilt=[0.076, 0.0], waist=waist)
    yield from g.wait(9)
    g.stage = 'insert'
    yield from g.move_tool(h, p, R, 64)
    yield from g.wait(10)
    return p, R, bias, arc, close


# Estimate the upper seam of an upright rectangular pad using its projected width.
def upholstery_seam(v, h=0.408):
    r, g, b = cv2.split(v.rgb.astype('f'))
    m = ((b > 41) & (g > r * 1.073) & (b > r * 1.133) & (b > g * 0.976) & (b < g * 1.29) & (r < 175)).astype(
        'B'
    )
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((4, 4), 'B'))
    lines = []
    n, ids, stats, _ = cv2.connectedComponentsWithStats(m)
    for i, (x, y, w, t, size) in enumerate(stats):
        if not i or w < 59 or t < 11 or size < 1152 or size > 41000:
            continue
        yy, xx = np.where(ids == i)
        a = np.full(640, 480)
        np.minimum.at(a, xx, yy)
        xx = np.flatnonzero(a < 478)
        yy = a[xx]
        if len(xx) < 55:
            continue
        use = (xx > xx.min() + 5) & (xx < xx.max() - 5)
        pts = sight_unproject(xx, yy, h, v.eye, v.r, v.pitch)[:, :2]
        cloud = pts[use]
        for _ in range(3):
            if len(cloud) < 35:
                break
            c = cloud.mean(0)
            u = np.linalg.eigh(np.cov(cloud.T))[1][:, 0]
            if u[0] < 0.0:
                u = -u
            cloud = cloud[abs((cloud - c) @ u) < 0.011]
        if len(cloud) < 0.51 * len(xx):
            continue
        t = np.r_[-u[1], u[0]]
        angle = np.arctan2(*u[::-1])
        z = pts[abs((pts - c) @ u) < 0.026] @ t
        if len(z) < 32:
            continue
        lo, hi = np.percentile(z, [1, 99])
        w = hi - lo
        if w < 0.235 or w > 0.45 or abs(angle) > 0.84:
            continue
        dst = u * (np.median(cloud @ u) - 0.070) + t * 0.5 * (lo + hi)
        if 0.189 < dst[0] < 1.24 and abs(dst[1]) < 0.934:
            lines.append((1.0 - abs(w - 0.332) * 3.7, dst, angle))
    if lines:
        return max(lines, key=lambda x: x[0])


def upholstery_armchair(g, hands):
    SIDES, STAND, exp, lateral = balance_SIDES, servo_STAND, servo_exp, action_lateral
    style = (0.061, 0.196, 1.31, 0.43, 0.0, 1.17, -0.066, 0.195, 0.0, 0.0, 0.075, 0.311, 0.932)
    dx, dy, heading, x, y, z, pitch, lean, roll, bank, mass, sway, stiff = getattr(g, 'chair_motion', style)
    # Hold a light pad at chest height during the turn. Keep the ankles
    # outside the legs of the chair. Use the arms for the final reach.
    dz, dr, spin, bend = getattr(g, 'raise_motion', (0.21, -0.074, 0.27, 0.02))
    if dz:
        g.stage = 'high_carry'
        p, r = g.b.tools(g.pad)
        yield from g.reach(
            p + np.r_[dr, 0.0, dz], exp(np.r_[0.0, spin, 0.0]) @ r.copy(), 88, hands, tilt=(bend, 0.0)
        )
    yield from g.loaded(
        hands,
        [dx, dy],
        heading,
        step=0.067,
        swing=26,
        transfer=17,
        maxturn=0.214,
        stiffness=stiff,
        sway=sway,
        height=0.034,
        pause=17,
        init=20,
        end=27,
        ramp=18,
        T=0.295,
        mass=mass,
    )
    g.stage = 'look_seat'
    yield from g.wait(19, True)
    p, r = g.b.tools(g.pad)
    p = p.copy()
    r = r.copy()
    pad = np.r_[x, y, z]
    goal = p + pad - p.mean(0)
    target = exp(np.r_[roll, pitch, bank]) @ r
    g.log.append(('seat_over', g.steps, *p.mean(0), *pad))
    g.stage = 'deliver'
    yield from g.reach(goal, target, 107, hands, tilt=(lean, 0.0), waist=[0.0, 0.0, 0.135])
    yield from g.wait(15)
    g.stage = 'release'
    outward = np.zeros((2, 3))
    outward[:, 1] = SIDES * 0.127
    yield from g.reach(goal + outward, target, 54, hands, force=np.zeros((2, 3)), com=STAND[3])
    yield from g.wait(28)
    g.stage = 'withdraw'
    yield from g.reach(goal + outward + [-0.15, 0.0, 0.121], target, 78, hands, tilt=(0.075, 0.0))
    yield from g.wait(126, True)


# A two-hand shelf exit with a move measured from the observed carrying basket.
def grocerail_orange(v):
    r, g, b = cv2.split(v.rgb.astype('f'))
    mask = ((r > 1.13 * g + 5) & (g > 1.32 * b + 4) & (r > 68) & (r > 1.9 * b + 12)).astype('B')
    n, cc, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((4, 4), 'B'))
    )
    if n <= 1:
        return
    candidates = [i for i in range(1, n) if stats[i, 4] > 200 and stats[i, 2] > 21 and stats[i, 3] > 16]
    if not candidates:
        return
    pick = max(candidates, key=lambda i: stats[i, 4])
    y, x = np.where(cc == pick)
    # Keep only the lower outline to initialize a range. The top of the
    # grip can be missing when the waist turns close to the shelf.
    near = y > y.max() - 7
    foot = np.median(sight_unproject(x[near], y[near], 0.751, v.eye, v.r, v.pitch), axis=0)
    distance = cv2.distanceTransform((1 - mask).astype('B'), cv2.DIST_L2, 5)
    return foot, np.minimum(distance, 10.0), np.r_[min(x), max(x), min(y), max(y)]


def grocerail_basket(views, path):
    fields = [(v, grocerail_orange(v)) for v in views]
    fields = [(v, *f) for v, f in fields if f is not None]
    if not fields:
        return
    basis = balance_yawmat(path[2])[:2, :2]
    base = np.median([f[:2] @ basis for v, f, dist, bb in fields], axis=0) + [0.0, 0.24]
    if base[1] < 0.59 or base[1] > 4.3:
        return
    # Candidate wire rims, a central handle and near face.
    verts = [[0.16 * i, 0.24 * y, z] for i in (-1.0, 1.0) for y in (-1.0, 0.0, 1.0) for z in (0.764, 0.88)]
    verts += [[x, -0.24, z] for x in (-0.08, 0.0, 0.08) for z in (0.788, 0.879)]
    verts += [[0.0, 0.265 * y, 1.018] for y in np.linspace(-1, 1, 9)]
    verts += [[0.0, y, 0.956] for y in (-0.265, 0.265)]
    vtx = np.array(verts, 'f')
    vtx[:, :2] = vtx[:, :2] @ basis.T
    x, y = np.mgrid[-0.25:0.261:0.012, -0.321:0.342:0.012]
    poses = np.c_[x.ravel(), y.ravel()] + base
    world = np.pad(poses @ basis.T, ((0, 0), (0, 1)))[:, None, :] + vtx
    err = np.zeros(len(poses))
    for v, f, dist, box in fields:
        uv = sight_project(world, v.eye, v.r, v.pitch).astype('f')
        d = cv2.remap(dist, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=2.0)
        x, y = uv[:, :, 0], uv[:, :, 1]
        ext = np.stack([x.min(1), x.max(1), np.maximum(y.min(1), 0.0), y.max(1)], 1)
        err += d.mean(1) + 0.095 * np.minimum(abs(ext - box), 31.0).sum(1)
    i = np.argmin(err)
    return poses[i] - path[:2] @ basis, err[i] / len(fields)


grocerail_SIDE = (0.168, -0.12, 0.104, 24, 13, 0.31, 0.205, 1.08, 0.0, 0.124, 0.079, 0.109, 0.0)


def grocerail_carry(g, anchor, width):
    g.stage = 'steady'
    both = (0, 1)
    at = getattr(g, 'grocer', None)
    if at is None:
        at = np.r_[0.0, 1.877]
    profile = (0.239, -0.043, *grocerail_SIDE[2:]) if at[1] < 2.05 else grocerail_SIDE
    dx, dy, stride, swing, shift, sway, mass, stiff, arc, lift, later, opn, bank = getattr(
        g, 'packet_motion', profile
    )
    target = at + [g.shelf_step, dy]
    style = getattr(g, 'wrap_motion', None)
    if style is not None:
        adjust = steady_adjust
        yield from adjust(g, both, style)
    p, r = g.b.tools(g.pad)
    p = p.copy()
    r = r.copy()
    goal = target - [dx, 0.0]
    g.log.append(('basket_travel', g.steps, *target, *p.mean(0), width))

    def walk(v, a, m=0.0):
        gait = dict(
            step=stride, swing=int(swing), transfer=int(shift), ramp=18, init=16, end=27, T=0.294, height=0.028
        )
        if not getattr(g, 'locked_motion', True):
            yield from g.loaded(both, v, a, sway=sway, mass=m, pause=10, stiffness=stiff, **gait)
            return
        steps = balance_walk
        g.stage = 'packet_carry'
        q = g.b.q[12:].copy()
        trim = g.com - servo_STAND[3]
        for i, (feet, l, z, c, h) in enumerate(zip(*steps(v[0], v[1], a, **gait))):
            # Near the elbow limit a sideways oscillation can make wrist IK
            # jump. Keep the squeeze in the frame of the torso instead.
            Y = balance_yawmat(h)
            pos = c + Y[:2, :2] @ (trim - np.r_[m * 0.012 * smooth(i / 34.0), 0.0])
            action = g.b.command(g.ob, feet, l, z, pos, h, g.alt, g.tilt, q)
            g.b.wrench(g.force @ Y.T, g.pad, stiffness=stiff)
            yield action
        g.com -= np.r_[m * 0.012, 0.0]
        g.b.pelvis[:2] = balance_yawmat(-a)[:2, :2] @ (g.b.pelvis[:2] - v)
        yield from g.wait(14)

    if abs(arc) < 0.1:
        yield from walk(goal, 0.0, mass)
    else:
        start = np.r_[goal[0] * 0.5, 0.36]
        end = goal - [0.0, 0.4]
        yield from walk(start, arc, mass)
        yield from walk(balance_yawmat(-arc)[:2, :2] @ (end - start), 0.0)
        yield from walk(balance_yawmat(-arc)[:2, :2] @ (goal - end), -arc)
    g.stage = 'basket_lift'
    p, r = g.b.tools(g.pad)
    p = p.copy()
    r = r.copy()
    p[:, 2] += lift
    p[:, 0] += later
    r = servo_exp(np.r_[0.0, bank, 0.0]) @ r
    yield from g.reach(p, r, 88, both)
    yield from g.wait(21, True)
    g.stage = 'release'
    p[:, 1] += balance_SIDES * opn
    yield from g.reach(p, r, 46, both, force=np.zeros((2, 3)), com=servo_STAND[3])
    yield from g.wait(33)
    g.stage = 'withdraw'
    yield from g.reach(p + [-0.155, 0.0, 0.0], r, 68, both)
    yield from g.wait(75)


# Go around a pushed trolley.
def hue_regions(e, height):
    r, g, b = cv2.split(e.rgb.astype(np.int16))
    sel = ((b > 14) & (b > 1.145 * g) & (b > 1.71 * r)) | ((b > 85) & (b > 1.18 * g) & (b > 1.215 * r))
    mask = cv2.morphologyEx(sel.astype('B'), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, l, box, mid = cv2.connectedComponentsWithStats(mask)
    results = []
    for idx, (x, y, w, h, size) in enumerate(box):
        if not idx or size < 125 or min(w, h) < 6 or max(w, h) > 340:
            continue
        yy, xx = np.where(l == idx)
        k = yy < np.quantile(yy, 0.14) + 2
        center = np.array([np.mean(xx[k]), np.quantile(yy, 0.106)])
        uv = sight_unproject(*center, height, e.eye, e.r, e.pitch)
        if 0.119 < uv[0] < 1.535 and abs(uv[1]) < 0.86:
            results.append((uv, size))
    return sorted(results, key=lambda x: -x[1])


def caddy_see(g, z):
    e = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    boxes = hue_regions(e, z)
    for p, s in boxes[:3]:
        g.log.append(('goods', g.steps, *p, s))
    return boxes


def side(g, root, offset=0.0):
    recompose = sequence_goals_recompose
    yield from recompose(g)
    z = float(root.effects[1].relative[2])
    boxes = caddy_see(g, z)
    near = g.panel[0] + root.effects[1].relative_next[0]
    y = g.panel[1]
    good = [p for p, s in boxes if abs(p[0] - near) < 0.285 and abs(p[1] - y) < 0.47]
    if len(good) >= 2:
        middle = np.mean(good[:2], axis=0)
        y += np.clip(middle[1] - y, -0.24, 0.24)
        near += np.clip(middle[0] - near, -0.201, 0.131)
    end = np.r_[near + 0.111, y + 0.555 + offset]
    # First clear the protruding push handle with the legs and elbows.
    lift = action_folded()
    lift[servo_ARM] = action_symmetric([0.36, 0.128, 0.0, -0.741, 0.0, 0.0, 0.0])
    yield from g.joints(lift, 73, tilt=(0.0, 0.0))
    t = np.r_[-0.103, end[1]]
    yield from g.walk_to(t, 0.0)
    yield from g.walk_to(end - t, 0.0)
    yield from g.walk_to([0.0, 0.0], -1.478, True)
    return caddy_see(g, z)


def rims(v, z):
    # Horizontal blue-violet tops against a more neutral background.
    r, g, b = cv2.split(v.rgb.astype('i'))
    block = ((b > 15) & (b > 1.16 * g) & (b > 1.47 * r)) | (
        (b > 58) & (b > 1.14 * g) & (b > 1.154 * r) & (g > r * 0.79)
    )
    bit = cv2.morphologyEx(block.astype('B'), cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    contours = cv2.findContours(bit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    out = []
    for e in contours:
        area = cv2.contourArea(e)
        if area < 152:
            continue
        uv = e[:, 0]
        xy = sight_unproject(*uv.T, z, v.eye, v.r, v.pitch)[:, :2]
        middle = np.median(xy, axis=0)
        if not 0.17 < middle[0] < 0.968 or not -0.55 < middle[1] < 0.22:
            continue
        # The points furthest into the image lie along the far edge of the box.
        near = xy[xy[:, 0] >= np.percentile(xy[:, 0], 85) - 0.026]
        L, U = np.percentile(near[:, 1], [1, 99])
        if not 0.061 < U - L < 0.201:
            continue
        top = np.percentile(near[:, 0], 94)
        if len(near) < 21:
            continue
        sl = np.cov(near.T)
        ang = np.clip(np.arctan2(-sl[0, 1], sl[1, 1]), -0.66, 0.66)
        c = (L + U) * 0.5
        center = np.r_[
            np.median(np.sort(near[:, 0] + (near[:, 1] - c) * np.tan(ang))[-max(3, len(near) // 6) :])
            - 0.032 / np.cos(ang),
            c + 0.019 * np.sin(ang),
            z,
        ]
        loss = 4.0 * abs(U - L - 0.132) + max(0.0, 0.17 - area * 0.00023)
        out.append((center, ang, loss))
    return sorted(out, key=lambda a: a[2])


def pairs_of_cartons(shots, z):
    a, b = shots
    axes = sight_axes
    first, second = rims(a, z), rims(b, z)
    chosen = []
    for p, h, u in first:
        for q, k, w in second:
            left = (p - a.eye) / (z - a.eye[2])
            right = (q - b.eye) / (z - b.eye[2])
            dt = left - right
            offset = np.clip(dt @ (q - p) / (1.0e-7 + dt @ dt), -0.075, 0.065)
            x = p + offset * left
            y = q + offset * right
            loss = u + w + 22.0 * np.linalg.norm(x - y) + 0.26 * abs(h - k) + 2.0 * abs(offset)
            if loss > 1.2:
                continue
            chosen.append(((x + y) * 0.5, 0.5 * (h + k), loss))
    return sorted(chosen, key=lambda v: v[0][0])


def caddy_cartons(V, z=0.732):
    # Depth from 3-D edges. Reproject the independent colour boundaries at
    # that height to fill in the part of a flat top with no stereo texture.
    points = stereo_points
    C = points(*V, np.r_[0.55, -0.173, z], extent=0.465)
    x, y, h, e, r, g, b = C[:, :7].T
    choose = (
        (((b > 11) & (b > 1.14 * g) & (b > 1.35 * r)) | ((b > 79) & (b > 1.128 * g) & (b > 1.198 * r)))
        & (abs(h - z) < 0.086)
        & (y < 0.125)
        & (x > 0.253)
        & (x < 0.961)
    )
    P = C[choose, :3]
    if len(P) < 75:
        return pairs_of_cartons(V, z)
    out = []
    projections = [rims(v, z) for v in V]
    seeds = []
    for view, proposals in zip(V, projections):
        for p, theta, loss in proposals:
            if not (0.297 < p[0] < 0.912 and -0.493 < p[1] < 0.15):
                continue
            mid = view.eye + (p - view.eye) * ((P[:, 2] - view.eye[2]) / (z - view.eye[2]))[:, None]
            close = P[(abs(P - mid) < [0.062, 0.09, 0.03]).all(1)]
            if len(close) < 78:
                continue
            top = np.percentile(close[:, 2], 88)
            if abs(top - z) > 0.053:
                continue
            foot = view.eye + (p - view.eye) * (top - view.eye[2]) / (z - view.eye[2])
            edge = close[abs(close[:, 2] - top) < 0.022]
            if len(edge) < 45:
                continue
            s = np.percentile(edge[:, 0], [5, 95])
            if s[1] - s[0] > 0.05:
                foot[0] += 0.32 * np.clip(s.mean() - foot[0], -0.035, 0.035)
            seeds.append((foot, theta, loss - 0.001 * min(len(edge), 211)))
    if seeds:
        for q, theta, loss in sorted(seeds, key=lambda e: e[2]):
            if any(abs(p[0] - q[0]) < 0.153 for p, _, _ in out):
                continue
            nodes = [p for p, _, _ in seeds if np.linalg.norm(p - q) < 0.032]
            out.append((np.mean(nodes, axis=0), theta, len(nodes)))
        out.sort(key=lambda e: e[0][0])
        return out
    for k in range(4):
        if len(P) < 52:
            break
        grid = np.histogram2d(*P[:, :2].T, bins=(102, 96), range=((0.0, 1.02), (-0.65, 0.31)))[0]
        smooth = cv2.boxFilter(np.minimum(grid, 12.0), -1, (15, 10), normalize=False)
        ix, iy = np.unravel_index(np.argmax(smooth), smooth.shape)
        pred = np.array([(ix + 0.5) * 0.01, (iy + 0.5) * 0.01 - 0.65])
        keep = (abs(P[:, :2] - pred) < [0.081, 0.118]).all(1)
        Z = P[keep]
        P = P[abs(P[:, 0] - pred[0]) > 0.127]
        if len(Z) < 72:
            continue
        level = np.percentile(Z[:, 2], 90)
        visible = Z[Z[:, 2] > level - 0.042]
        if len(visible) < 26:
            continue
        low, high = np.percentile(visible, [3, 97], axis=0)
        if high[1] - low[1] < 0.033 or abs(level - z) > 0.052:
            continue
        centre = (low + high) * 0.5
        centre[2] = level
        ctrs = []
        for v, proposals in zip(V, projections):
            for p, theta, loss in proposals:
                pt = v.eye + (p - v.eye) * (level - v.eye[2]) / (z - v.eye[2])
                err = np.linalg.norm(pt - centre)
                if err < 0.087:
                    ctrs.append((err + loss * 0.035, pt, theta))
        if ctrs:
            ctrs.sort(key=lambda p: p[0])
            sel = [a for a in ctrs if a[0] < ctrs[0][0] + 0.033]
            xyh = np.mean([a[1] for a in sel], axis=0)
            theta = np.mean([a[2] for a in sel])
            centre[:2] = 0.75 * xyh[:2] + 0.25 * centre[:2]
        else:
            theta = 0.0
            if high[0] - low[0] < 0.055:
                centre[0] += 0.022
        out.append((centre, theta, len(Z)))
    if not out:
        return pairs_of_cartons(V, z)
    return sorted(out, key=lambda it: it[0][0])


def from_above(g, p, v, high=True):
    adjust = digits_adjust
    straight_up = suspension_straight_up
    h = g.d.active[0]
    g.geometric = None
    point, r, bias, arc, close, opts = adjust(g, h, p, g.d.hand[h], v)
    opts['high'] = 1
    if high:
        opts['displace'][2] = 0.276
    yield from g.upper(h, point, r, **opts)
    yield from g.grip(h, point, r, close=close, bias=bias, arc=arc)
    q = point + bias
    U = servo_exp(arc) @ r
    yield from straight_up(g, h, q, U, v[-1], high)
    return h, U


CONTROL = (
    0.022802,
    -0.011784,
    -0.031542,
    0.163001,
    -0.035003,
    -0.118336,
    -0.449104,
    -0.155553,
    0.032665,
    0.684594,
    -0.005463,
    0.017162,
    -0.014934,
    0.13917,
    -0.074382,
    0.052115,
    0.280398,
    0.352739,
    0.31269,
    0.747109,
    0.123201,
)


def relay(g, p, i):
    adjust = digits_adjust
    h = g.d.active[0]
    point, r, bias, arc, close, opts = adjust(g, h, p, g.d.hand[h], CONTROL)
    opts['high'] = 1
    opts['displace'][2] = 0.276
    yield from g.upper(h, point, r, **opts)
    yield from g.grip(h, point, r, close=close, bias=bias, arc=arc)
    U = servo_exp(arc) @ r
    g.stage = 'lift'
    yield from g.move_tool(h, point + bias + [0.123201 if i == 1 else 0.032, 0.0, 0.243], U, 79)
    g.stage = 'stow'
    f = close.copy()
    f[1] = -0.536711
    f[3::2] *= 1.13
    V = servo_exp(np.r_[0.260379, -0.248583, 0.0]) @ U
    yield from g.move_tool(
        h,
        np.r_[0.36247, -0.195048, 1.210848],
        V,
        77,
        grip=f,
        tilt=[0.053, 0.0],
        waist=[0.114, 0.0, 0.124],
        alt=0.746,
    )
    yield from g.wait(9)
    move = np.r_[0.08613, 0.21575]
    turn = 1.193
    yield from g.loaded(
        (h,),
        move,
        turn,
        mass=0.168,
        step=0.121,
        sway=0.887,
        swing=20,
        transfer=11,
        height=0.035,
        T=0.301,
        maxturn=0.315652,
        init=15,
        end=22,
        ramp=14,
        pause=10,
    )
    g.stage = 'deliver'
    dest = np.r_[0.551, -0.064565 if i == 1 else -0.213, 1.177]
    yield from g.move_tool(h, dest, V, 63, tilt=(0.164, 0.0), waist=(0.132, 0.0, 0.131))
    yield from g.unclasp(h, dest, V, n=28, withdraw=(-0.121, 0.0, 0.082))
    yield from g.wait(73)
    return move, turn


def caddy_checkout(g, root, around=True):
    subgoal = sequence_goals_subgoal
    if around:
        yield from side(g, root)
    for i, a in enumerate(root.effects[1:], 1):
        if g.steps > 8080:
            return
        shots = yield from g.scan(root.effects[1].relative.copy(), 0.267, 0.056)
        items = caddy_cartons(shots, root.effects[1].relative[2])
        good = [p for p, k, w in items if abs(p[2] - a.relative[2]) < 0.042 and 0.348 < p[0] < 0.903]
        if not good:
            good = [p for p, k, w in items]
        mid = a.relative.copy()
        if i > 1:
            mid[0] = 0.774
            good = [p for p in good if 0.552 < p[0] < 0.98 and abs(p[2] - a.relative[2]) < 0.047]
        p = min(good, key=lambda q: np.linalg.norm(q - mid)) if good else mid
        g.log.append(('package', g.steps, i, *p))
        if p[0] > 0.532 or (i > 1 and p[1] < -0.281):
            dx = min(0.215, p[0] - 0.557) if i > 1 else min(0.146, p[0] - 0.487)
            dy = np.clip(p[1] + 0.167, -0.284 if i > 1 else -0.15, 0.15)
            shift = yield from g.walk_to([dx, dy], 0.0)
            p[:2] -= shift[:2]
            shots = yield from g.scan(root.effects[1].relative.copy(), 0.267, 0.056)
            items = caddy_cartons(shots, p[2])
            if items:
                t = min((w[0] for w in items), key=lambda q: np.linalg.norm(q - p))
                if np.linalg.norm(t - p) < 0.115:
                    p = t.copy()
            g.log.append(('renew', g.steps, *p))
        g.d = subgoal(root, i, p.copy(), 0.0)
        move, turn = yield from relay(g, p, i)
        if i == len(root.effects) - 1:
            return
        g.stage = 'reset'
        q = action_folded()
        q[servo_ARM[1]] = [-0.41, -0.52, -0.13, 0.26, -0.08, 0.0, 0.13]
        yield from g.joints(q, 105, tilt=(0.0, 0.0), alt=0.746, com=servo_STAND[3])
        yield from g.wait(14)
        yield from g.walk_to(np.r_[-0.336, 0.072], 0.0)
        yield from g.walk_to(np.r_[0.0, 0.0], -1.26)
        yield from g.joints(action_folded(), 81)
        yield from g.wait(17)
        g.d = root
        continue


# Leave a wider path for the leading shoulder while reaching into a cabinet.
def part(g, both=True, forward=0.288, side=0.658, z=0.864, front=0.026, initial=0.137, tilt=0.97):
    sides = balance_SIDES
    g.stage = 'widen'

    def arms(x, y, spin, n):
        R = np.stack([balance_yawmat(s * spin) for s in sides])
        P = np.stack([np.r_[x, s * y, z] for s in sides])
        return g.reach(P, R, n, (0, 1), tilt=[0.046, 0.0], waist=[0.0, 0.0, 0.04])

    yield from arms(forward, initial, 0.106, 84)
    yield from arms(forward + front, side, tilt, 102)
    yield from g.wait(12)
    yield from arms(forward - 0.136, 0.342, 0.285, 67)
    yield from g.joints(action_folded(), 69, tilt=[0.0, 0.0])


def clearance(g, k):
    if g.image is None:
        return False, False
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    r, y, b = np.moveaxis(g.image.astype('f'), 2, 0)
    if k == 'spine':
        blue = (b > 1.19 * r) & (b > 1.05 * y) & (b > 9)
        green = (y > 1.071 * r) & (y > 1.085 * b) & (y > 6)
        # A door that stretches to the bottom of the view is to the side.
        corner = green[350:445, 440:637].mean()
        contours = cv2.findContours(blue.astype('B'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        area = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 114]
        seen = any(125 < x < 497 and 56 < z < 284 and 9 < w < 115 and h > 0.63 * w for x, z, w, h in area)
        g.log.append(('clear_view', g.steps, k, int(seen), float(corner)))
        return not seen, corner < 0.54
    if k == 'round':
        red = (r > 1.43 * y + 4) & (r > 1.48 * b + 6) & (r > 29)
        contours = cv2.findContours(red.astype('B'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            x, z, w, h = cv2.boundingRect(c)
            if (
                cv2.contourArea(c) > 68
                and 0.30 * h < w < 1.72 * h
                and 10 < h < 129
                and 45 < x < 589
                and 46 < z < 390
            ):
                g.log.append(('clear_view', g.steps, k, x, z, w, h))
                return False, False
        g.log.append(('clear_view', g.steps, k, -1))
        return True, False
    if k == 'label':
        line = cv2.createLineSegmentDetector(0).detect(cv2.cvtColor(g.image, cv2.COLOR_RGB2GRAY))[0]
        occluded = False
        if line is not None:
            seg = line[:, 0]
            a = seg[:, :2]
            b = seg[:, 2:]
            dx, dz = abs(a - b).T
            x, y = ((a + b) * 0.5).T
            uv = v.project(np.array([g.panel]))[0]
            # Look for the vertical metal handle at the hinge's original closed position.
            mask = (abs(x - uv[0]) < 64) & (abs(y - uv[1]) < 83) & (dz > 122) & (dz < 261) & (dx < dz * 0.35)
            occluded = bool(mask.any())
            g.log.append(('glass', g.steps, *uv, int(occluded)))
        return occluded, False
    return False, False


def again(g, d, kind, mode):
    root = g.entry_source
    g.d = root
    a = root.effects[0]
    p = g.panel.copy()
    if kind == 'spine':
        p[1] -= 0.137
    if kind != 'label' and mode >= 14:
        # Search further to the sides when only flat door panels are visible.
        points = stereo_points
        upright = doorrail_upright
        focus = np.r_[0.504, 0.081 if mode in [14, 16] else 0.181, p[2]]
        v0, v1 = yield from g.scan(focus, angle=0.245, slope=0.024)
        q = points(v0, v1, focus, extent=0.718)
        handles = upright(q, focus, 0.0, root, meta=True)
        if handles is not None:
            g.log.append(('found_rail', g.steps, *handles[:3, :5].ravel()))
            p = handles[0, 1:4].copy()
            if mode >= 16:
                for rail in handles[:6]:
                    if any(0.076 < b[2] - rail[2] < 0.18 and abs(b[1] - rail[1]) < 0.056 for b in handles[:6]):
                        p = rail[1:4].copy()
                        break
            if abs(p[1]) > 0.06 or p[0] < 0.35:
                delta = np.r_[np.clip(p[0] - 0.474, -0.155, 0.149), np.clip(p[1] + 0.159, -0.52, 0.59)]
                if delta[0] < -0.017 and abs(delta[1]) > 0.129:
                    step = yield from g.walk_to(np.r_[delta[0] - 0.028, 0.0], 0.0)
                    p[:2] -= step[:2]
                    delta -= step[:2]
                step = yield from g.walk_to(delta, 0.0)
                p[:2] -= step[:2]
                g.panel = p.copy()
    # Probe from two positions after a failed hook. The first attempt may have moved the handle.
    q, score = yield from g.probe_panel(p.copy(), 0.0, True)
    if score > 0.40 and abs(q[0] - p[0]) < 0.154 and abs(q[1] - p[1]) < 0.152:
        p[:2] = q[:2]
    if mode == 10:
        p[0] += 0.013
    if mode == 11:
        p[0] -= 0.015
    if mode == 12:
        p[1] += 0.016 * balance_SIDES[root.active[0]]
    if mode == 13:
        p[1] -= 0.019 * balance_SIDES[root.active[0]]
    g.log.append(('retry_door', g.steps, kind, *p))
    if kind == 'label':
        # A second hook is now aligned to the observed handle, not the opening view.
        from copy import copy

        g.d = copy(root)
        g.d.offset = d.offset
    h, p0, R = yield from g.touch_bar(a, p)
    span = 0.493 if kind == 'label' else 0.40
    if mode in (15, 17):
        yield from g.swing(
            a,
            h,
            p0,
            R,
            span=0.493,
            stand_off=0.096,
            angle2=2.08,
            rate=1.018,
            speed=39,
            leanout=0.137,
            twistout=0.187,
            zend=-0.025,
            horiz=0.176,
            moveback=0.023,
            liftout=0.097,
        )
    else:
        yield from g.swing(
            a,
            h,
            p0,
            R,
            span=span,
            stand_off=0.068,
            angle2=1.74,
            rate=0.88,
            speed=61,
            leanout=0.114,
            twistout=0.177,
            zend=0.004,
            horiz=0.141,
            moveback=-0.012,
            liftout=0.06,
        )
    if kind == 'label' and mode in (14, 15):
        g.d = d
        return
    if kind == 'label' and mode >= 16:
        yield from g.move_tool(h, np.r_[0.215, 0.535, 0.924], balance_yawmat(0.88), 57, waist=(0.0, 0.0, 0.089))
    recompose = sequence_goals_recompose
    yield from recompose(g)
    g.d = d


def inner_enter(g, d, side, mode=None):
    retrieve_from = recess_retrieve_from
    k = recess_shape(d)
    if mode is None:
        mode = 9 if k == 'spine' else 17
    closed, close = clearance(g, k)
    if closed and g.steps < 4400:
        yield from again(g, d, k, mode)
        closed, close = clearance(g, k)
    if k == 'spine' and close:
        yield from part(g, forward=0.218, z=0.929, front=0.041, initial=0.098)
    if k == 'label':
        g.enter_by = (0.044, 0.077, 0.0)
    yield from retrieve_from(g, d, side)


# Sequence of small parts, then their carrier.
FAST = dict(
    step=0.137,
    sway=0.721,
    swing=21,
    transfer=14,
    height=0.032,
    T=0.30,
    maxturn=0.292,
    init=17,
    end=25,
    ramp=16,
    pause=13,
)


def stock_opening(g, z, guess):
    shot = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    r, v, b = cv2.split(g.image.astype(np.int16))
    mask = ((b > 15) & (b > 1.21 * v) & (b > 1.43 * r)).astype(np.uint8)
    cnt = cv2.findContours(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )[0]
    cand = []
    for contour in cnt:
        if cv2.contourArea(contour) < 1100:
            continue
        uv = contour[:, 0]
        xy = sight_unproject(*uv.T, z, shot.eye, shot.r, shot.pitch)[:, :2]
        lo, hi = np.percentile(xy, [2, 98], axis=0)
        diff = hi - lo
        if diff.max() > 0.653 or diff.min() < 0.113:
            continue
        p = np.r_[hi[0] - 0.185, (lo[1] + hi[1]) * 0.5]
        cand.append((np.linalg.norm(guess[:2] - p), p))
    if cand:
        u, q = min(cand, key=lambda x: x[0])
        if u < 0.318:
            g.log.append(('mouth', g.steps, *q, u))
            return q
    return guess[:2].copy()


def lateral_step(g, xy, a=0.0):
    g.stage = 'approach'
    g.b.motors[:29, 2:4] = g.base_gains
    for f, w, z, c, h in zip(
        *balance_walk(*xy, a, **{k: v for k, v in FAST.items() if k not in ('sway', 'pause')})
    ):
        yield g.b.command(g.ob, f, w, z, c, h, g.alt, g.tilt)
    g.b.pelvis[:2] = balance_yawmat(-a)[:2, :2] @ (g.b.pelvis[:2] - xy)
    yield from g.wait(12, True)


def stock_put(g, p, a, i):
    h, U = yield from from_above(g, p, (*NIB, 0.21, 0.22, 0.196, 0.725, 0.031), False)
    local = np.r_[0.454, -0.168]
    expected = np.r_[p[0] + 0.047, p[1] + a.net[1]]
    shift = expected - local
    shift[0] = np.clip(shift[0] - 0.12, -0.157, -0.102) if i == 0 else np.clip(shift[0] - 0.071, -0.152, -0.038)
    shift[1] *= 0.889
    yield from g.loaded((h,), shift, mass=0.16, **FAST)
    g.stage = 'survey'
    yield from g.wait(13, True)
    target = stock_opening(g, 0.96, expected - shift)
    goal = np.r_[np.clip(target[0], 0.34, 0.536), np.clip(target[1], -0.34, 0.011), 1.083]
    g.stage = 'deliver'
    yield from g.move_tool(h, goal, U, 57, tilt=(0.122, 0.0))
    yield from g.unclasp(h, goal, U, n=31, withdraw=(-0.063, -0.047, 0.135))
    g.stage = 'reset'
    q = action_folded()
    q[servo_ARM] = action_symmetric([0.194, 0.25, 0.0, -0.83, 0.0, 0.0, 0.0])
    yield from g.joints(q, 78, tilt=(0.0, 0.0), alt=0.746, com=servo_STAND[3])
    yield from g.joints(action_folded(), 57)
    yield from g.wait(14, True)
    return target


def plate(e, rel):
    # Neutral metal or bright edges against the saturated worktop.
    r, v, b = cv2.split(e.rgb.astype(np.int16))
    mask = ((b > 27) & (b > 0.947 * v) & (r > 0.77 * v) & (b < 1.38 * r)).astype('B')
    cnt = cv2.findContours(
        cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((6, 6), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )[0]
    cand = []
    for row in cnt:
        if cv2.contourArea(row) < 146:
            continue
        pts = sight_unproject(*row[:, 0].T, rel[2] - 0.008, e.eye, e.r, e.pitch)
        low, high = np.percentile(pts, [1, 99], axis=0)
        u, w = (high - low)[:2]
        if not (0.047 < u < 0.227 and 0.072 < w < 0.264):
            continue
        center = 0.5 * (low + high)
        score = np.linalg.norm(center - rel) + abs(w - 0.21) * 0.34
        if score < 0.184:
            cand.append((score, center))
    if cand:
        return min(cand, key=lambda x: x[0])[1]


def stock_assemble(g, d, p):
    subgoal = sequence_goals_subgoal
    for j, a in enumerate(d.effects[:-2]):
        if j:
            rel = a.relative.copy()
            rel[1] = -0.192
            shift = target + np.r_[-0.037, -a.net[1]] - rel[:2]
            shift[0] = np.clip(shift[0] + 0.109, 0.052, 0.127)
            shift[1] *= 0.91 if j == 1 else 0.811
            yield from lateral_step(g, shift)
            g.d = subgoal(d, j, rel.copy(), 0.0)
            if j == 2:
                points = stereo_points
                isolated = smallparts_isolated
                shots = yield from g.scan(rel, 0.248, 0.112)
                cloud = points(*shots, rel, extent=0.353)
                stats = isolated(cloud, rel, 0.0)
                planes = [z for v in shots if (z := plate(v, rel)) is not None]
                p = rel.copy() - [0.011, 0.018, 0.019] if stats is None else stats[1:4].copy()
                if planes:
                    p = np.mean(planes, axis=0)
                p[2] = rel[2] - 0.035
                # Approach the narrow bridge from above as on the adjoining parts.
                g.d.hand = d.hand.copy()
                g.d.pose = d.pose.copy()
                if stats is not None:
                    g.log.append(('piece', g.steps, *stats))
            else:
                p, stats = yield from g.find_grip(rel, 0.0, 0.271, False)
            if np.linalg.norm(p[:2] - rel[:2]) > 0.184:
                p = rel
            p[2] = np.clip(p[2], rel[2] - (0.055 if j == 2 else 0.026), rel[2] + 0.032)
        g.log.append(('part', g.steps, j, *p))
        target = yield from stock_put(g, p, a, j)
    g.d = d
    return target


def stock_ship(g, d, target):
    subgoal = sequence_goals_subgoal
    pair = grasp_pair_pair
    alignment = brace_alignment
    a = d.effects[-2]
    step = target - np.r_[0.467, 0.0]
    step[0] = np.clip(step[0], -0.12, 0.03)
    yield from lateral_step(g, step)
    look = stock_opening(g, 0.961, target - step)
    p = np.r_[np.clip(look[0], 0.391, 0.513), np.clip(look[1], -0.105, 0.105), a.relative[2] + 0.029]
    g.log.append(('tub', g.steps, *p))
    g.d = subgoal(d, len(d.effects) - 2, p, 0.0)
    pos, lift, R, w = yield from pair(
        g,
        p,
        0.0,
        0.216,
        0.204,
        'straight',
        x=-0.089797,
        z=0.001688,
        offset=-0.016958,
        press=22.246621,
        draw=-0.010928,
        pitch=-0.108435,
        roll=0.215397,
        wrist=-0.1396,
        grip=(0.906483, 1.72, 0.652669, 1.136232, 0.212332),
        pre=0.0,
        support=-1.140892,
        lean=0.149976,
    )
    goal = np.r_[-0.147, a.net[1] * 0.861]
    yield from g.loaded((0, 1), goal, mass=1.02, **FAST)
    g.stage = 'deliver'
    dest = lift + [0.073, 0.0, -0.136]
    yield from g.reach(dest, R, 65, (0, 1))
    g.stage = 'release'
    yield from g.reach(dest + balance_SIDES[:, None] * [0.0, 0.118, 0.0], R, 55, (0, 1), force=np.zeros((2, 3)))
    q = action_folded()
    q[servo_ARM] = action_symmetric([0.467, 0.374, 0.0, -0.645, 0.0, 0.0, 0.0])
    yield from g.joints(q, 88, tilt=(0.0, 0.0), alt=0.746, com=servo_STAND[3])
    yield from lateral_step(g, np.r_[-0.103, 0.792], -1.519)
    bar = d.effects[-1]
    arm = bar.relative.copy()
    g.d = subgoal(d, len(d.effects) - 1, arm, 0.0)
    g.log.append(('cart', g.steps, *arm))
    q, ang, conf = g.look()
    if conf < 0.214:
        q = arm
    q = np.clip(q, arm - [0.098, 0.123, 0.042], arm + [0.107, 0.123, 0.043])
    if g.steps > 8700:
        return
    yield from g.grip_bar(q, (0, 1), 0.149, False)
    cfg = dict(FAST, step=0.171, transfer=10, swing=19)
    yield from g.loaded((0, 1), bar.net[:2], 0.0, stiffness=0.192, **cfg)
    yield from g.free_bar((0, 1))
    g.d = d


# Recover a carton face in shelf coordinates, accounting for nearby distractors.
def axis(v):
    a, c = heading(v.rgb, v.r, v.pitch)
    return a if c > 0.24 else 0.0


def cartonpose_basis(a):
    x, y = np.cos(a), np.sin(a)
    return np.array([[x, -y], [y, x]])


def face_score(Q, field, A, tone):
    s = forms_measure(Q, field, A)
    # Keep the top and outer corners on the material. The centre can carry a label.
    P = np.stack(
        [0.68 * Q[:, j] + 0.1 * Q[:, j ^ 1] + 0.22 * Q[:, j ^ 2] for j in range(4)]
        + [0.77 * Q[:, j] + 0.23 * Q[:, j - 2] for j in (4, 5)],
        1,
    )
    p = P @ A[:, :3].T + A[:, 3]
    uv = p[:, :, :2] / np.maximum(0.03, p[:, :, 2:])
    keep = (uv[:, :, 0] > 3) & (uv[:, :, 0] < 636) & (uv[:, :, 1] > 3) & (uv[:, :, 1] < 476)
    ok = cv2.remap(tone, uv, None, cv2.INTER_LINEAR)
    return s + 0.35 * (ok * keep).sum(1) / np.maximum(4, keep.sum(1))


def cartonpose_cartons(shots, target, stack=False, domestic=False):
    a = axis(shots[0])
    U = cartonpose_basis(a)
    # Grip span and centre height priors are measured at contact, not on the printed face.
    high = target[2] - 0.041
    z = np.clip(high, 0.874, 0.894) if not stack else np.clip(high + 0.015, 0.96, 0.987)
    p = target[:2].copy()
    p[1] = 0.0
    if domestic:
        z = 0.9
        p = target[:2] @ U
    shape = [0.30, 0.42, 0.76, 1.04] if domestic else [0.4, 0.30, z - 0.13, z + 0.13]
    views = []
    for v in shots:
        r, g, b = v.rgb.astype('f').transpose(2, 0, 1)
        mask = (r > g * 1.12) & (g > b * 1.08) & (r > 12.0)
        views.append(
            (
                forms_directions(v.rgb),
                camera(v.eye, v.r, v.pitch).astype('f'),
                cv2.blur(mask.astype('f'), (7, 7)),
            )
        )
    X, Y, A = np.mgrid[-0.245:0.351:0.035, -0.437:0.46:0.033, -0.18:0.20:0.09]
    coord = np.stack([X.ravel(), Y.ravel()], 1) + p
    base = np.c_[coord @ U.T, A.ravel() + a]
    poses = np.c_[base, np.broadcast_to(shape, (len(base), 4))].astype('f')

    def evaluate(rows):
        if len(rows) > 1800:
            return np.concatenate([evaluate(q) for q in np.array_split(rows, (len(rows) + 1799) // 1800)])
        Q = form_points(rows)
        scores = np.mean([face_score(Q, *v) for v in views], 0)
        residual = rows[:, :2] @ U - p
        gap = rows[:, 3:] - shape
        return (
            scores
            - 1.18 * residual[:, 0] ** 2
            - 1.43 * residual[:, 1] ** 2
            - 0.38 * (rows[:, 2] - a) ** 2
            - 0.015 * np.sum((gap / [0.018, 0.029, 0.019, 0.019]) ** 2, 1)
        )

    moves = np.zeros((35, 7), 'f')
    moves[:27, :3] = (np.indices((3, 3, 3)).reshape(3, -1).T - 1) * [1.0, 1.0, 3.0]
    moves[27:, 3:] = np.vstack((np.eye(4), -np.eye(4))) * 0.50
    for step, n in zip((0.021, 0.011, 0.0055, 0.003, 0.0015), (19, 15, 10, 8, 6)):
        score = evaluate(poses)
        order = np.argsort(-score)[: n * 25]
        pool = poses[order]
        bins = np.rint(pool[:, :3] / [step * 1.45, step * 1.45, step * 5.0]).astype('i')
        chosen = pool[np.sort(np.unique(bins, axis=0, return_index=True)[1])[:n]]
        poses = (chosen[:, None, :] + step * moves).reshape(-1, 7)
    score = evaluate(poses)
    i = score.argmax()
    return np.r_[score[i], poses[i]].astype(float)


# Infer the rack's near lip and the open area at either end of it.
def bay_edge(e):
    r, g, b = e.rgb.astype(float).transpose(2, 0, 1)
    y, x = np.where((r > 40) & (r > 1.42 * g) & (g > 1.34 * b) & (r > 3.12 * b))
    return sight_unproject(x, y, 0.705, e.eye, e.r, e.pitch)[:, :2]


def bay_mark(g, walk):
    d = g.destination
    if d == 'conveyor':
        return rollers(g, walk)
    if d not in ('rack', 'shelf'):
        return
    forward = d == 'rack'
    turn = -0.5 * np.pi if forward else np.pi
    shots = getattr(g, 'loading_views', [])
    if not shots:
        return
    pts = (np.concatenate([bay_edge(e) for e in shots]) - walk[:2]) @ survey_basis(walk[2] + turn)
    pts = pts[(pts[:, 0] > 1.32) & (pts[:, 0] < 2.69) & (abs(pts[:, 1]) < 2.42)]
    if len(pts) < 286:
        return
    hist = np.histogram(pts[:, 0], np.arange(0.0, 3.0, 0.02))[0]
    mass = np.convolve(hist, np.ones(5), 'same')
    peak = 0.02 * (np.argmax(mass) + 0.5)
    subset = pts[abs(pts[:, 0] - peak) < 0.076]
    if len(subset) < 114:
        return
    u = np.percentile(subset[:, 1], [2, 98])
    length = u[1] - u[0]
    if length < 0.574:
        return
    # A box has to clear the vertical post as well as the neighbouring carton.
    normal = np.median(subset[:, 0])
    if forward:
        along = np.clip(u[0] + 0.326, -0.66, -0.197)
        depth = normal + 0.527
    else:
        along = np.clip(u[1] - 0.507, -0.851, -0.38)
        depth = normal + 0.516
    g.log.append(('bay', g.steps, normal, *u, depth, along, turn))
    return np.r_[survey_basis(turn) @ [depth, along], 0.858, turn, 0.81]


def rollers(g, walk):
    import cv2

    # Find the onset of a broad, bright metal surface. Short repeated
    # rollers can be dim in one eye, so pool over most of the conveyor.
    station = first_roller(getattr(g, 'loading_views', []), walk)
    if station is not None:
        g.log.append(('roller', g.steps, *station))
        return station
    turn = -1.41
    y = np.linspace(-0.92, 0.288, 121)
    x = np.arange(1.15, 2.9, 0.01)
    xy = np.array(np.meshgrid(x, y)).reshape(2, -1).T
    xyz = np.column_stack((walk[:2] + xy @ survey_basis(turn + walk[2]).T, np.full(len(xy), 0.75)))
    lines = []
    for e in getattr(g, 'loading_views', [])[:4]:
        u = e.project(xyz)
        img = cv2.remap(e.rgb, u.astype('f').reshape(len(y), len(x), 2), None, cv2.INTER_LINEAR).astype(float)
        good = (np.ptp(img, 2) < 31) & (img[:, :, 2] > 0.88 * img[:, :, 0])
        light = img.mean(2) * good
        bright = np.mean(light, 0)
        score = np.convolve(bright, np.ones(14) / 14, 'same')
        j = 16 + int(np.argmax(score[32:] - score[:-32] - 114 * np.abs(x[16:-16] - 1.97)))
        if score[j + 16] - score[j - 16] > 38.0 and score[j + 16] > 77.0:
            lines.append(x[j])
    if not lines:
        return
    depth = np.median(lines)
    g.log.append(('metal', g.steps, depth, len(lines)))
    return np.r_[survey_basis(turn) @ [depth + 0.461, -0.425], 0.797, turn, 0.83]


def first_roller(shots, walk):
    """A set of foreshortened parallel lines with a long front edge."""
    import cv2

    options = []
    axis = walk[2] - 0.5 * np.pi
    for e in shots[:4]:
        gray = cv2.cvtColor(e.rgb, cv2.COLOR_RGB2GRAY)
        lines = cv2.createLineSegmentDetector().detect(gray)[0]
        if lines is None:
            continue
        uv = lines[:, 0].reshape(-1, 2, 2)
        xy = (
            sight_unproject(uv[..., 0], uv[..., 1], 0.727, e.eye, e.r, e.pitch)[..., :2] - walk[:2]
        ) @ survey_basis(axis)
        v = xy[:, 1] - xy[:, 0]
        p = xy.mean(1)
        angle = (np.arctan2(-v[:, 0], v[:, 1]) + np.pi / 2) % np.pi - np.pi / 2
        length = np.linalg.norm(v, axis=1)
        pixels = np.linalg.norm(uv[:, 0] - uv[:, 1], axis=1)
        good = (
            (length > 0.56)
            & (length < 1.084)
            & (pixels > 89)
            & (abs(angle) < 0.46)
            & (p[:, 0] > 1.25)
            & (p[:, 0] < 2.32)
            & (abs(p[:, 1]) < 1.17)
        )
        for i in np.flatnonzero(good):
            B = survey_basis(angle[i])
            a, b = ((p - p[i]) @ B).T
            parallel = (abs(b) < 0.41) & (abs(angle - angle[i]) < 0.052) & (pixels > 32.0)
            count = np.count_nonzero(parallel & (a > 0.12) & (a < 1.43))
            prior = np.count_nonzero(parallel & (pixels > 92.0) & (length > 0.601) & (a < -0.072) & (a > -0.67))
            score = (
                min(pixels[i] / 159.0, 1.18)
                - abs(length[i] - 0.865) * 3.22
                - 0.26 * p[i, 0]
                - 0.475 * prior
                + 0.031 * min(5, count)
            )
            options.append((score, p[i], angle[i]))
    if not options:
        return
    score, mid, turn = max(options, key=lambda v: v[0])
    if score < 0.04:
        return
    rot = turn - np.pi * 0.5
    return np.r_[survey_basis(-np.pi * 0.5) @ mid + survey_basis(rot) @ [0.526, -0.088], 0.796, rot, score]


# Two-hand catch around the rounded shoulders of a small upright object.
def support_grip(g, p, u):
    x, z, inset, gap, press, lean, tilt, alt, roll, pitch, wrist, sp, th, tip, dg, curl, hook, draw, height = u
    active = (0, 1)
    b = g.b
    g.pad = servo_PAD
    q = action_folded()
    q[servo_ARM] = action_symmetric([-0.35, 0.46, -0.12, 0.21, -0.13, 0.0, 0.17])
    q[14] = tilt
    fingers = np.r_[sp, th, tip, -dg, -curl, -dg, -curl]
    closed, R = brace_alignment(0.0, roll=roll, pitch=pitch, wrist=wrist, fingers=fingers)
    f = closed.copy()
    f[:, 3:] *= hook
    q[servo_HAND] = f
    yield from g.compact_start(active, q, high=True)
    g.stage = 'reach'
    mid = p + np.r_[x, 0.0, z]
    warm = action_lateral(mid, 0.176) + [0.0, 0.0, 0.086]
    init = b.q.copy()
    q = b.aim(q, warm, R, active=active, tilt=(lean, 0.0), alt=alt, iters=32)
    b.q[:] = init
    yield from g.joints(q, 111, tilt=(lean, 0.0), alt=alt)
    g.stage = 'lower'
    yield from g.reach(action_lateral(mid, gap), R, 51, active)
    g.stage = 'grip'
    with_grip = action_lateral(mid, inset)
    F = -balance_SIDES[:, None] * np.r_[0.0, press, 0.0]
    yield from g.reach(with_grip, R, 57, active, force=F, grip=closed)
    yield from g.wait(18)
    g.stage = 'lift'
    up = with_grip + [draw, 0.0, height]
    yield from g.reach(up, R, 94, active, tilt=(0.064, 0.0), alt=0.746, waist=(0.0, 0.0, 0.131))
    yield from g.wait(68)
    return up, R


mitt_ROUND = (
    -0.033785,
    -0.03005,
    0.026934,
    0.157621,
    11.57523,
    0.458362,
    0.213612,
    0.720137,
    0.637793,
    0.370645,
    -0.092228,
    -0.496116,
    0.379081,
    0.069309,
    0.750501,
    0.73452,
    0.25474,
    -0.124381,
    0.34074,
)


def mitt_alongside(g):
    aim = softbody_aim
    g.reach_x = 0.481
    g.reach_y = 0.0
    g.geometric = None
    p = yield from aim(g)
    pos, R = yield from support_grip(g, p, mitt_ROUND)
    both = (0, 1)
    a = g.d.effects[0]
    span = np.linalg.norm(a.net[:2])
    height = a.exit[2] - 0.21
    heading = a.base[2]
    length = 0.657
    if g.ledge is not None:
        s, d, y, z, theta, lo, hi, *_ = g.ledge
        if s > 0.39 and abs(d - span + 0.10) < 0.319 and abs(theta - heading) < 0.62:
            length += np.clip(d - span + 0.10, -0.079, 0.088)
            height = z
            heading = 0.63 * theta + 0.37 * heading
    # Get the outside hip away from the bed before yawing toward the table.
    yield from g.loaded(both, [0.007, 0.173], 0.646, mass=0.16, swing=28, transfer=20, step=0.082, sway=0.736)

    def leg(x, y, turn):
        yield from g.loaded(
            both,
            [x, y],
            turn,
            swing=27,
            transfer=18,
            step=0.079,
            sway=0.741,
            T=0.304,
            height=0.032,
            maxturn=0.265,
            stiffness=0.948,
        )

    yield from leg(0.126, 0.157, 0.736)
    yield from leg(0.526, 0.018, 0.086)
    yield from g.wait(15, True)
    height = 0.764
    expose = stereo_expose
    spans = landedge_spans
    v = expose(g.b, g.ob, g.image, g.d.pitch)
    outlines = []
    for cross, theta, seg, score, extent in spans(v, 0.76):
        if cross or extent < 0.122 or score < 70:
            continue
        x, y = seg.mean(0)
        if 0.174 < x < 0.877 and abs(y) < 0.198:
            outlines.append((score + 93.0 * x, x, theta))
    if outlines:
        quality, edge, theta = max(outlines)
        depth = np.clip(edge - 0.272, -0.079, 0.346)
        g.log.append(('table_front', g.steps, edge, theta, depth))
        if abs(depth) > 0.039:
            yield from leg(depth, 0.0, np.clip(theta, -0.22, 0.22))
    yield from g.wait(14)
    g.log.append(('bedside', g.steps, length, heading, height))
    g.stage = 'deliver'
    dest = pos + np.r_[0.534, -0.055, height + 0.176] - pos.mean(0)
    yield from g.reach(dest, R, 86, both, tilt=(0.15, 0.0), waist=(0.0, 0.0, 0.149))
    yield from g.wait(9)
    g.stage = 'release'
    apart = dest + balance_SIDES[:, None] * np.r_[0.0, 0.128, 0.0]
    yield from g.reach(apart, R, 39, both, force=np.zeros((2, 3)))
    yield from g.reach(apart + [-0.128, 0.0, 0.085], R, 81, both, tilt=(0.057, 0.0))
    yield from g.wait(73)


# Estimate an open approach beside stacked goods using the floor paint.
def slabs(e):
    r, g, b = e.rgb.astype('f').transpose(2, 0, 1)
    yellow = (r > 47) & (r > 0.92 * g) & (g > 0.638 * r) & (g > 2.25 * b + 5)
    n, label, stats, _ = cv2.connectedComponentsWithStats(yellow.astype('B'))
    for i, (u, v, w, a, mass) in enumerate(stats):
        if not i or mass < 225 or v + a < 211:
            continue
        y, x = np.nonzero(label == i)
        plane = sight_unproject(x, y, 0.002, e.eye, e.r, e.pitch)[:, :2]
        pts = plane[(abs(plane) < 3.5).all(1)]
        if len(pts) < 175:
            continue
        center, (dx, dy), phi = cv2.minAreaRect(pts.astype('f'))
        if dy > dx:
            dx, dy, phi = dy, dx, phi - 90.0
        if abs(dx - 0.79) > 0.043 or abs(dy - 0.637) > 0.048 or abs(phi) > 49.0:
            continue
        angle = np.deg2rad(phi)
        B = survey_basis(angle)
        c = np.asarray(center)
        low = c - B @ [0.96 * dx, 1.045 * dy]
        p = np.mgrid[-0.14:0.15:0.03, -0.14:0.15:0.03].reshape(2, -1).T
        u = e.project(np.column_stack((p + low, np.full(len(p), 0.54))))
        x, y = np.rint(u).astype(int).T
        inside = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
        if not inside.any():
            continue
        x, y = x[inside], y[inside]
        seen = (r[y, x] > 1.1 * g[y, x]) & (g[y, x] > 1.16 * b[y, x]) & (r[y, x] > 21.0)
        if seen.mean() < 0.214:
            continue
        # The hands approach on a diagonal between the trolley and the tall stack.
        point = c - B @ [0.478 * dx, 1.066 * dy]
        strength = (
            0.746 + 0.161 * seen.mean() + 0.071 * inside.mean() - 2.4 * abs(dx - 0.792) - 2.0 * abs(dy - 0.638)
        )
        yield np.r_[point, 0.804, angle - 0.974, strength]


def floorline_approach(views, prior):
    rows = [r for e in views for r in slabs(e) if np.linalg.norm(r[:2] - prior[:2]) < 2.25]
    if not rows:
        return
    a = max(rows, key=lambda r: r[-1]).copy()
    close = [v for v in rows if np.linalg.norm(a[:2] - v[:2]) < 0.08]
    if len(close) > 1:
        a = np.mean(close, 0)
        a[-1] = min(0.999, a[-1] + 0.07)
    return a


# Position error in hand and forearm during slow, bimanual placement.
def read(g):
    b = g.b
    plan = b.tools(g.pad)[0]
    s = b.measure(g.ob)
    actual = b.tools(g.pad, s)[0]
    # Relative to the body, independent of floor tilt and residual yaw.
    R = b.d.xmat[1].reshape(3, 3) @ s.xmat[1].reshape(3, 3).T
    residual = (actual - s.qpos[:3]) @ R.T - plan + b.d.qpos[:3]
    err = actual - plan
    arm = b.q[servo_ARM] - g.ob[servo_ARM]
    return np.r_[
        residual.mean(0),
        err.mean(0),
        residual[:, 2],
        arm[:, :4].mean(0),
        np.linalg.norm(arm[:, :4]),
        plan.mean(0),
        g.ob[-3:],
    ]


def seating_put(g, active, local, grip, ang, rot, duration, v, feedback=True):
    (
        x,
        y,
        z,
        pitch,
        lean,
        bend,
        pre,
        up,
        reach,
        effort,
        open_by,
        press,
        speed,
        pull,
        yaw,
        roll,
        extra,
        lower,
        relax,
        pause,
    ) = v
    g.stage = 'deliver'
    target = np.r_[x, y, np.clip(local[2] + z, 0.715, 1.104)]
    R = (
        servo_exp(np.r_[0.0, pitch, yaw])
        @ rot
        @ np.stack([servo_exp(np.r_[s * roll, 0.0, 0.0]) for s in balance_SIDES])
    )
    over = target + [pre, 0.0, up]
    duration1 = int(78 * speed)
    duration2 = int(72 * speed)
    f = g.force.copy() * effort
    f[:, 2] += extra
    # Make the forward reach before opening the grasp.
    yield from g.reach(
        action_lateral(over, grip, ang),
        R,
        duration1,
        active,
        tilt=(lean, 0.0),
        waist=[yaw * 0.64, 0.0, bend],
        force=f,
    )
    end = target.copy()
    end[0] += 0.45 * reach
    loss = f.copy()
    loss[:, 2] += lower
    loss[:, 1] *= relax
    recent = []
    stop = False
    for i, cmd in enumerate(
        g.reach(
            action_lateral(end, grip + press, ang), R, duration2, active, tilt=(lean + 0.017, 0.0), force=loss
        )
    ):
        yield cmd
        if feedback and i >= duration2 * 0.40:
            residual = read(g)
            recent.append(residual)
            # At low speed a bilateral upward reaction means a load or finger has met resistance.
            if len(recent) >= 6 and end[2] < g.b.tools(g.pad)[0][:, 2].mean() < end[2] + 0.059:
                sample = np.array(recent[-6:])
                gap = np.median(sample[:, 6:8], axis=0)
                stop = bool(min(gap) > 0.0022 and max(gap) > 0.0051 and abs(gap[0] - gap[1]) < 0.018)
                if stop:
                    g.log.append(('seat', g.steps, *gap, i))
                    break
    # Let both arms unload gently before opening.
    hold = g.b.tools(g.pad)[0].mean(0).copy()
    if stop:
        target[2] = hold[2] + 0.003
        target[:2] = hold[:2]
    yield from g.wait(int(pause))
    g.stage = 'release'
    take = target + [reach, 0.0, 0.015]
    yield from g.reach(
        action_lateral(take, grip + open_by, ang),
        R,
        int(54 * speed),
        active,
        force=np.zeros((2, 3)),
        com=servo_STAND[3],
    )
    yield from g.wait(13)
    g.stage = 'withdraw'
    yield from g.reach(
        action_lateral(target + [-0.187, 0.0, pull], grip + open_by + 0.018, ang),
        R,
        72,
        active,
        tilt=(0.087, 0.0),
        waist=[0.0, 0.0, 0.109],
    )
    if g.destination == 'rack':
        # At a recessed slot a fingertip may be brushing the carton long
        # after most of the weight has settled. Free both knuckles.
        ax, az, wider, straight = getattr(g, 'away_motion', (0.254, 0.101, 0.021, 0.0))
        if ax:
            dest = action_lateral(target + [-ax, 0.0, az], grip + open_by + wider, ang)
            yield from g.reach(dest, R, 74, active, tilt=(straight, 0.0), waist=[0.0, 0.0, 0.056])
    yield from g.wait(79)


SHELF = (
    0.537642,
    -0.156623,
    0.060374,
    -0.838286,
    0.235141,
    0.056663,
    -0.061783,
    0.060886,
    0.012173,
    0.978817,
    0.105958,
    -0.006044,
    0.737924,
    0.03541,
    0.064839,
    0.038819,
    -1.155787,
    0.310737,
    1.107101,
    28.239268,
)
WIDE = (
    0.491517,
    -0.169989,
    0.088621,
    -0.422012,
    0.148644,
    0.071148,
    -0.103416,
    0.091601,
    0.092128,
    1.200786,
    0.089438,
    -0.013641,
    0.982255,
    0.06955,
    -0.103472,
    -0.151472,
    2.576474,
    -6.348764,
    0.725408,
    21.142264,
)
BELT = (
    0.563892,
    0.084811,
    0.014166,
    -0.484327,
    0.182463,
    0.270267,
    -0.033385,
    0.178792,
    0.015908,
    0.819081,
    0.152579,
    0.012477,
    0.920411,
    -0.022706,
    -0.068756,
    -0.005143,
    -3.676465,
    -5.074345,
    0.811429,
    38.408283,
)
RACK = (
    0.45,
    -0.145,
    0.023,
    -0.612,
    0.235141,
    0.056663,
    -0.061783,
    0.060886,
    0.023,
    0.978817,
    0.105958,
    -0.006044,
    0.737924,
    0.03541,
    0.064839,
    0.038819,
    -1.155787,
    0.310737,
    1.107101,
    28.239268,
)


def seating_variant(g):
    if g.destination == 'conveyor':
        return BELT
    if g.destination == 'rack':
        settings = getattr(g, 'lip_motion', None)
        if settings is not None:
            return (*settings, *RACK[len(settings) :])
        # The painted strip at the right post is visible only in a wider berth.
        im = g.image
        if im is not None:
            r, t, b = im[:360, 410:].astype(int).transpose(2, 0, 1)
            n = np.count_nonzero((r > 110) & (t > 0.71 * r) & (b < 0.48 * t) & (r > 1.65 * b))
            g.log.append(('strip', g.steps, n))
            if n > 530:
                return (RACK[0], -0.027, *RACK[2:])
        seen = getattr(g, 'observed_place', None)
        # With a longer visual projection, pull back before unloading so that
        # the leading edge does not touch the back rail and rock on release.
        if seen is not None and seen[0] > 0.325 and seen[1] > 0.0:
            return (0.408, -0.201, *RACK[2:])
        if seen is not None and seen[0] > 0.325 and seen[1] > -0.115:
            return (0.420, -0.130, *RACK[2:])
        return RACK
    if g.destination == 'shelf':
        if g.room is not None and g.room[0] < -0.04:
            # A head-on approach to the far post leaves little space for
            # lateral drift of the trailing corner.
            if g.room[0] < -2.226 and g.room[1] < 0.521:
                return (WIDE[0], -0.112, *WIDE[2:])
            return WIDE
        return SHELF


# Move a hand from the face to the lower edge of a bulky load.
def scoop_pivot_under(
    g,
    p,
    yaw,
    w,
    dx=0.0,
    depth=0.074,
    inset=0.029,
    lean=0.127,
    turn=0.0,
    roll=0.04,
    thumb=0.7,
    splay=0.0,
    curl=0.7,
    bend=0.75,
    tip=1.2,
    entry=0.14,
    press=23.0,
    pull=0.061,
    rise=0.123,
    sweep=1.23,
    under=0.061,
    bump=-0.013,
    angle=0.0,
    toe=0.0,
    nudge=0.0,
    steady=13.0,
    up=4.0,
):
    center, gap, lift, R = yield from thread(
        g,
        p,
        yaw,
        w,
        dx=dx,
        dz=-depth,
        shift=0.054,
        inset=inset,
        spread=0.057,
        press=press,
        lean=lean,
        bend=0.155,
        entry=entry,
        raise_by=rise,
        take=pull,
        curve=bend,
        roll=roll,
        turn=turn,
        bend_tip=tip,
        lead=bend,
        lead_tip=tip,
        saddle=splay,
        base=thumb,
        tip=curl,
    )
    g.stage = 'wrap'
    B = balance_yawmat(yaw)
    mid = lift.mean(0) + B @ [nudge, 0.0, bump]
    F = -balance_SIDES[:, None] * steady * B[:, 1] + np.r_[0.0, 0.0, up]
    gap = w - under
    _, R = brace_alignment(yaw, roll=-sweep, pitch=angle, wrist=toe)
    yield from g.reach(action_lateral(mid, gap, yaw), R, 60, (0, 1), force=F)
    yield from g.wait(15)
    g.carry_R = R
    g.stage = 'hold'
    g.drawer_extract = True
    return gap


# Set a box down with wrist rotation during extension, then withdraw both arms.
unloading_SLOT = (
    0.507577,
    -0.048607,
    0.079627,
    -0.762418,
    0.158584,
    0.261286,
    0.004716,
    0.082881,
    0.096992,
    0.804044,
    0.115016,
    -0.016504,
    0.990048,
    0.046307,
    -0.11924,
)


unloading_PILE = (
    0.426,
    -0.071,
    -0.029,
    -0.29,
    0.19,
    0.11,
    -0.015,
    0.071,
    0.022,
    1.111,
    0.132,
    -0.006,
    0.86,
    0.046,
    0.019,
)


def unloading_deliver(g, active, local, grip, ang, rot, duration, v):
    x, y, z, pitch, lean, bend, pre, up, reach, effort, open_by, press, speed, pull, yaw = v
    g.stage = 'deliver'
    target = np.r_[x, y, np.clip(local[2] + z, 0.773, 1.168)]
    R = servo_exp(np.r_[0.0, pitch, yaw]) @ rot
    over = target + [pre, 0.0, up]
    yield from g.reach(
        action_lateral(over, grip, ang),
        R,
        int(64 * speed),
        active,
        tilt=(lean, 0.0),
        waist=[0.0, 0.0, bend],
        force=g.force * effort,
    )
    end = target.copy()
    end[0] += 0.4 * reach
    yield from g.reach(
        action_lateral(end, grip + press * 0.154, ang), R, int(45 * speed), active, tilt=(lean + 0.017, 0.0)
    )
    g.stage = 'release'
    yield from g.reach(
        action_lateral(target + [reach, 0.0, press], grip + open_by, ang),
        R,
        int(41 * speed),
        active,
        force=np.zeros((2, 3)),
        com=servo_STAND[3],
    )
    yield from g.wait(9)
    g.stage = 'withdraw'
    yield from g.reach(
        action_lateral(target + [-0.187, 0.0, pull], grip + open_by + 0.012, ang),
        R,
        61,
        active,
        tilt=(0.087, 0.0),
    )
    yield from g.wait(71)


# Carry a tall article to open space on a labelled shelf.
def trim(v, distance):
    # The horizontal contrast on the upper side of a price rail. Use the
    # expected tier height and require darkness below, not a line on the floor.
    gray = cv2.cvtColor(v.rgb, cv2.COLOR_RGB2GRAY)
    seg = cv2.createLineSegmentDetector().detect(gray)[0]
    if seg is None:
        return
    u = seg[:, 0].reshape(-1, 2, 2)
    p = sight_unproject(u[..., 0], u[..., 1], 0.667, v.eye, v.r, v.pitch)[..., :2]
    b = p[:, 1] - p[:, 0]
    theta = (np.arctan2(-b[:, 0], b[:, 1]) + np.pi / 2) % np.pi - np.pi / 2
    span = np.linalg.norm(b, axis=1)
    norm = np.stack((np.cos(theta), np.sin(theta)), 1)
    length = np.linalg.norm(u[:, 1] - u[:, 0], axis=1)
    x = (p[:, 0] * norm).sum(1)
    good = (length > 53) & (span > 0.22) & (abs(theta) < 0.57) & (abs(x - distance) < 0.59) & (x > 0.21)
    if not np.any(good):
        return
    sample = (
        u[good, 0, None] + (u[good, 1, None] - u[good, 0, None]) * np.linspace(0.035, 0.965, 37)[None, :, None]
    )

    def at(y):
        return cv2.remap(gray, (sample + [0.0, y]).astype('f'), None, cv2.INTER_LINEAR).astype(float)

    hi = at(-4)
    lo = at(3.0)
    contrast = np.median((hi - lo) / (hi + lo + 19.0), 1)
    score = (
        contrast
        + 0.36 * np.minimum(length[good] / 193.0, 1.1)
        - 0.33 * abs(x[good] - distance)
        - 0.4 * abs(theta[good])
    )
    i = int(score.argmax())
    if score[i] < 0.16:
        # In textured light the dark price strip often splits into tags.
        # Pair a short piece of the top edge with the longer bottom edge.
        ends = (p * np.stack((-norm[:, 1], norm[:, 0]), 1)[:, None, :]).sum(2)
        pairs = []
        for lower in np.flatnonzero(good & (x > distance - 0.46)):
            lo, hi = sorted(ends[lower])
            options = (
                (abs(theta - theta[lower]) < 0.056)
                & (length > 28)
                & (span > 0.125)
                & (ends.mean(1) > lo - 0.24)
                & (ends.mean(1) < hi + 0.24)
            )
            for upper in np.flatnonzero(options):
                width = (p[upper].mean(0) @ norm[lower]) - x[lower]
                if not 0.073 < width < 0.204:
                    continue
                residual = abs(width - 0.132) + 2.6 * abs(theta[lower] - theta[upper])
                cost = residual - 0.08 * min(1.0, span[lower] / 0.38) + 0.155 * abs(x[upper] - distance)
                pairs.append((cost, lower, upper))
        if not pairs:
            return
        cost, k, j = min(pairs)
        a = 0.51 * theta[k] + 0.49 * theta[j]
        point = p[j] @ survey_basis(a)
        if cost > 0.105:
            return
        return point[:, 0].mean(), point[:, 1].max(), a, 0.16 - cost
    j = np.flatnonzero(good)[i]
    end = max(p[j] @ survey_basis(theta[j])[:, 1])
    return x[j], end, theta[j], score[i]


def merchandise_landing(g, h):
    view = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    line = trim(view, 1.75)
    if line is None:
        return
    x, left, a, grade = line
    # Bound the lateral excursion if the upright is out of the frame.
    y = np.clip(left - 0.44, -1.04, -0.209)
    g.log.append(('ticket', g.steps, x, left, a, grade, y))
    return np.r_[survey_basis(a) @ [x + 0.155, y], 0.815], a


# Find an exposed member of a row from aligned bands in an RGB image.
def leading_stripes(e, z):
    r, g, b = cv2.split(e.rgb.astype('f'))
    mask = (r > 28) & (r > 1.73 * g + 8) & (r > 1.53 * b + 8)
    mask = cv2.morphologyEx(mask.astype('B'), cv2.MORPH_CLOSE, np.ones((5, 4), 'B'))
    n, idx, stat, c = cv2.connectedComponentsWithStats(mask)
    labels = []
    for j in np.argsort(-stat[:, 4])[:40]:
        if not j:
            continue
        x, y, w, h, num = stat[j]
        if num < 79 or num > 18071 or h > 2.05 * w or w > 3.3 * h:
            continue
        u, v = c[j]
        a = sight_unproject(u, v, z, e.eye, e.r, e.pitch)
        if not 0.152 < a[0] < 1.49:
            continue
        f = sight_axes(e.r, e.pitch)[1]
        scale = np.linalg.norm(a - e.eye) / f
        if 0.044 < scale * w < 0.185 and 0.019 < scale * h < 0.155:
            labels.append([*a, scale * w, scale * h, u, v])
    return np.array(labels).reshape(-1, 7)


def exposed(e, z):
    # Use the signed gap of a bottle relative to the line through its neighbours.
    # Yawing the torso changes the image ordering, but not this metric.
    q = leading_stripes(e, z)
    options = []
    for j, a in enumerate(q):
        diff = q[:, :2] - a[:2]
        lengths = np.linalg.norm(diff, axis=1)
        possible = np.where((lengths > 0.135) & (lengths < 0.304))[0]
        for i in possible:
            for k in possible:
                if q[i, 1] <= q[k, 1]:
                    continue
                p, b = q[i, :2], q[k, :2]
                axis = p - b
                width = np.linalg.norm(axis)
                if not 0.302 < width < 0.526:
                    continue
                axis /= width
                front = np.r_[axis[1], -axis[0]]
                if front[0] < 0.553:
                    continue
                away = 0.5 * (p + b) - a[:2]
                gap = away @ front
                bias = abs(away @ axis)
                if not 0.020 < gap < 0.095 or bias > 0.055:
                    continue
                x = np.r_[*a[:2], gap, width, bias]
                price = abs(gap - 0.051) * 13 + abs(width - 0.404) * 4.7 + bias * 9.6
                price += abs(a[3] - 0.084) * 4.4 + abs(a[4] - 0.071) * 4.6
                if price < 1.24:
                    options.append((1.24 - price, a, front, x))
    return sorted(options, key=lambda x: -x[0])


def leading_select(pair, guess, d):
    z = d.rel[2] + 0.039
    groups = [exposed(e, z) for e in pair]
    candidates = []
    for j, group in enumerate(groups):
        for quality, a, normal, detail in group:
            c = a[:2]
            distance = np.linalg.norm(c - guess[:2])
            if distance > 0.54:
                continue
            matched = [(level, p) for level, p, _, _ in groups[1 - j] if np.linalg.norm(c - p[:2]) < 0.044]
            if matched:
                level, p = matched[0]
                quality += 0.36 + 0.47 * level
                c = 0.5 * (c + p[:2])
            cost = quality - 0.576 * distance
            if cost > 0.435:
                candidates.append((cost, np.r_[c + 0.014 * normal, d.rel[2] + 0.002], detail))
    return max(candidates, key=lambda item: item[0]) if candidates else None


# Near face of a narrow vertical file above the shelf.
def line(e, p, z):
    r, g, b = e.rgb.astype('f').transpose(2, 0, 1)
    mask = (b > 1.11 * g) & (b > 1.44 * r + 2) & (b > 5) & (r < 96) & (b < 213)
    cnt, ix, stats, centers = cv2.connectedComponentsWithStats(mask.astype('B'))
    best = -1.0
    item = None
    for j in np.argsort(-stats[:, 4])[:15]:
        if not j or stats[j, 4] < 145:
            continue
        v, u = np.nonzero(ix == j)
        xy = sight_unproject(u, v, z, e.eye, e.r, e.pitch)[:, :2]
        x = np.percentile(xy[:, 0], 1.2)
        if not 0.176 < x < 0.712:
            continue
        front = xy[xy[:, 0] < x + 0.023]
        if len(front) < 24:
            continue
        l, h = np.percentile(front[:, 1], [4, 96])
        if h - l < 0.009 or h - l > 0.116:
            continue
        y = 0.5 * (l + h)
        merit = (
            min(1.0, np.sqrt(len(v) / 940.0))
            - 1.33 * np.linalg.norm(p[:2] - [x, y])
            - abs((h - l) - 0.041) * 4.4
        )
        if merit > best:
            best = merit
            item = np.r_[x + 0.014, y, z + 0.142, merit]
    return item


def spine_edge(views, p, level):
    pts = [line(e, p, level - 0.14) for e in views]
    valid = [q for q in pts if q is not None and q[3] > 0.13]
    if not valid:
        return
    if len(valid) == 2 and np.linalg.norm(valid[0][:2] - valid[1][:2]) > 0.073:
        return
    return np.mean(valid, axis=0)


# Reacquire a failed aperture grasp based only on hand opposition and fresh camera views.
def inspect(g, d, k, previous):
    recompose = sequence_goals_recompose
    detect, points = recess_detect, stereo_points
    yield from recompose(g)
    g.stage = 'recheck'
    p = previous.copy()
    if k == 'round':
        p[2] = round(float(d.rel[2]) - 0.010, 3)
    if k == 'label':
        p[2] = d.rel[2] - 0.021
    pair = yield from g.scan(p, angle=0.252, slope=-0.038)
    if k == 'round':
        seek = scoopfruit_seek
        c = seek(pair, p)
        if c is None:
            return
        return c + [0.002, -0.016, -0.003]
    if k == 'spine':
        edge = spine_edge
        c = edge(pair, p, d.rel[2])
        if c is None:
            return
        return c[:3] + [-0.004, 0.006, -0.001]
    c = detect(points(*pair, p, extent=0.346), k, p)
    if c is None or c[0] < 0.30 or abs(c[1][2] - p[2]) > 0.069:
        return
    return c[1]


def regain_second(g, d, p, grip):
    shape, insert = recess_shape, recess_insert
    k = shape(d)
    g.log.append(('empty_closure', g.steps, k))
    if g.steps > (7040 if k == 'spine' else 5310):
        return
    aim = yield from inspect(g, d, k, p)
    if aim is None:
        return
    dest = {'round': [0.432, -0.16], 'label': [0.535, -0.119], 'spine': [0.44, -0.16]}
    delta = aim[:2] - dest[k]
    if abs(delta[0]) > 0.166 or abs(delta[1]) > 0.31:
        return
    if abs(delta[0]) > 0.052 or abs(delta[1]) > 0.101:
        moved = yield from g.walk_to(delta, 0.0)
        aim[:2] -= moved[:2]
        aim = yield from inspect(g, d, k, aim)
        if aim is None:
            return
    g.log.append(('recover', g.steps, k, *aim))
    if k == 'label':
        aim += np.r_[0.007, -0.006, 0.011]
    if k == 'round':
        aim += np.r_[-0.004, 0.004, 0.001]
        curl = scoopfruit_curl
        resistance = gripfeedback_resistance
        q, V = yield from curl(g, aim, grip)
        return q, V, resistance(g, d.active[0])
    return (yield from insert(g, d, aim, grip))


# Take a narrow folder out along its shelf before elevating it.
def crease_draw(g, d, p, v):
    h = d.active[0]
    s = balance_SIDES[h]
    (
        x,
        y,
        z,
        yaw,
        bank,
        tip,
        lean,
        waist,
        bend,
        alt,
        spread,
        spread2,
        thumb,
        curl,
        fold,
        strong,
        drive,
        delta,
        up,
        dist,
        dy,
        dz,
        turn,
        tilt,
        roll,
        high,
        spin,
        spin2,
        spin3,
        depth,
        side,
    ) = v
    R = balance_yawmat(-s * yaw) @ d.hand[h] @ servo_exp(np.r_[-s * bank, tip, 0.0])
    anchor = p + [x, -s * y, z]
    op = np.r_[spread, spread2, 0.01, 0.0, 0.0, 0.0, 0.0] * s
    close = servo_TUCKED[h] * fold
    close[:3] = np.r_[thumb, curl, strong] * s
    yield from g.upper(
        h,
        anchor,
        R,
        displace=[-0.117, 0.0, up],
        opened=op,
        alt=alt,
        lean=lean,
        waist=[-s * waist, 0.0, bend],
        clear=False,
    )
    yield from g.grip(h, anchor, R, bias=[drive, -s * delta, 0.0], close=close)
    anchor += np.r_[drive, -s * delta, 0.0]
    g.stage = 'extract'
    mid = anchor + [-dist, -s * dy, dz]
    A = balance_yawmat(-s * turn) @ R @ servo_exp(np.r_[-s * roll, tilt, 0.0])
    yield from g.move_tool(h, mid, A, 88, tilt=[0.174, 0.0], waist=[0.025, 0.0, 0.074], alt=0.729)
    g.stage = 'clear'
    end = np.r_[depth, s * side, high]
    B = A @ servo_exp(np.r_[-s * spin, spin2, -s * spin3])
    yield from g.move_tool(h, end, B, 95, tilt=[0.043, 0.0], waist=[-0.125 * s, 0.0, 0.113], alt=0.746)
    yield from g.wait(76)
    g.hoisted = end
    return anchor, R


# Catch a round object from a low, height-limited aperture and tilt it into the palm.
SUPPORT = (
    -1.668883,
    -0.463939,
    -0.324793,
    0.274952,
    -0.046597,
    0.470969,
    1.127513,
    0.678522,
    0.818474,
    0.820208,
)


def scoopfruit_curl(g, p, w):
    h = g.d.active[0]
    s = balance_SIDES[h]
    (
        x,
        y,
        z,
        phi,
        alpha,
        beta,
        lean,
        pivot,
        pitch,
        alt,
        op,
        sp,
        thumb,
        fold,
        tip,
        dx,
        dy,
        dz,
        ht,
        dist,
        roll,
        yaw,
        up,
    ) = w
    V = balance_yawmat(phi) @ Rotation.from_euler('YX', [alpha, -beta]).as_matrix()
    q = p + np.r_[x, y, z]
    before = np.r_[op, sp, 0.0, 0.0, 0.0, 0.0, 0.0] * s
    after = np.r_[0.0, thumb, tip, -fold, -min(1.65, fold * 1.54), -fold, -min(1.65, fold * 1.54)] * s
    yield from g.upper(
        h,
        q,
        V,
        opened=before,
        alt=alt,
        lean=lean,
        waist=[pivot, 0.0, pitch],
        displace=[-0.085, 0.0, ht],
        clear=False,
    )
    yield from g.grip(h, q, V, close=after, bias=[dx, dy, dz])
    g.stage = 'extract'
    r = q + np.r_[dx, dy, dz]
    c = r + np.r_[-dist, 0.0, up]
    A = balance_yawmat(yaw) @ V @ servo_exp(np.r_[roll, -0.193, 0.0])
    yield from g.move_tool(h, c, A, 85, tilt=(0.228, 0.0), alt=0.72, waist=(0.0, 0.0, 0.13))
    end = np.r_[0.236, -0.212, 0.872]
    hold = None
    mode = getattr(g, 'cupping', SUPPORT)
    if mode is not None:
        spin, roll1, tilt, yaw, thumb0, thumb1, tip1, pad, f1, m1 = mode
        A = balance_yawmat(yaw) @ servo_exp(np.r_[0.0, tilt, 0.0]) @ A @ servo_exp(np.r_[spin, roll1, 0.0])
        hold = np.r_[thumb0, thumb1, tip1, -pad, -f1, -pad, -m1] * s
    yield from g.move_tool(h, end, A, 74, grip=hold, tilt=(0.066, 0.0), alt=0.746, waist=(0.06, 0.0, 0.116))
    yield from g.wait(61)
    g.hoisted = end
    return r, A


def traceone(e, expected, stop=0.30):
    R, G, B = cv2.split(e.rgb.astype(np.int16))
    red = (R > 16) & (R > 1.21 * G + 4) & (R > 1.28 * B + 8) & (R - G > 9)
    contours = cv2.findContours(
        cv2.morphologyEx(red.astype('B'), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )[0]
    A, f = sight_axes(e.r, e.pitch)
    for row in contours:
        area = cv2.contourArea(row)
        if len(row) < 32 or area < 130 or area > 18723:
            continue
        uv = row[:, 0]
        V = np.c_[uv - [319.5, 239.5], np.full(len(uv), f)] @ A.T
        ray = V / np.linalg.norm(V, axis=1, keepdims=True)
        n = len(uv)
        # Consecutive angles are much less informative than widely separated rays.
        start = np.arange(0, n, max(1, n // 61))
        cross = np.cross(ray[start] - ray[(start + n // 3) % n], ray[start] - ray[(start + 2 * n // 3) % n])
        m = np.linalg.norm(cross, axis=1)
        direction = cross / np.maximum(m[:, None], 1e-11)
        direction *= np.sign(direction @ ray.mean(0))[:, None]
        dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (direction @ ray.T)))
        radius = dist[np.arange(len(start)), start]
        # Iteratively refit the best consensus on the silhouette.
        residual = abs(dist - radius[:, None])
        score = np.mean(np.maximum(0.0, 1.0 - (residual / 0.006) ** 2), axis=1)
        k = np.argmax(score)
        if score[k] < 0.30:
            continue
        d = direction[k]
        r = radius[k]
        for _ in range(2):
            err = np.linalg.norm(ray - d, axis=1)
            keep = abs(err - r) < 0.005
            u = ray[keep]
            if len(u) < 20:
                break
            center = u.mean(0)
            cov = (u - center).T @ (u - center)
            w, v = np.linalg.eigh(cov)
            d = v[:, 0] * np.sign(center @ v[:, 0])
            r = np.median(np.linalg.norm(u - d, axis=1))
        if d[2] > -0.23 or not 0.021 < r < 0.149:
            continue
        span = (expected[2] - e.eye[2]) / d[2]
        q = e.eye + span * d
        if np.linalg.norm(q - expected) < stop and 0.026 < r * span < 0.079:
            yield d, r, score[k], q, r * span


def scoopfruit_seek(views, p):
    groups = [list(traceone(e, p)) for e in views]
    pred = []
    for e, group in zip(views, groups):
        for d, r, w, q, rho in group:
            penalty = np.linalg.norm(q - p) + 4.5 * abs(rho - 0.046) - 0.24 * w
            pred.append((penalty, q))
    if not pred:
        return
    return min(pred, key=lambda x: x[0])[1]


# Estimate the outer deck when the inner tray and cart have a similar finish.
def deck(v, height=0.698):
    a, scale = bed_plane(v, height)
    r, g, b = [c.astype('f') for c in cv2.split(a)]
    blue = ((b > 16) & (r < 0.74 * b) & (g < 0.95 * b) & (g > 0.88 * r) & (b - r > 7)).astype('B')
    mask = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((11, 11), 'B'))
    masks = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    opt = []
    for edge in masks:
        area = cv2.contourArea(edge) / scale**2
        if area < 0.142 or area > 0.94:
            continue
        (x, y), (w, h), d = cv2.minAreaRect(edge)
        w /= scale
        h /= scale
        width, length = sorted((w, h))
        if not 0.36 < width < 0.855 or length < 0.573 or length > 1.26:
            continue
        pos = uv2xy((x, y), scale)
        if not 0.136 < pos[0] < 1.126:
            continue
        phi = np.deg2rad(-d + 90 * (w > h))
        if phi > np.pi * 0.5:
            phi -= np.pi
        # Fit position to the far side when the near caster is also blue.
        Q = bed_turn(phi)
        z = uv2xy(edge[:, 0], scale) @ Q
        lo, hi = np.percentile(z, [2.0, 98.0], axis=0)
        mid = pos @ Q
        if length > 1.01:
            mid[0] += np.sign(mid[0]) * 0.36 * (length - 0.932)
        pos = Q @ mid
        fill = area / (w * h)
        grade = 0.8 + 0.51 * min(1.0, fill) - 1.95 * abs(width - 0.656) - 1.1 * abs(length - 0.922)
        opt.append((float(grade), pos, float(phi), width, length))
    if opt:
        return max(opt, key=lambda e: e[0])


def binview_center(views):
    values = [q for v in views if (q := deck(v)) is not None and q[0] > 0.46]
    if not values:
        return
    q, p, phi, w, l = max(values, key=lambda e: e[0])
    p = p.copy()
    for s, z, angle, a, b in values:
        if np.linalg.norm(z - p) < 0.14:
            p = 0.78 * p + 0.22 * z
    return p, phi, q


def binview_pour(g, h, U, kind, frame):
    inspect_area = touchdown_inspect_area
    v = stereo_expose(g.b, g.ob, g.image, g.d.pitch)
    prior = binview_center([v])
    if prior is None:
        return False
    p0, r0, t0, q0 = yield from inspect_area(g, h, -0.33, -0.086, 0.02, 72, -0.044, 0.112, -0.002)
    x, phi, q = binview_center([v, stereo_expose(g.b, g.ob, g.image, g.d.pitch)])
    g.log.append(('deck', g.steps, *x, phi, q))
    square = abs(phi) < 0.255 and abs(x[1]) < 0.286
    normal = abs(np.cos(phi))
    # Leave the leading ankle and the hand outside the projecting frame.
    reach = 0.614 + 0.054 * normal
    side = -0.163
    yaw = np.clip(np.arctan2(x[1] - side, x[0]) * 0.56, -0.41, 0.41)
    step = x - bed_turn(yaw) @ np.r_[reach, side]
    if np.linalg.norm(step) > 0.047 or abs(yaw) > 0.094:
        step = np.clip(step, [-0.286, -0.395], [0.41, 0.418])
        yield from g.move_tool(h, p0, r0, 57, tilt=t0, waist=q0)
        yield from g.loaded(
            (h,),
            step,
            yaw,
            sway=0.746,
            step=0.083,
            stiffness=0.957,
            mass=0.0,
            pause=19,
            swing=25,
            transfer=17,
            height=0.033,
            T=0.301,
            maxturn=0.24,
            init=23,
            end=30,
            ramp=18,
        )
        x = bed_turn(-yaw) @ (x - step)
        phi -= yaw
        yield from g.wait(18, True)
        other = binview_center([stereo_expose(g.b, g.ob, g.image, g.d.pitch)])
        if other is not None and np.linalg.norm(other[0] - x) < 0.112:
            x = 0.27 * x + 0.73 * other[0]
    p = np.r_[np.clip(x + [0.003, -0.007], [0.394, -0.30], [0.701, -0.052]), 0.957]
    if kind == 'bridge':
        p[1] -= 0.014
    # Keep some rolling angle when turning back over the tray.
    wide = kind == 'bridge' and getattr(g, 'track_count', 0) == 0
    default = (
        (0.066, 0.02, 0.0, 0.50, 0.025, 0.073, -0.034, 107)
        if wide
        else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 116)
    )
    if wide and square:
        default = (0.066, 0.048, 0.0, 0.30, 0.025, 0.073, -0.034, 107)
    if kind == 'hub' and p[1] < -0.18:
        # An outward wrist twist during lift often shakes a small hub out.
        # Roll halfway back first, keeping the fingers over the near edge.
        default = (0.061, 0.052, 0.0, 0.51, 0.041, 0.045, -0.035, 103)
    dx, dy, dz, swivel, lean, waist, height, ticks = getattr(g, 'deck_motion', default)
    p += np.r_[dx, dy, dz]
    if swivel:
        blend = action_blend
        U = blend(U, g.b.tools(g.pad)[1][h].copy(), swivel)
    g.log.append(('loft', g.steps, *p))
    g.last_center = p.copy()
    g.stage = 'deliver'
    direction = np.clip((p[1] + 0.164) * 1.18 + 0.166, -0.182, 0.39)
    top = p.copy()
    top[0] -= 0.061
    top[2] = 1.102 + height
    yield from g.move_tool(
        h, top, U, int(ticks), tilt=[0.248 + lean, 0.0], waist=[direction + waist, 0.0, 0.285], orient=0.082
    )
    yield from g.move_tool(h, p, U, 84, tilt=[0.364, 0.0], waist=[direction, 0.0, 0.325], orient=0.081)
    yield from g.wait(24)
    g.stage = 'release'
    yield from g.move_tool(h, p + [0.01, 0.0, 0.0], U, 49, np.zeros(7), orient=0.076)
    yield from g.wait(28)
    g.stage = 'withdraw'
    yield from g.move_tool(h, p + [-0.041, 0.0, 0.141], U, 67, tilt=[0.235, 0.0], orient=0.078)
    yield from g.move_tool(h, p + [-0.201, -0.027, 0.205], U, 65, tilt=[0.119, 0.0])
    g.stage = 'inspect'
    yield from g.wait(83, True)
    return True


# One policy instance per episode, no access to the simulator or task ID.
class Policy(Sequence):
    """Create a fresh instance per episode. Supply the English instruction once."""

    def __init__(self, prompt):
        super().__init__(infer(prompt))
        goods = warehouse_goods
        terms = set(words(prompt))
        self.destination = goods(words(prompt))
        self.leaning_file = 'file' in terms and 'leaning' in terms
        self.scan_code = 'scanner' in terms and 'barcode' in terms
        self.bottle_shelf = 'bottle' in terms and 'shelf' in terms and 'counter' in terms
        self.writing_surface = bool(terms & {'whiteboard', 'eraser'})
        self.foot_control = bool(terms & {'pedal', 'foot pedal', 'pedals'})
        self.packaged = 'boxed' in terms and 'product' in terms
        self.coffee_table = {'coffee', 'table'}.issubset(terms)
        self.roll_to_basket = bool('tape' in terms and 'basket' in terms)
        self.room = None
        self.open_bin = bool(
            set(words(prompt)) & {'basket', 'tote', 'bin', 'container', 'storage box'}
        ) and 'cardboard' not in words(prompt)

    def __call__(self, obs, rgb=None):
        """Map 46 float32 values and an optional RGB image to 43 motor rows.

        A row is position, velocity, Kp, Kd, feedforward torque. Read need_rgb
        after the call to determine what to send on the next 20 ms tick.
        """
        return self.packet(obs, rgb)[:215].reshape(43, 5).copy()

    def packet(self, obs, rgb=None):
        """The same step, with the four reserved transport slots appended."""
        observe, cadence = detail_observe, detail_cadence
        if self.need_rgb and rgb is not None and getattr(self, 'track_kind', None):
            try:
                observe(self, obs, rgb)
            except (ArithmeticError, ValueError, cv2.error, np.linalg.LinAlgError):
                self.log.append(('unclear', self.steps, self.stage))
        cmd = super().__call__(obs, rgb)
        if not self.finished and self.fault is None and self.steps >= 100 and self.steps % 10 == 0:
            self.need_rgb = bool(self.need_rgb or cadence(self, self.steps))
        return cmd

    def bilateral(self):
        d = self.d
        anchor, turn, half = yield from center_box(self)
        if (
            (self.room is not None or self.destination in ('shelf', 'rack'))
            and d.effects
            and d.effects[0].move > 1.0
        ):
            withdraw, gait, CLAMP = shuttle_withdraw, shuttle_gait, shuttle_CLAMP
            width = yield from withdraw(self, anchor, turn, half, CLAMP, gait(self))
            yield from self.transfer(d.effects[0], anchor, None, (0, 1), box=(width, turn, 1.09 - anchor[2]))
            return
        z = np.clip(1.16 - anchor[2], 0.105, 0.25)
        height = min(z, max(0.15, d.maxrise))
        if d.effects and (d.effects[0].move > 0.31 or d.effects[0].released > 0.5):
            height = min(1.162 - anchor[2], max(0.19, height))
            if self.open_bin and half > 0.147 and anchor[2] > 0.53 and getattr(self, 'nested', False):
                with_payload = relay_with_payload
                yield from with_payload(self, anchor, turn, half)
                return
            if self.open_bin and half > 0.147 and anchor[2] > 0.53:
                yield from grasp_pair_pair(self, anchor, turn, half, height, 'rim', **kinds()['rim'])
                if getattr(self, 'rim_empty', False):
                    return
            else:
                yield from cradle(self, anchor, turn, half, height, press=26.0)
        else:
            yield from self.box(anchor, turn, half, inset=0.0275, press=19.745, lift=height)
        if d.effects:
            yield from self.transfer(d.effects[0], anchor, None, (0, 1), box=(half - 0.0275, turn, height))

    def shaping(self, h, p, r):
        d = self.d
        side = balance_SIDES[h]
        gap = side * d.grasp.reshape(2, 7)[h, 1]
        cross = side * r[2, 1]
        fine = self.geometric is not None
        if not fine and cross > 0.72 and r[2, 0] < -0.26:
            p[2] -= 0.013
        w = (
            np.clip((cross - 0.60) * 6.0, 0.0, 1.0)
            * np.clip((-r[2, 0] - 0.23) * 5.5, 0.0, 1.0)
            * np.clip((gap - 0.04) * 6.0, 0.0, 1.0)
        )
        # In a narrow top pinch, rotate the palm and sweep towards the thumb.
        if fine and len(self.geometric) == 10:
            # Approach a broad vertical face across the short axis.
            p += np.array([-0.00854, 0.00586 * side, -0.00042])
            r = (
                balance_yawmat(-side * 0.20179)
                @ r
                @ servo_exp(np.array([-0.10194 * side, 0.0, -0.05495 * side]))
            )
            return p, r, np.array([-0.00162, 0.0, 0.00205]), np.array([0.0, -0.02563, 0.0])
        if fine:
            p[0] += 0.007
        p += w * np.array([0.00182, 0.0, -0.0025])
        r = balance_yawmat(-0.04975 * w) @ r @ servo_exp(np.array([0.01867, 0.0, -0.11996 * side]) * w)
        if fine and cross > 0.72 and self.geometric[4] > 0.089 and self.geometric[5] < 0.23:
            # Position the fingers either side of the near edge of a rim.
            p += np.array([-0.02649, 0.0, 0.01003])
            r = balance_yawmat(0.00625) @ r @ servo_exp(np.array([0.01344, 0.0, 0.01945 * side]))
            return p, r, np.array([-0.01974, 0.0, 0.01475]), np.array([0.0, -0.02396, 0.0])
        return p, r, w * np.array([0.01457, 0.0, 0.0028]), w * np.array([0.0, -0.01104, 0.0])

    def one_hand(self):
        d = self.d
        h = d.active[0]
        padded = digits_padded
        if padded(d, h) and len(d.effects) == 1:
            alongside = mitt_alongside
            yield from alongside(self)
            return
        p = yield from self.align_for_reach()
        if self.leaning_file and getattr(self, 'spine', None) is not None:
            seize = bindings_grip_seize
            yield from seize(self, h)
            return
        p, r, held = yield from gather(self, p)
        self.gripped = held
        if d.effects and held:
            yield from self.transfer(d.effects[0], p, r, (h,))
        elif d.effects:
            self.log.append(('empty', self.steps))

    def run(self):
        yield from self.settle()
        self.stage = 'observe'
        yield from self.wait(10, True)
        if self.d.effects:
            yield from self.proceed()
        elif len(self.d.active) == 2:
            yield from self.bilateral()
        else:
            yield from self.one_hand()
        yield from self.idle()


def orient(v):
    return Rotation.from_rotvec(np.reshape(v, (2, 3))).as_matrix()


def hands(n):
    return (0,) if n == 1 else (1,) if n == 2 else (0, 1)


def colors(v):
    return np.asarray(v, float).reshape(-1, 5)


def array(v):
    return np.array(v, float)


def _choose(tokens, branch):
    """A list is a word test [word, yes, no]. Tuples and numbers are leaves."""
    while isinstance(branch, list):
        word, yes, no = branch
        branch = yes if word in tokens else no
    return branch


def _contrast(marks, radius):
    """Six characters per feature: x, y, and four signed contrasts in [-12, 12]."""
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
    rows = [
        tuple(alphabet.index(c) - (12 if j >= 2 else 0) for j, c in enumerate(marks[i : i + 6]))
        for i in range(0, len(marks), 6)
    ]
    return kernel(rows, radius)


# Fitted word tests, numeric priors and sparse visual features.
# fmt: off
def infer(prompt):
    w=set(words(prompt))
    d=SimpleNamespace()
    d.pitch = _choose(w,['counter',35,['shopping',35,50]])
    d.offset = _choose(w,['freezer',1.63884,['stool',-1.50247,['from the',['adjacent',['receiving',0.25443,0.20464],
        ['barcode',-0.29285,['shopping',['boxed',['the shopping',['checkout',-0.03139,-0.02492],-0.00176],[
        'checkout',-0.24046,-0.15223]],['checkout',0.18278,['inside',0.18274,['least',['magnetically',0.08213,
        0.12152],['designated',['counter',-0.0825,['cushion',-0.03054,['workstation',-0.00367,0.00167]]],['desk',[
        'marker',0.07649,['pick',['release',-0.03859,-0.03814],0.00821]],['and place',['on',['coffee',0.04289,
        0.04888],0.0257],['the cardboard',['supported',0.02269,0.01542],['refrigerator',0.03719,0.02759]]]]]]]]]]],[
        'supporting',0.4273,['warehouse',0.31765,['receiving',['pneumatic',0.20564,0.245],['contacting',0.12192,[
        'to',['basket',0.08111,['completely',0.05496,0.06183]],['conveyor',-0.01712,['completely',0.01768,
        0.04467]]]]]]]]]])
    d.axis_quality = _choose(w,['warehouse',0,['freezer',0.43892,['supporting',0.71893,['parts',['receiving',
        0.89905,0.87636],['handle and',0.88357,['erase',0.92559,['barcode',0.92572,1]]]]]]])
    d.span = _choose(w,['lowest',0.10675,['chair',['workstation',0.21151,0.29517],['both',['to',['checkout',0.33425,
        ['cardboard',['supported',['reserved',0.44723,0.44884],['designated',0.45332,0.45269]],0.48955]],0.58663],[
        'receiving',['workbench',0.4198,['mounting',0.46524,0.4774]],['cardboard',0.36779,['using',['designated',
        0.51498,0.59976],['conveyor',0.50785,['floor',0.56257,['remains',['refrigerator',0.6979,['countertop',
        0.83646,['magnetically',0.78143,0.77809]]],['shopping',['counter',0.82755,['supporting',0.77642,0.72594]],[
        'and place',['on',['leaning',0.72135,['adjacent',0.71639,0.71437]],0.74806],['marker',0.7349,['storage',
        0.71582,['door',['contacting',0.69669,0.69479],['barcode',0.69777,['then',['basket',0.68001,0.66865],[
        'upright',0.64393,['designated',0.65917,['whiteboard',0.65546,0.65255]]]]]]]]]]]]]]]]]]])
    d.maxrise = _choose(w,['floor',['designated',0.92167,1.09462],['open',['inside',0.20427,['contacting',0.12687,[
        'door',['designated',0.03029,0.0191],['completely',['against',0.00795,0.00875],0.01096]]]],['wheeled',
        0.02011,['both',['table',['surrounded',0.40777,0.39867],['cardboard',['conveyor',['medium',['designated',
        0.19409,0.18759],0.16649],0.11041],0.01359]],['marker',0.01445,['behind',['designated',0.1615,0.16444],[
        'barcode',0.13725,['to',['shopping',0.60133,['magnetically',0.49649,0.50505]],['box',['cardboard',0.53962,
        0.48285],['coffee',0.24714,['up the',['basket',['counter',0.42365,['storage',0.35761,0.33789]],['whiteboard'
        ,0.42336,['adjacent',0.44714,['designated',0.46818,0.47571]]]],['mounting',0.42101,['release',['pneumatic',
        0.28775,['countertop',0.30565,0.30108]],0.38058]]]]]]]]]]]]])
    d.confidence = _choose(w,['open',['against',0.58877,['contacting',0.54562,['then',['completely',0.46474,
        0.51962],['designated',0.42644,['refrigerator',0.37672,0.37723]]]]],['stool',0.32084,['the shopping',[
        'handle',['supporting',0.44629,0.42073],['against',0.52185,0.57703]],['whiteboard',['magnetically',0.48136,
        0.48116],['marker',0.74271,['transfer',['mounting',0.69258,0.70229],['bottled',0.70766,['shopping',0.461,[
        'it',['on the',['place',['receiving',0.60832,['second',['stovetop',0.5646,['cardboard',0.54913,0.55579]],[
        'coffee',0.5886,['cushion',0.58433,['shelf',['supported',0.56921,['cardboard',0.57278,0.57389]],['leaning',
        0.56828,0.56574]]]]]],0.64013],['cardboard',0.67526,['conveyor',0.62356,['designated',0.62158,['kitchen',
        0.6195,0.61833]]]]],['cardboard',0.50121,['workstation',0.53503,['checkout',0.55006,0.55081]]]]]]]]]]]])
    d.ng = _choose(w,['the cart',['checkout',3,5],['take',['refrigerator',3,['file',3,2]],['stool',2,1]]])
    d.target = array(_choose(w,['stool',(-0.15381,-0.62816,0.64633),['floor',['checkout',(0.71918,-0.13972,0.39561),
        (0.81773,-0.02576,0.32334)],['lowest',(0.91684,0.08917,0.35992),['shopping basket',['release',['bottled',
        (0.71366,-0.2058,0.84337),(0.59687,-0.36929,0.99933)],(0.73263,-0.00507,1.1485)],['refrigerator',(0.4983,
        -0.26964,0.94959),['freezer',(1.05606,0.02448,0.82436),['to',['basket',['surrounded',(0.75452,0.01427,
        0.79325),(0.65531,-0.00351,0.7867)],['carry it',['place',['shelf',['cardboard',(0.6749,0.01443,0.99766),
        (0.6662,0.02535,0.94559)],(0.77269,0.00395,0.96811)],(0.6798,-0.06789,0.90652)],['magnetically',(0.63772,
        -0.05281,0.77129),['hand',['completely',(0.50121,-0.11242,0.88705),(0.66329,-0.08025,0.92472)],['checkout',
        (0.4307,-0.03796,0.89225),['cardboard',(0.59792,0.00583,0.91862),(0.54849,0.04307,0.99472)]]]]]],['pick',[
        'box',['cardboard',(0.83324,-0.06384,0.88929),(0.52283,-0.03877,0.99024)],['upright',(0.59129,-0.15724,
        0.68612),['desk',['and',['release',(0.53317,-0.0599,0.80883),(0.56662,-0.04491,0.77976)],(0.49544,-0.07735,
        0.77624)],['mounting',(0.70202,-0.02512,0.80048),['receiving',['pneumatic',(0.62709,0.01941,0.80164),
        (0.5849,0.01653,0.79572)],['coffee',(0.63815,0.03205,0.82408),['bottle',(0.6498,-0.00539,0.82696),[
        'designated',(0.63964,-0.0193,0.81758),(0.621,-0.0263,0.81107)]]]]]]]],['contacting',(0.68568,-0.12117,
        0.64649),['completely',(0.69526,0.02033,0.66082),['leaning',(0.74656,0.1306,0.77162),['it',['conveyor',
        (0.61121,0.18752,0.84273),(0.55368,0.09154,0.87517)],(0.59774,0.11332,0.98577)]]]]]]]]]]]]))
    d.rel = array(_choose(w,['conveyor',['wheeled',(0.34527,0.21331,0.84273),['supported',['reserved',(0.30304,
        -0.00768,0.92472),(0.29713,-0.00417,0.91862)],(0.3286,-0.00736,0.90652)]],['floor',['designated',(0.5189,
        -0.08864,0.32334),(0.38668,0.27476,0.39561)],['receiving',['transfer',['pneumatic',(0.35719,-0.1242,
        0.80164),(0.3638,-0.14231,0.80048)],(0.32898,-0.08688,0.79572)],['barcode',(0.39696,0.25556,0.99024),[
        'supporting',(0.36047,-0.05962,1.1485),['lowest',(0.56337,-0.03437,0.35992),['warehouse',(0.36385,-0.18355,
        0.98577),['using',['from',['cardboard',(0.40807,-0.00529,0.99766),(0.44719,-0.10213,0.82696)],(0.52679,
        0.09295,0.82436)],['the boxed',(0.44692,-0.28592,0.99933),['to',['remains',['magnetically',(0.58853,
        -0.14902,0.77129),(0.55578,-0.14929,0.96811)],['parts',(0.46596,-0.20058,0.7867),['it',['surrounded',
        (0.49354,-0.04737,0.79325),['completely',(0.51746,-0.09955,0.88705),(0.49272,-0.0766,0.94559)]],['checkout',
        (0.49037,0.02523,0.89225),(0.51712,-0.00048,0.99472)]]]],['refrigerator',(0.50058,-0.04717,0.94959),[
        'cardboard',(0.49278,-0.02678,0.88929),['coffee',(0.56297,-0.00388,0.82408),['left',['completely',(0.5253,
        -0.18422,0.66082),(0.52721,-0.16404,0.64633)],['pick',['in',['release',(0.53896,-0.0592,0.80883),(0.57177,
        -0.11612,0.81107)],['adjacent',(0.53566,-0.17172,0.68612),['whiteboard',(0.50544,-0.10394,0.77976),[
        'designated',(0.49766,-0.19709,0.81758),['marker',(0.54476,-0.18412,0.77624),(0.5359,-0.14585,0.84337)]]]]],
        ['countertop',(0.58342,-0.20352,0.87517),['leaning',(0.58751,-0.11717,0.77162),(0.56362,-0.1588,
        0.64649)]]]]]]]]]]]]]]]]]))
    d.form = array(_choose(w,['cardboard',['arms',['shelf without',['supported',(0.44364,0.33439,0.78099,0.98227),
        (0.42718,0.33319,0.81658,1.0919)],['supported',(0.43441,0.32485,0.69373,0.98972),(0.41661,0.38666,0.72145,
        0.99973)]],(0.3354,0.48137,0.69479,1.00685)],['meeting',['designated',(0.30878,0.20833,0.09416,0.44499),
        (0.45196,0.31221,0.64363,0.88324)],['lowest',(0.09938,0.041,0.30492,0.38863),(0,0,0,0)]]]))
    d.colors = colors(_choose(w,['use',['place',['lift',['surrounded',(-16,48,189,30.072,0.666,-48,16,135,30.072,
        0.181,0,0,0,0,0,0,0,0,0,0),['supported',(16,48,243,30.072,0.829,32,0,243,27.84,0.126,0,0,0,0,0,0,0,0,0,0),
        (16,64,216,31.916,0.848,64,48,216,32,0.158,0,0,0,0,0,0,0,0,0,0)]],(48,80,108,32,1,64,32,135,32,0.08,0,0,0,0,
        0,0,0,0,0,0)],['completely',(-48,48,0,32,0.806,-32,0,27,27.84,0.608,0,0,0,0,0,0,0,0,0,0),(16,48,216,30.072,
        0.707,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)]],['cardboard',(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),['up the',[
        'shelf',['against',(112,0,81,32,1,64,0,108,31.68,1,0,-96,27,32,1,160,0,54,32,1),['checkout',(64,16,81,
        31.916,1,144,0,54,32,1,96,64,81,32,1,-16,-64,54,31.916,1),['shopping',(192,-16,54,32,1,144,0,27,32,1,64,0,0,
        31.68,1,96,0,108,32,1),(192,-16,81,32,1,64,0,0,31.68,1,48,48,0,32,1,16,16,54,26.715,0.751)]]],['marker',(16,
        16,243,26.715,0.5,64,48,81,32,0.168,0,0,0,0,0,0,0,0,0,0),['on',['designated',(-48,0,108,29.76,0.878,-32,-48,
        81,30.923,0.541,0,0,0,0,0,0,0,0,0,0),['coffee',(-64,-32,54,32,1,-112,-48,27,32,1,-32,0,108,27.84,0.908,0,0,
        0,0,0),['release',(64,16,189,31.916,1,16,32,189,28.293,0.815,80,48,81,32,0.674,0,0,0,0,0),['adjacent',(64,
        48,81,32,1,32,48,189,30.923,0.996,48,0,135,29.76,0.414,16,48,27,30.072,0.255),(112,80,108,32,1,80,48,162,32,
        0.889,16,-16,54,26.715,0.387,-32,0,27,27.84,0.198)]]]],['kitchen',(-16,-16,216,26.715,0.5,-16,32,216,28.293,
        0.307,80,64,27,32,0.144,32,-16,243,28.293,0.13),['desk',['whiteboard',['erase',(-32,48,81,30.923,1,-32,32,
        216,29.431,1,64,64,81,32,0.88,16,48,81,30.072,0.586),(-48,48,81,32,1,-32,32,216,29.431,1,0,48,81,29.76,1,48,
        64,27,32,0.925)],(80,48,27,32,1,0,32,243,27.84,0.762,32,0,189,27.84,0.68,48,80,81,32,0.597)],['shopping',(0,
        -96,81,32,1,-16,-48,135,30.072,1,64,16,162,31.916,1,16,64,189,31.916,0.74),(96,32,0,32,1,192,0,54,32,1,144,
        16,54,32,1,80,16,135,32,1)]]]]]],['its',['place it',['stovetop',(64,48,108,32,1,16,32,54,28.293,0.632,96,80,
        54,32,0.277,-32,-32,54,29.431,0.18),(96,80,108,32,0.824,64,64,216,32,0.42,64,112,54,32,0.339,0,0,0,0,0)],[
        'supporting',(32,64,162,32,0.984,80,48,108,32,0.333,32,16,216,28.293,0.254,0,0,0,0,0),(-32,0,135,27.84,
        0.344,16,16,0,26.715,0.27,16,-16,108,26.715,0.193,0,0,0,0,0)]],['in the',['refrigerator',(-16,32,27,28.293,
        0.341,16,-16,27,26.715,0.218,0,0,0,0,0,0,0,0,0,0),(-80,-48,108,32,0.723,0,-32,54,27.84,0.591,0,16,0,25.92,
        0.269,0,0,0,0,0)],['contacting',(-32,-16,27,28.293,0.545,16,-32,27,28.293,0.255,0,0,0,0,0,0,0,0,0,0),[
        'pneumatic',(0,32,135,27.84,0.87,16,-16,135,26.715,0.305,0,0,0,0,0,0,0,0,0,0),['from',['side',['receiving',
        (0,32,135,27.84,0.63,-48,-64,108,32,0.51,-16,-16,135,26.715,0.282,-16,32,0,28.293,0.097),(48,48,81,32,0.827,
        -16,-32,54,28.293,0.731,-48,0,0,29.76,0.299,16,0,0,25.92,0.209)],['place',['checkout',(-32,32,81,29.431,1,
        -32,-16,81,28.293,0.841,16,0,54,25.92,0.392,0,-48,135,29.76,0.177),(-16,32,27,28.293,0.915,-32,-16,0,28.293,
        0.714,16,0,81,25.92,0.324,-32,-16,135,28.293,0.262)],(0,32,81,27.84,0.7,-32,0,135,27.84,0.614,16,-16,108,
        26.715,0.434,-48,-64,81,32,0.175)]],['open',['completely',(-32,-16,81,28.293,0.947,16,48,54,30.072,0.804,48,
        16,108,30.072,0.452,16,64,189,31.916,0.139),(0,-48,27,29.76,0.817,-32,0,27,27.84,0.626,-16,48,27,30.072,
        0.563,16,0,0,25.92,0.347)],['basket',(-48,-16,81,30.072,1,-32,0,216,27.84,0.91,-32,32,0,29.431,0.754,16,0,
        216,25.92,0.56),(-96,32,81,32,1,-64,0,135,31.68,1,-48,32,27,30.923,1,-64,48,189,32,0.254)]]]]]]]]]]))
    d.active = hands(_choose(w,['both',['storage',2,3],['chair',3,['handle',['grasp',['conveyor',1,2],1],['barcode',
        1,['cardboard',3,['lowest',3,2]]]]]]))
    d.hand = orient(_choose(w,['use both',['cardboard',['pallet',['designated',(-0.09884,-0.23916,0.29778,-0.11425,
        -0.07858,-0.28678),(-0.0873,-0.16711,0.23584,0.02047,-0.12711,-0.28715)],['reserved',(-0.1929,-0.34925,
        0.20459,-0.15126,-0.20549,-0.22585),(-0.14424,-0.21963,0.18804,-0.23981,-0.03887,-0.18158)]],(0.12211,
        0.02342,0.18693,0.05081,0.07556,-0.40728)],['push',['basket',(0.04242,1.53749,-0.18468,-1.48496,0.53491,
        0.52011),['push the',['workstation',(1.3821,-0.00488,-0.1023,-1.48042,-0.09644,0.07045),(1.49232,0.14694,
        0.03732,-1.53392,0.04563,0.09175)],(1.53605,0.14453,-0.19026,-1.08533,0.20983,-0.02801)]],['counter',[
        'place it',['designated',['checkout',(0.11206,1.59158,-0.24243,0.02109,0.41342,0.20645),(-0.23307,1.42718,
        0.02716,0.08954,0.15764,0.29682)],['checkout',(1.37579,0.8663,-0.24534,0.52217,1.28093,-0.11648),(0.44639,
        1.81893,-0.35069,0.03706,0.21606,-0.53757)]],['checkout',(-0.10529,0.00266,0.24403,0.52984,1.3323,-0.18147),
        (-0.00992,0.13812,0.24816,0.35527,0.93871,-0.22799)]],['box from',['leaning',(0.2286,1.71585,-0.029,
        -0.33222,0.17382,-0.39392),(0.02113,0.39498,0.26927,0.4556,0.30219,-0.37815)],['shelf',['against',(0.04012,
        0.42942,-0.19035,0.16989,0.25104,0.18688),['refrigerator',(0.33374,1.67452,-0.09096,-0.03433,-0.00534,
        0.35239),(0.22156,1.67133,-0.1001,0.06163,0.2782,-0.01909)]],['then',['release',['bottle',(0.13866,1.44795,
        -0.13879,0.0094,0.22681,0.3741),(0.05594,1.2583,-0.05021,-0.3143,0.48476,0.31239)],(0.41051,1.56598,
        -0.16004,0.01862,0.14472,-0.0218)],['desk',['erase',(0.02322,1.65967,0.02751,-1.38448,0.34008,0.38447),[
        'storage',(0.4786,1.76482,-0.27239,-1.6234,-0.11934,0.52309),['magnetically',(0.25859,1.91161,-0.22849,
        -1.39697,0.35589,0.23852),(0.39563,1.79721,-0.34707,-1.51466,0.53628,0.38904)]]],['supporting',(0.27658,
        1.18845,0.56882,-1.32425,-0.7883,0.22811),['up the',['on',['designated',(0.09775,0.55329,-0.12171,-0.1923,
        0.38724,-0.0199),['coffee',(-0.04186,1.61914,0.24776,-0.12585,0.12679,0.2433),(0.15545,1.82333,0.03124,
        -0.14826,0.26482,0.30683)]],(-0.01159,1.78317,0.13257,-1.61087,0.21756,0.2806)],['receiving',['workbench',
        (-0.18829,1.15167,0.05737,-1.47361,0.34987,0.5154),['mounting',(-0.4503,1.09216,0.17961,-1.38033,0.56293,
        0.33852),(-0.31179,1.20729,0.17533,-1.51406,0.51183,0.32664)]],['contacting',(0.08038,1.69898,0.05215,
        -0.84666,0.31654,-0.05816),['it',['release',['stovetop',(0.08496,1.54713,-0.0126,-1.45242,0.05307,0.08731),
        (0.21109,1.74722,0.12123,-1.59287,0.2098,0.07825)],(0.29738,1.5522,-0.01973,-1.50858,0.32299,0.26429)],
        (0.01775,1.28214,-0.04428,-1.5932,-0.11059,-0.06869)]]]]]]]]]]]]))
    d.pose = array(_choose(w,['use both',['conveyor',['designated',(-0.0177,-0.01476,0.00769,-0.05575,0.31879,
        0.07938,0.28455,-0.35265,-0.2165,0.19676,-0.12101,-0.35889,-0.10179,0.43293,0.26752,-0.12493,-0.10975),[
        'carry',(-0.00659,-0.02161,0.0112,0.0607,0.30518,0.14684,0.0516,-0.42845,-0.18437,-0.0232,-0.00174,-0.34748,
        -0.14252,0.11673,0.1396,-0.05008,0.03874),(-0.01246,-0.02292,0.0106,0.06363,0.3226,0.09336,0.08992,-0.51288,
        -0.30921,0.04745,-0.03554,-0.38787,-0.11183,0.24358,0.22915,-0.18635,-0.08064)]],['surrounded',(-0.06449,
        0.0105,0.04116,-0.66543,0.61683,-0.04174,0.42673,-0.47972,-0.07098,0.23683,-0.69676,-0.61021,0.00375,
        0.49941,0.67268,-0.07949,-0.23653),(-0.01124,0.00105,-0.00289,-0.42551,0.42055,0.08447,0.36703,-0.43708,
        0.11491,0.16696,-0.63577,-0.44164,-0.05209,0.56896,0.37767,0.14635,-0.15381)]],['receiving',['transfer',[
        'mounting',(0.22665,-0.10942,0.00471,0.05362,0.25052,0.0334,1.01028,-0.28427,0.20674,-0.24042,-0.33723,
        -0.33304,0.16202,0.58972,-0.84621,0.3562,0.34313),(0.26138,-0.12593,-0.0018,0.04104,0.26059,0.01382,1.04469,
        -0.12472,0.23571,-0.17726,-0.38982,-0.28455,0.30093,0.71348,-0.91211,0.39956,0.26331)],(0.23876,-0.10594,
        -0.00591,0.01101,0.27411,-0.01766,1.08466,-0.04193,0.17912,-0.25634,-0.23682,-0.23192,0.30893,0.41549,
        -0.86836,0.33102,0.31917)],['floor',['designated',(-0.11135,0.11145,0.11026,-1.08275,0.40477,-0.44928,
        1.20174,-0.73036,-0.17559,0.0315,-1.17741,-0.49728,0.36118,1.13705,0.46484,-0.21758,0.06799),(-0.14352,
        0.04162,0.08807,-0.79259,0.6306,-0.4609,1.28941,0.4032,0.05249,0.36241,-0.36433,-0.52587,0.33997,1.15863,
        0.96751,0.0482,0.58214)],['barcode',(-0.0181,0.11644,-0.00365,-0.44476,0.52492,0.25465,0.49916,-0.5403,
        0.2047,-0.01173,0.29093,-0.30477,-0.13453,1.07387,0.39641,0.21253,0.4044),['conveyor',(-0.14844,-0.02059,
        -0.00049,-0.13697,0.48825,-0.0757,0.29008,1.01894,0.13242,-0.20489,0.00736,-0.41574,-0.16486,0.10957,
        -0.32269,0.1076,0.36794),['push',['basket',(0.1715,-0.08915,0.04037,-0.03781,0.48345,-0.29563,1.09811,
        -0.04162,0.07805,-0.38996,-0.74761,-0.85188,0.34044,0.69697,-0.43511,0.11149,0.39795),['workstation',
        (0.02736,0.04523,0.05395,-1.37614,0.39908,-0.70606,0.99042,0.39934,0.20907,-0.11282,-1.39748,-0.32701,
        0.69384,1.06307,-0.60106,0.20628,0.03279),(0.01196,0.041,0.05382,-1.07496,0.43514,-0.52945,0.95183,0.57742,
        0.23284,0.0062,-1.18796,-0.36327,0.57377,1.02164,-0.79008,0.24948,-0.00172)]],['freezer',(-0.1799,0.05435,
        0.06853,-0.86592,0.39866,-0.18379,0.78404,-0.52775,-0.1617,0.54047,-0.26624,-0.40591,0.234,1.07332,0.6427,
        -0.03609,0.26839),['lowest',(-0.03526,0.07302,0.06663,-1.22969,0.21697,-0.24703,1.06137,-0.52009,-0.11672,
        0.08157,-1.25357,-0.27475,0.19141,1.0178,0.47339,-0.18155,0.11135),['box from',['cardboard',(-0.07523,
        0.04225,0.02273,-1.04173,0.3937,-0.29962,1.094,-0.70514,0.19494,0.33092,-0.93163,-0.40844,0.11426,0.91325,
        0.96223,0.1623,-0.3138),(0.24046,-0.01736,0.05306,-0.0945,0.31397,-0.35592,1.21262,-0.02662,0.15525,-0.0865,
        -1.0116,-0.43828,0.0824,0.87808,0.18612,0.02208,-0.64069)],['supporting',(0.18858,-0.23183,0.01212,0.25243,
        0.40014,0.19658,1.00383,0.18466,-0.00976,0.21424,-0.54695,-0.98742,0.1281,-0.09499,-0.13569,-0.01102,
        0.00485),['the boxed',(-0.01399,-0.07897,-0.01151,0.31602,0.31639,-0.11604,0.96028,0.4938,0.50652,-0.35818,
        -0.84052,-0.59793,-0.06757,0.81676,0.55032,0.40529,-0.35548),['warehouse',(0.14216,-0.14438,0.00654,0.27896,
        0.34206,0.0362,1.01108,0.18764,0.08183,-0.25228,-0.16298,-0.6258,-0.00777,0.07699,-0.77949,0.12518,0.157),[
        'shelf',['refrigerator',(0.12944,-0.08106,0.03153,-0.04705,0.3885,-0.13037,1.243,0.16375,0.16519,-0.10712,
        -0.90002,-0.55496,0.12109,0.39275,0.54735,0.08616,0.09275),['shopping',(0.16295,-0.02024,0.0419,0.03003,
        0.34252,-0.2375,1.13209,0.17522,0.15563,-0.18391,-0.91744,-0.55546,0.03545,0.92695,0.54294,0.04461,0.10394),
        ['checkout',(0.10345,-0.06327,0.0456,-0.0106,0.40123,-0.16896,1.08097,0.03899,0.14009,-0.31774,-0.82932,
        -0.70266,0.0747,0.99495,0.63137,0.08447,0.46178),(0.21021,-0.09612,0.0266,0.09298,0.38675,-0.09467,0.97604,
        -0.1818,0.2438,-0.34832,-0.83964,-0.56565,0.10551,0.8722,0.71665,0.07977,0.21536)]]],['then',['open',[
        'completely',(0.14006,-0.06002,0.02729,-0.06686,0.32199,-0.20006,1.09319,0.32795,0.1972,-0.16049,-0.86153,
        -0.44395,0.04587,0.70106,0.49713,0.04442,-0.20945),(0.16138,-0.02689,0.03255,0.0741,0.34642,-0.16618,0.9752,
        0.08588,0.02958,-0.26395,-0.59161,-0.54212,0.09599,0.6688,0.53192,-0.08773,0.32971)],(0.15095,-0.10795,
        0.07885,0.00603,0.42823,-0.26572,0.67381,-0.23664,-0.05544,-0.15888,-0.90931,-0.74973,0.30105,0.95642,
        0.49597,-0.08481,0.26972)],['coffee',(0.39715,-0.09135,0.07619,0.58923,0.34543,-0.31409,0.43209,-0.14271,
        0.18303,0.11762,-1.00463,-0.58803,0.32448,0.82003,0.68925,-0.06547,-0.10188),['adjacent',(0.08143,-0.03501,
        0.05492,-0.06184,0.41406,-0.19887,1.18923,-0.14697,0.0572,-0.20274,-0.92679,-0.75772,0.20436,0.73795,
        0.52037,-0.09702,0.2938),['open',['completely',(0.14375,-0.07042,0.0743,-0.3213,0.39197,-0.28083,1.20942,
        -0.01296,0.08611,-0.15743,-0.90044,-0.64951,0.37111,0.90925,-0.64322,0.13509,-0.14265),(0.16019,-0.02177,
        0.07113,-0.14623,0.36358,-0.31124,1.17732,-0.26655,0.14989,-0.16436,-1.02498,-0.60517,0.24461,0.90321,
        -0.11729,0.00281,-0.29811)],['pick',['storage',(0.16559,-0.09511,0.04746,-0.00256,0.50478,-0.31446,1.11329,
        0.25705,0.12729,-0.21118,-1.00596,-0.72012,0.53491,0.46288,-0.67168,0.08713,0.12511),['erase',(0.22628,
        -0.18135,0.05765,-0.15106,0.4301,-0.25027,1.26201,-0.01843,0.17846,-0.1643,-0.79567,-0.57352,0.34405,
        0.81175,-0.40635,0.16096,0.09309),['and',['magnetically',(0.22832,-0.05341,0.05879,-0.1266,0.42305,-0.37891,
        1.22716,0.10541,0.22012,-0.30422,-1.20215,-0.69008,0.42386,1.00397,-0.52453,0.22115,0.12697),(0.29793,
        -0.08602,0.05501,-0.01479,0.45532,-0.19553,1.19159,-0.0722,0.21826,-0.26643,-1.11122,-0.71384,0.47571,
        0.89947,-0.66838,0.23574,0.13253)],(0.15429,-0.0652,0.06096,-0.22719,0.46125,-0.40748,1.21367,0.17563,
        0.17615,-0.30531,-1.12768,-0.80772,0.52124,0.89667,-0.51452,0.22348,0.31847)]]],['stovetop',(0.11698,
        -0.14268,0.03787,0.04343,0.46981,-0.18128,1.08237,-0.06052,0.16089,-0.19043,-1.14058,-0.79751,0.44647,
        0.72592,-0.40283,0.20191,0.09354),(0.13777,-0.15489,0.05358,-0.02467,0.59235,-0.1887,1.13046,-0.14762,
        0.18911,-0.13611,-1.15007,-0.95384,0.56461,0.88718,-0.29772,0.16463,0.01465)]]]]]]]]]]]]]]]]]]]))
    d.grasp = array(_choose(w,['use both',['supported',['reserved',(0.00257,0.69944,0.70016,-1.00179,-1.50049,
        -1.00352,-1.58045,0.00299,-0.69858,-0.69996,1.00322,1.5135,1.00239,1.50508),(0.00264,0.69982,0.70021,
        -1.00146,-1.50056,-0.98867,-1.57353,0.00301,-0.69887,-0.70002,0.9984,1.51284,0.98031,1.53281)],['surrounded'
        ,(0.00343,0.69955,0.6999,-0.99976,-1.50037,-1.00004,-1.50008,0.00343,-0.70059,-0.7001,0.99983,1.5001,0.9984,
        1.50021),['designated',(0.00241,0.69869,0.70007,-1.00225,-1.50061,-0.99854,-1.512,0.00256,-0.69848,-0.69995,
        1.00214,1.52518,1.00228,1.50053),(0.00227,0.69834,0.70002,-1.00176,-1.50062,-0.98147,-1.53095,0.00256,
        -0.69871,-0.70005,0.98487,1.51233,0.99296,1.50464)]]],['handle',['counter',['designated',(0.00292,0.48129,
        0.69684,-0.84189,-1.4539,-0.73443,-1.40552,-0.00022,-0.00473,-0.0007,-0.00016,-2e-05,-0.00017,-2e-05),
        (-0.00195,0.65925,0.6991,-0.99685,-1.48815,-0.98845,-1.48444,-3e-05,-0.00517,-0.00076,-0.00027,-4e-05,
        -0.00026,-5e-05)],['conveyor',(0.00023,0.55816,0.69607,-0.90264,-1.45863,-0.75392,-1.43352,-0.00028,
        -0.00181,-0.00031,0.00435,0.00065,0.00425,0.00059),['supporting',(-8e-05,0.00433,0.00067,-0.00299,-0.00048,
        -0.00301,-0.00048,-0.00697,-0.55958,-0.69724,1.00227,1.48954,0.76505,1.44029),(0.00013,0.00576,0.00087,
        -0.00049,-0.00011,-0.0005,-0.00011,0.00659,-0.39634,-0.6991,0.93786,1.4584,0.90313,1.43965)]]],['barcode',
        (-0.00869,-0.17555,0.68249,-0.68504,-1.34215,-0.65607,-1.38563,0.00023,-0.00472,-0.00073,-0.00017,-2e-05,
        -0.00024,-4e-05),['the shopping',['checkout',(-0.0054,0.48854,0.69871,-0.93248,-1.40565,-0.84385,-1.41901,
        0.00566,-0.44361,-0.69882,0.93992,1.38856,0.93965,1.40096),(0.0067,-0.05444,0.66648,-0.69886,-1.42609,
        -0.43327,-1.44772,0.00341,0.00941,-0.6703,0.69919,1.31639,0.54741,1.33837)],['chair',['workstation',
        (-0.01898,0.1878,0.69353,-0.61283,-0.93294,-0.44238,-1.03437,-0.00574,-0.10519,-0.68091,0.63807,0.9141,
        0.56505,0.95912),(-0.03704,-0.28203,0.68845,-0.40802,-1.33299,-0.09939,-1.34407,-0.02642,0.25447,-0.67538,
        0.36007,1.38686,0.23315,1.43129)],['cardboard',(0.00347,0.70058,0.70004,-0.99886,-1.50052,-0.99808,-1.50346,
        0.00284,-0.70262,-0.70049,0.99837,1.50029,0.99228,1.51455),['coffee',(0.0001,0.0043,0.00065,-0.00093,
        -0.00017,-0.00094,-0.00017,-0.00048,-0.12926,-0.37467,0.37177,0.41105,0.24781,0.41104),['take',['file',
        (0.00015,0.00575,0.00087,-0.00119,-0.0002,-0.00119,-0.0002,0.00633,-0.47151,-0.69492,0.90403,1.43634,
        0.71423,1.43096),['completely',(0.00018,0.00563,0.00085,-0.00095,-0.00017,-0.00098,-0.00018,0.00164,
        -0.65839,-0.6943,0.99756,1.48824,0.97391,1.48788),(0.00021,0.00549,0.00083,-0.00083,-0.00016,-0.00084,
        -0.00016,0.00335,-0.56894,-0.69752,0.95655,1.45657,0.98895,1.48888)]],['bottle',['countertop',(0.00019,
        0.0056,0.00085,-0.00111,-0.0002,-0.00113,-0.0002,-0.01598,0.18139,-0.69882,0.72684,1.3168,0.60867,1.3926),[
        'designated',(-2e-05,0.0053,0.00079,3e-05,-1e-05,2e-05,1e-05,-0.02143,0.32895,-0.69939,0.58153,1.22454,
        0.57012,1.28777),(0.00012,0.00571,0.00084,-7e-05,-4e-05,-5e-05,-3e-05,-0.02943,0.38207,-0.69919,0.56624,
        1.29803,0.52264,1.3014)]],['shopping',['counter',(0.00025,0.00551,0.00083,-3e-05,-3e-05,-4e-05,-4e-05,
        -0.02197,0.07073,-0.69351,0.62548,1.43041,0.60393,1.43018),(0.00015,0.00563,0.00085,-0.0005,-0.0001,
        -0.00052,-0.0001,-0.03005,0.36064,-0.69862,0.53859,1.33284,0.46509,1.3296)],['on',['desk',['leaning',
        (0.00021,0.00545,0.00083,-0.00074,-0.00016,-0.00082,-0.00016,-0.00969,0.32323,-0.68965,0.62221,1.43342,
        0.65396,1.43602),(-0.00012,0.00767,0.00087,-0.00011,-6e-05,-0.00013,-4e-05,-0.01104,0.2784,-0.66506,0.82552,
        1.43784,0.81217,1.43843)],['pneumatic',(0.00139,0.0051,0.00064,0.0001,1e-05,0.0001,1e-05,0.00435,0.71478,
        -0.69825,0.79488,1.43964,0.88503,1.46152),['parts',['basket',(6e-05,0.00562,0.00082,2e-05,-1e-05,1e-05,
        -1e-05,0.00659,0.42315,-0.69814,0.60099,1.4236,0.55687,1.41913),(0.00017,0.00531,0.00074,9e-05,1e-05,0.0001,
        1e-05,0.00113,0.50989,-0.65015,0.72604,1.46484,0.27035,1.45188)],['designated',(2e-05,0.00546,0.0008,1e-05,
        -2e-05,1e-05,-1e-05,-0.00074,0.00908,-0.68348,0.60819,1.41806,0.56076,1.41663),['adjacent',(0.00028,0.00537,
        0.0008,-0.00086,-0.00014,-0.00077,-0.00014,0.00523,0.27777,-0.66714,0.87233,1.44077,0.73872,1.43369),
        (-6e-05,0.00492,0.00073,0.00024,4e-05,0.00024,4e-05,0.00389,0.14872,-0.68007,0.90428,1.48489,0.68704,
        1.47348)]]]]],['desk',['marker',(0.00023,0.00561,0.00084,-5e-05,-3e-05,-5e-05,-3e-05,0.00226,-0.26361,
        -0.69568,0.67659,1.45358,0.7201,1.45691),['magnetically',(0.00029,0.00543,0.00081,-2e-05,-3e-05,-1e-05,
        -3e-05,0.00334,0.21765,-0.69087,0.74822,1.43543,0.60461,1.43891),['whiteboard',(0.00014,0.0055,0.00083,
        -0.00044,-0.0001,-0.00059,-0.0001,-0.00254,0.11355,-0.68004,0.6476,1.43009,0.50974,1.45051),(0.00024,
        0.00554,0.00084,-0.00066,-0.00014,-0.00076,-0.00014,-0.00275,-0.03163,-0.65579,0.71545,1.43956,0.4315,
        1.45067)]]],['contacting',(0.00025,0.00552,0.00084,-0.00062,-0.00011,-0.00056,-0.00012,0.00141,-0.46594,
        -0.69165,0.94889,1.49181,0.74178,1.47472),['warehouse',(-3e-05,0.00568,0.00085,-0.00027,-7e-05,-0.00028,
        -8e-05,0.00389,-0.29131,-0.69621,0.85984,1.43267,0.80241,1.43532),(0.00019,0.00565,0.00085,-0.00054,
        -0.00012,-0.00053,-0.00012,-0.00122,-0.1697,-0.67645,0.82377,1.41797,0.84501,1.42925)]]]]]]]]]]]]]]))
    d.kernel = _contrast(_choose(w,['cardboard',['table',(
        'T7C0DOV7C0DOR7C0DOP6C0DNX7C0DNN6C1DNZ7C1DNL6C1DNb7C1DMJ6C2DMd7C2DLH6C3CLf7C3DKF7C4DLR5C3DK'
        'T5C3DKV5C4DKh7C4CKD6C4CKX5C4CJj7C5CJZ5C5DJB6C5CJb5C5DI96C6CId5C5CIl7C6CIF5C5CIf5C6CH76C6CI'
        'n7C6CHh5C6CHK8C8DIj5C7CGM8C8DH56C7CHp6C7CHI8C8DHP8C8DHl5C7CGr6C8CG37C8CGn5C8CFt6C8CGD8C9DG'
        '17C8CGB8C9CGV9CCDHT9CCDHP5C3DKX9CCDGR9CCDG98C9CFN5C4DKd9DBDG35C9CFL5C4DJJ4C9CEf9CBDGb9CBDG'
        'Z9CCDGp8CACFH4C9CEh9CBDG78CACF15C9CED4C9CEj9CBDF58CACFr8CACFB4C9CEl9CBCF94C9CDt8CACEG9CCCF'
        'n9CBCEN8C8DH74CACDU7C0DOS7C0DOW7C0DNP7C0DNY7C1DN54CACDa7C1DNp4CACDc7C2DMF3CACCI6C2DMr4CACD'
        'u6C8CGe7C3DL07C9CFG7C3CLL3CACCN3CACCt4CBCDg7C4DKS5C3DKP3CACCU5C4DK39CCCEP9CCDGW5C4DJpACBCD'
        'R3CACCD7C4DKT3CBCC19CCCDi7C4CJV3CBCCX3CBCCY5C4CJa3CBCCc3CBCCRCCCCBB7C5CJe3CBCCa5C5DIPCCCCB'
        'g3CBCCrACBCDk7C5CITCCCCBWCCCCBC2CBCCi3CBCCc5C5CINCCCCBiBCBCDk3CBCCA2CBCCYCCCCB97C6CIH2CBCC'
        '05C9CE82CBCCLCCCCB33CBCCmBCBCDgBCBCDe5C6CHtACBCDm3CBCC'),['conveyor',['shelf without',(
        'TjD0CNRjC0CNVjD0CNPjC0CNJUNDNDXjC0CNNjD1CNJSNDNCJWNDNDZjC1CMbR2ENDLjD1CMJYNDMCbT2FMEcP2EMC'
        'JQMEMDJaMDMCcN2FMEcV2DMCJOMFMEbjB2CMcL3FMDJcMCMCbX2DMCJjE2DLcJ3ELDJMLFLDJeLCLCdjC3CKbZ3EKD'
        'JKKEKDHjD3DKcH4EKDJIKFKEfjB4CKcb4EKDcd4CKBJgKCKCFjD4CJJBJFJEJGJFJDhjC5CJcf5CJBcC7HHHDjC5CJ'
        'BjC5CJJDIGIEbh68IEjjC5CIeCAJDIbF6FIDHCEIDIbA6EIDJ9IDICgCCICI9jC6CIljD6CIFCCICIiCCICHnjD6CH'
        'LhF7EGNhE6DGDCCHCHThE6DGdR7GFFLNHGFF7jC7CHPhD6CGRhD6CGkCCHCHWlC6CGaH8GFFaV7EGDBCCHCHLaHEGD'
        'LPGGFFaP7GFEpjC7CHdT7FFEVhD6DG5jC7CHXhB6DGYlC6CGdX7EGEaJ8GFELLGFFELcHCGCmCCHCGZhB7DFJ7GDGD'
        'clD7CGLTHFFEb88EGDLYHEGDalD7CFLRGFFEdZ8FFEPlD7DFaL8FFELIGGEELWHDGD9CCGCGrjC8CGUlD7CFLeHBGC'
        'elC7CG3jC8CGaN8GEENlD7CFYPCHBGaC9GEFLDFGEEoCCGCGRlC7CFLlC7CFLGFFEEYGCHCFHWGEFDab8EFDJlC7CF'
        'LBFFEEHPGFEE7CCGCGGhF9FDtjC8CGc68DGDRKDGCFVMCGCFNIDGCFTKBGCFCdGBGC1jC8CGglC8CFJ5GDGDdh8AFC'
        'WQDGDFgNEGDFHlC8CFSICGCFfRCGBFPMDGCFHRGEFDWGDGCFPKCGCF'),['designated',(
        'SjC0CNUjC0CNQjC0CNWjC0CNOjC0CNYjC0CNMjC0CNajC1CMSlC1CMUlC1CMQlC1CMKKNCNCWlC1CMOlC1CMKkC1CM'
        'YlC1CMcjB1CMKMMCMCMlC1CMKIMBMCIkC1CMalC1CMKAMDMCKOMCMCKRMCMCKZMCMCekC2DLclC2CLdT3BMCGkC2CL'
        'KXMCLCKTMCLCKGLCMCKbLCLCdR3CMCdV3CMCgkC2CLdX3CLCKfLCLBEkC2CLKVLBLDdb3CLCHBDLCLKdLBLCdA3DLC'
        'KELCLBKCLFLEdZ3CLCikC3CKdK3CLCKhKBLBFBDLCLCkC3CKdd4DLBdI4CKCdM4CKDdP4BKDdC4EKDDBCKCKkkC4CK'
        'fB9JFKAkC4CKJmC4CKdG4CKCI9G5FJHmC4CJK8J9JFhBDKCKei94FIdE4CKCdf5DKB8kC4CJmkC4CJG9D5CJBBCJCJ'
        'd859JEemD4DJFmC4CJjBCJCJE9C5CJgmC4CJf996FJDmC5CJC9C5CJ6kC5CIokC5CIlBCJCIh8C6CJimC5CIBmC5CI'
        'K5ICIC9BBIDIgiC5CIK3ICIC4kC6CIiiC5CHA9B6DIj8C6CIqkC6CIkiC6CHIiF6FG9mC6CInBCICI7BCICIkmC6CH'
        'l8C7CI2kC6CHK1HCIC5BDICHpBCHCHGiB6DH7mC6CHskC6CHd67CHCmmC6CH89C7DHIQICGCn8C7CH3BDHCHd47CHC'
        '5mC7CHEiD6DGmiC7CG0kC7CHISHCGCrBCHCHAiA7EG69D7DHukC7CHomC7CGIbHDGCch89GDp8C8CH49D8CGCiD7DF'
        '3mC7CGd28CGC1BCGCGqmC7CGtBCGCG8iC7CGIUHCFC29C8CGr8C8CG'),(
        'SeC0CNUeC0CNQeC0CNOeC0CNWeC0CNYeC0CNMeD0DNaeC1CMKeC1CMIeC1CMceC1CMGeC2CLMQMCMDeeB2DLMgB2DL'
        'MSLCLCRgC2CLMOLCLDKgC2CLOgC2CLTgB2CLWgD2CLLULBLDEeC2CLYgC2CKMWLCLCIgC2CKagC3CKgeC3CLMYKCLC'
        'CeC3CKcgC3DKGgC3CKeM4CLDMMKCKDLKKDKDeK4CKDeR4CKCeO4DKDieC4CKegC3DKEgC3CKLIKCKDeI4DKDAeC4CK'
        'eT4CKCMaKCKBeG4CKCggC4CJLGKCKCCgC4CJeE5CKCkeC4CJeV5CKCLEJCKC8eC4CJigC4CJL7JEJDAgC4CJeX5CJC'
        'meC5CJeZ5BJBLCJCJCeb6BJBLcI9IE6eC5CI8gC5CIoeC5CIeC6BJCkgC5CIL9IEIEL5I9IFJ8DICJe76EID6gC6CI'
        '4fC6CImgC6CIqeC6CIH8CICIogC6CH2fC6CHTcC6CHF8CHCHe57AHEVcC6CHJ5D7CIe97DHDRcC6CHseC7CH4dD6CH'
        'PcC6CGcc97EGNcF7EGqgC7CHXcD6CGD8CHCHZcB6CGH5C7CHg8BHDH0fC7CH2dC7CHL3HCHCueC7CHi8CHCHNUHBGC'
        'F5C8CHsgC7CGB8CHDGKMHBGDk8CGCGKOHBGDKSHCGC0dC8CGD5C8CGKQHCGDe38CGCL1GCGCg5B8CGIcE8EFugC8CG'
        '98CGDGm8CGCGNKGDGDi5C8CGNIGCFCB5C8CGe18CGC78CGCGk5C9CGcT8CFCo8CGCGQgC2CLNGGCFCgcA9EEN7GCFC'
        'UgC2CLcN8CFDKWGCFC58CFDG95C9CFcV8CFCcR8CFCedA3EKm5C9CG')]],(
        'RYC0COTYD0COPYC0COVYC0CNNYC0CNXYC1CNLYC1BNZYC1BNJYC1BNbYB1BMHYC2CMdZE3DLdP3CLCdN4BKCdR4CKC'
        'GTKCKBFVKDKCFZA4DKGRKCKCdL4CKCdT4CKBgaC4CKQa85GISaE4EJdJ4CKCbaC4CJDaD4CJGMKCKCiaB4CJUaE4DJ'
        'GOJCJCdV5BJCZaB4DJdH5CJCdX76HGWaC4CJJaD4CJGKJCJCBaD5CJHa95FIdF5CJCkaC5CJdD5CJC9aB5DIGIJCIC'
        'maC5CILaC5CI7aC6CIOaC6DIebF6FHdB6CICFXH8HEoaD6DIGGICICGEICICGCICHCqaC7CH5aC7CHGAHDHCd97CHC'
        '3ZC7CHFbB7DGG8HCHCQc8DHBsaD7CHAYB7DGd77CHC1ZC7CHe58CHCG6HCGCG4GCGCEOHDGDfYD7DFuaC8CGe38CGC'
        'G2GCGCkYD8CGETGBGCiYB8DGmYB8CG8YB8CFe18CGCDYE8DFEMGCFCRXC2CLPXC2CLG0GCFCTXC2CLNXC2CLbW99EE'
        'VXC3CLLXC3CLoYD9DFHVGCFBXXB3CKJXC3BKgcB8DFZXC3BKEQFBEDEDFCFC9OBFDFDWFEED6YD9DFHXD4DJ3bC9CF'
        'GQKCKCHc9CFBEFFCECReAEEDEBFCECeJ5CJCmE9DFDYaB4CJ4U9CFCfVABFCTcFCFBEKFCECkTEEEEeH5CJC7NBEDE'
        'eL5CJCYcAAEDEHFBEDeP6CJCAW9DECeN6BJDeR6DJC0bBADEqYCACEeT6DJCBPCECEicB9DEeF6CICMaB6CIE9FCEC'
        'cP6CIC8VEEEDjOEDECcR6CIChMACEC4WADECmCADEDqCEBEDeD6CIC')]],['receiving',['pneumatic',(
        'SPCOCNUPCOCNQPCOCNWPCOCNOPCOCNYPCOCNMPCOCNaPCNBNKPCNBNTZC0CMRZC0CMVZC1CMcPCNBNPZC1CMIPCNBM'
        'NZC1CMXZC1CMePCMBMGPCMBMLZC1BMZZC1BMbZC1BLJZC1BLdZC2BLgPAMDMhS2CMBHZC2BLSbB1CLEPELDMDTMCMB'
        'QbC1CLObD1CLhU2CMAUbD1DLhW2CMADVMCLAfZB2BLWbB2CKMbB2CKDRLGLEYbC2CKSRCMCLDXLBLBFaD2BLKbC2CK'
        'URCMDLQRBMDKhY3ALDFRGLFKNRCMCKabD2CKWRBMDKIbC2BKLRCMCKJRBMCKHRCLCLcbC2BKiQ4FLEYRBLDKebC3BK'
        'ha84FKDZI6IIaRCLCKFYH4FJcRCLCKCPIIIHeRBKBKBSKCJBjT4CJBjV4CJBjX4BJBBUKCJBDbB5DJBXJCJBSjCKCI'
        'UjCKCIQjCKCIWjCKCIOjCKCIYjCJCIMjCKCIajCJCIKjCJCIcjCJBIIjCJBIejCJBIGjCJBIjZ6AIEBZIAIDgjBICI'
        'EjDICIdU6BHBhl6DICiO8GGGfTA6CHClHDICPhCICHNhCICHRhCICHLhCICHCjFGFGij8GGGJhCICHThCICGHhBICH'
        'CnHBHBRqC7CHPqC7CHVhCICGTqB7CGin7BHBNqC7CGElGGFFVqB7CGFhBHCHXhCHCGXqB7CGQlBHDGfWAHDGOlBHDG'
        'SlBHDGUlBHDGZqB7CGMlCHDGLqC7CGZhCHCGDd7CHCGlDHDGKlBHCGWlBHDGIlBHCGbqB7CGGcA7EFYlBHDGJqC7CG'
        'bhCHCGalBHDGHqC7CGNNCHCFjl8CGCDf8EGDLNCHCFEnGAGDPNCHCF'),['workbench',(
        'TPDOBOVP8NENRPGNFNPRLKKJXQ4LJKOTNHMGYS1GMENVNENDTYC0AMTS91DMYU1BMAVUNEMCNXNCMCSU1FMCVY91DL'
        'YW27KFNZL8LFXY73GKRY73GJPPIKHJTW9MDKVSI5HIPbF3EKgXLCKBRa3BKDgVLFKDhSJIIHjQHJGJNRJHIHMTKGJF'
        'lPFKDJgZJ7IFRc94FInPCJBJlYD4BJaU4AICnYB5BJZY67IFjZ59JDhbF5EIRRFJFINbH7GGnSC5CJlU5DJBfTJFHE'
        'PVIFIFTNCJBIZQ6GHFjSHHGGPZD6HHXO8IFHTc77GHpP9IEIjcB5CInVCJDIPiC5CHeXJCICRiC5CHNiC5CHpY96DH'
        'TiC5CHhQGHFHXa87FHViC5CHFmBJDHXiC5CHLiC6DHrR6FHEVc87FHaW78GFaS6EHCjX79HEDmCJCHWeDHDILXIDHC'
        'Hm9IFFJiD6DHsT6DHCPoCICGWW89GGZiC6CHYdFHEHrX78GFVoCICGToCICGRoCICGHiC6CHNoCICGBmCICGrV7AHD'
        'eVIDGCVNAIDHLoCICGRW7DGEpUHDHCUfCHCIFiC6CGeZHAGDJoCICGlS88GEXoCICG9mCICGHoAHEGabHFGElcA7DG'
        'DiC6CGZoCICGbiB7CGrP8FFFLVHEGDTa8BGFtV7BGCPXDDHGBiC7CGdiB7CG7mDHDFLZHCGCSfAGDHiUFFGEQmCHCF'
        'bZHCGBbnCHCGfbG8EEFoBGDGSmCHCFOmCHCFUmCHCF8VHDGC8THDGC8XHDGC8RHDGC8ZGDGC8PHDFC9iC7CFfiC7CF'
        'VQ7MFMPdC8EGtR8DGCnc99EFVaB9FGWmCHCF8NGCFCQTCFGE8bGDGC'),(
        'QPDOCNSPCOBNUPCOBNWPBNCMOPFNFMRUC1BMTUC1BLMZMFMEYW1CMAMbMEMCMXMGMEYY1ELCYPBMCMVUB1BLYa1DLC'
        'MdMDMCNSMDMCYc2DLBQREMELXU73FKPUE2CLMVMCLEMfMCLBYe2CLBSRDMDKMhLCLBYg2CKAdaMEKCeYLGJFZU64GJ'
        'MQKGKFdcMDKCWR8LFJURBMCJdeLDKBaP7JHIbR4DLAeWLGJEjPDLCKXi3CKAMjLCKBhPGKFJdgLCJBOYFKDJlPCKBJ'
        'gSKDJBYR8KGIdiKCJAWY7JFHbT67IFkUB4BJKbKDJCQYCKBIKdKDJCfUKCJDLSJCJBnPCKBJLlJCJCKfKDJCZi4EIC'
        'UnC4BISnC4BISYCKBIQnD4CIUYBKBIdkJCIBmUB4CIKZJEIDgWIHHFWnB4CIfaJGHFMOGIFIQNCJCIKhJDICOnD5DI'
        'Yk6GHFSNCJCIUNCJCIiUF5DIgYFJDIWb7IFGjRDJDIpPBJCIKjJDICoUA5CIYnB5CIfcIGHFWNCJCIWd6GGFMnE6EI'
        'fQIFIDUbCJBIWf5DHCak7HFGQbBJBISbBJBHOWHGGEONDICIfeIEHCTpC5BHWW6EHCRpC5CHOaEIDHOcFIDHYNCIBH'
        'qUA6DHVpC5BHfgICHBNlH9HFpb6DHCrPBICHenC6DHpZ6EHDPpC6CHlRDIDHpd6CHBam6AHCfiICHBXpE6DGglD6EH'
        'pf6CHBqX6CHCaoA7DGgnD7EGph7CHBjnC6CHiYAHDGsUA7DGcP8FHElnC7CGjNCHBGrZ7CGCkZ9HDGhbBHCGUdCHBG'
        'rb7CGCnZ9GDGWl8AGEcYHFFDnnC7BGMp89GEqR9GFFjbAHCGtS7BGD')]],['push',['from',['workstation',(
        'RJC0CMPJC0CMTJD0CMVKC0DLNJD0DLXKB0DLZJC1CLLJD1DLUQC1DLSPD1DKWQC1DKQPD1DKJJD1DKbJC1CKNPD1DK'
        'YQB1DKLPE1DKaPB1DKHJD2DKTLD2EJQLD2EJdJC2CKOLC2EJcPB2DJJPE2DJFJD3DJfJB3DJXIC3CJHOE3EIVIC3DJ'
        'ePA3DISRC3DIhJB3DJMLD3EIDIE4DIZLD3EIENE4DIgPB4DIQRD3DHbLD4EHdLC4EHjJB4DIQUBJDJiOA4DHeNA4EH'
        'OUBJDJfLB4EHBID4DICME4EHSUBJDJDKE4EHJNE4EGLTBJDJFLD4EHkOA5DHgNB4DHJTCICJORD4DHKLE5FGVMB4FG'
        'FPD5DHaRB5DHHLD4DG9ID5DHcNB5FGhLB5DHUOB4EGlJB5DHLND5DGBKE5EHUUBIDIjMB5EHYOC5EGFHE5DHlMA5EH'
        '9KD5DHAME5EGmOB5DHHQD5DGCOE5DGHTCICIHHD6DHLXD6DHMRD5DG7ID6EGNXC6DHnJB6DGJXD6DHcRB6DGnMB6EG'
        '7KD6DGJHD6DGXMC5EFWOC5EFPXB7DH8MD6DGaND6FFHWE7EGiQA6DGWUBHCH5JD6DGRXB7DHlHB6DGpJB7EG4d7FGE'
        '5HD7DG5LD7DGAOD7DG5f7FGE3b7FGEjHB7DGLHD6DFnHB7DGTXA7DGpLC7EGFSBHDH2Y8EGEoOC7EG1W8FGEhHB7DF'
        'SND6FEFWE7DGNZC7CG6h8EGEeRB7DG8i8EGEpHB7EFNNC6EEPZC7CGVXA8DG3IC7DGfHB7DFRZB7CFXWA8EGDSCGDG'
        'LZD7CG0U8EFE3KD7DFZWA8EGqNC7EFKRD7DE8OD7DF8k8EFErIC7DF'),(
        'RUCOBLTUCOBLVUCOBLPUCOBLXUCOBLNUDOCLZUCOBLLUENDKbUCNBKJUDNCKQKC1BKUQC1CJOKC2BKSQC1CJWQC1CJ'
        'dUBNCKSKC1CKQQC1CJULC1CKYQC1CJHUBMDKWKC2CKOQC1BJaQC1BJYKC2CKFUBMBKMKE2CKMQC1BJaKC2CKcQC2BJ'
        'KQC2BJfUAMDJKIL9KCeQC2BJDUBLCJIQC2BJcKB3CJhUCLCJgQC3BJKKI5IGKGKAKCRMC2CIUJD3DJGQC3BIPMD3CI'
        'BUCLBJNMD3CIKEKBJCjUEKDJiQC3BIfH4BJBWMD3CILWJGJDYMD3CILMD3CIfF4BJCEQC3BIlUDKBIaMC3CICLB4CI'
        'eK85FI9UCKCIELA4DIAKC5CIfD5BICkQC4CIJCJAIDCQC4BHNWHHHFcMC4CHQOD4CGHW8HJESOD4CGOOD4CGnUCJBI'
        'fW6FJCUOD4CGWOD4CGDJ77HFMOD4CGLYICJCYOD4CGGLB5CHCH5CICKOD4CG7UBJCHRWDIGGaOD4CGTWEIGGVWAJFG'
        'gB5BHC8KB6CIJAIBHDDW8HGFjWHGIDmQB5DHJME5DGIOD5CGcOD5CGAQC5CHAMC5CHYWEIFGFW9IGFpUDICHPWBIFG'
        'GJ97EHCF6DHCaWAIGFGOD5CGg96BHDMIH8GFNYHBIDmKE6DHeOC5CGiGICHCgJ7AHEcWAHHFeMB6CGJ8IBHDfY7DID'
        '5UBICHoKD6DHdI78FFIY8FIEEOD5CFg76BHC8QB6CGgOC6CGkKE6DG8MB6CGiIHBHDiEICHC6KB7DHiYGEHCHH7AHD'
        'BD7DHCOaF8FHDY7CHCCNC6CFBWBHEGoQC7DGrUDHCGhWEGHDiOC6CG')],['conveyor',(
        'SRCOCMQRCOCMURCOCMWRCOCMORCOCMYRCOCMaRCNCLMRCNBMcRCNCLKRCMBLTNC1CKeRCMCLRNC1CKPNC1CKIRDMBL'
        'VNC1CKTLC1CKWLC1CKRLD1CKXNC1CKYLC2CKPLC2CKZNC1CKaLC2CKgRCMCKbNC2CJNLC2CKNNC2CJcLD2CKGRFLEK'
        'LNC2CKJNC2CJdNC2CJiRCLCKeLC2CJLLC3CKHNC3BJfNC3CJgLC3CJJLC3CJkRCLCJER9KEJhNC3CIFOC3BJGUKDKA'
        'iLC3CJmRCKCJjNC4CIkLC4CIDNB4CIHLE4EICRBKCIGWJCICoRCJCIlNC4CImLC4CIBNB5CIGIIBICnNC5CHBLB5DI'
        'ARCJCIUTDJDHoLC5CHqRCJCIWTEJDHSTDJDHFMC5CHYTDJDHaTEJDHDI6BIC9NB5CHQTDJDHET7FIDcTEJDHGGIBIC'
        'DL96FGDG6BICGYICHDGEICHCpNC5CHSJD5DGaJD5DGeTEIDGqLC6CHQJD5DGXJD5DGcJD6DGsRCICHOTDIDHDE6CHC'
        'UJD6DGgTEIDGGCICHCeJD6DGITGHEGMTDICGiTDIDGHaIAGDDC6CHC9LC6CHOJD6DGgJD6DGrNC6CG7NB6CGEV8CIB'
        'sLC6CGHcHAGEKTEICGkTDIDGG9HCHCuRCICGiJD6DG8RCHCHDA7CHCHeH9FFkJD7DGMJD6DGtNC7CGmTDHDGG7HCGC'
        'IJF7EFuLC7CGKJD7DGIgHAGED87CGCmJD7DGHPD7CFoTDHDFG5GCGC7LC8DGD67CGCJeGAFEoJD7DFIVGCFADf8DGD'
        'DPB7CF5OB8DFJPC7CFIXHBFBVPC7CFTPC7CFRPC7CFqTDGDFD48CGC'),(
        'TZB0ELRZB0ELWUC0DKVZB0DKPZC0DKTNB1DLUUC0DKVNB1DLYTB1DKXZB1DKRNB2DLNaC1DKSUB1DKiZLGKFRbB2DJ'
        'aUC2DJPjDMDKNjDMDKPOB4DLRiDMDJhbKHJGTbB2DJPbB2DJXNC3DLLaB2CJjXLEKDLjDMDJTiDMDJBS49KEZZB2CJ'
        'edKHIGcUB2CJBQ48KFViDLDJNOB5DLbgIJHHQTD4DKLPC5CLXiELDJRkCLDJZhGKFIJjDLDJdfJIIGkVLCJCUQCJEL'
        'VbC3DIPhDLDISQCIDLfWA4GIgdJHIFBU49JETkDLDIJPA5EKWQDJDKNhDLDIETJ9JDdWC3CIkTKCJDCO67HGJa94EI'
        'YVC3DHQQDHDLVkDKDIZNC5DKeUC4DIEVJ9JDkRJBJDbeIIHFLhCKDIAW58IEHjCKCIZjFKEIERJBJEOTD5DJbWC4CI'
        'bZC4BIXbC4CHbiHIGGgU86HHkZJFIEFPI9HGYQDHDKXkEKDHfbIGHG9a68HFOREFDLHV87GHUSD8DKXgEKDHZfGJFG'
        'aSB8DKffIGHE9c59IDNYD5DHkPI9HFAY77HFdhIGHFhR7AIHSSD8DKHX87GHHa85FGWSC7DJKVD6CJcSA8DKNlDJDH'
        'LlDJDHJlDJDHlXJDIDPlCJDHFkDJCH9e5CICMRDEDLjbIFHFSgDKDGJhCJDHHlDJDHaPDDDKUgDKCGhP8BHHZXB5CH'
        'MUD7DJKRECDKFNG8FHIR8AGIgZGDJFdQCBDKiVG9JEEXH9IEeSB8DJOVD6EILYD7DIHT89GIhXGAJE9U79HENcB5CG'
        'fQB9EJHPC8FIFZF8IFbNC8DJdYC6CHkNIAHDJYA8DIBaA7GGQVC7EH')]],['countertop',(
        'VdCOCLTcCOCKXcEODLPcBOCKRcBOCKNcBOCKZcGNFKLcBOCKJcBNCKbcILIITeCNCJHcANDKXeENDJReCNCJPeBNCJ'
        'NeBNCJFb7LGJLeBMCJOVC2CJRWC2CJcaJIJGMVC2CJDZ4FKCTWC2CJQUC2CIDb6JHHZeGLFIJeBMCIFd9LFISUB2CI'
        'VVB2CIPXC2CISIAKDJNXC2CIShC2CIUJAKDJVhC2CIYhC2CIQIAKDJQhC2CIKUE3DIWJAKDJahC3CIOhC2CIRYC2CI'
        'NTC3CILXD2CIchC3CIMhB2CIIUD3EIRjC3CIXVB3CIPjC3CITjC3CIOIBKDJVjC3CIKhB3CIehC3CIGUA3DIHeALDI'
        'YJAKDJVXC3CINjC3CITYC3CHIhB3CIeaIHIGXjC3CIDX59JDMIBKEJUTB3DIghC4CILjB3CHdcIIHGaaJGIFGhB3CI'
        'PZD3CHJWF4EHZjC3CHWTA4DHDd8JFHihC4CIHSA5EIJYD4CHJjB4CHjTHIGIEhB4CHXXC4CHNZD4CHaK9JEIBb9JEH'
        'bjC4CHPSB4CHeYJFIEVZD4CHJSB5EIRnCKCILSD4CHRSB4DHPnCKCIChC4CHTnCKCIZVC4DHUHAJDIKICJEIdjC4CH'
        'HjB4CHNnCKCHVnCKCHkgC5CISKAJDILnCJCHXnCJCHFZ6EICEV77HFYTA5DHkRIEIFAhC5CHJnCJCHfjC5CHVbDJCH'
        'ZnCJCHLZC5CH9bBJCHWHBJCHQKAIDHFjB5CGkPIBIDbnCJCHbeGIGEFX77HEHWF5FFhjC5CHHnCJCHmgC5CHNGBIDH'
        'FSC6EH8hC5CHdnCJCHXZD5CGaIBIDHcKBIEHkMIBHEYL9IEHgYHGGE'),['let',['designated',(
        'MV08MGNT08MGWWOEMEMX09MFWYOEMDXUOEMFNR0AMFWaOCMCOV18LGXSNEMGVUNELFMZ1BLEOP1ALEVcMGLEPT28KF'
        'YWMELEPR29KERgEMFLLT29KFTeIKIIPgALFKMb2DKCON2AKDVSMDJFThDLDKReELHJXQLDJGYaJ5HIRiBLCKOe7JHI'
        'UaLEJDVeKIIGaaG4DKOX39IFMd4FJEViCLCJUYLEJDXcKDJBUWLEIDKX4AIENg8JFJQP49IEPL4AIEYYKAIDTcJGHE'
        'KZ4BJDQN49IEcbF5EJPiBKDJXiBKCIKb5CICMP4CIDZRJFHFVgGJEHKV5AHFVQKBHETjBJCIZPJEHEZjBJCIXOJCHE'
        'PJ59HEZTJEGFLf7GGGKd5DHCecF7FHOc6FHDbjCICHOZ5BGDRK78GFRrC6CHTrC6CHPrC6CHXeIGGEVrC6CHNrC6CH'
        'NL5BHDZNIDHEXrC6CHLrC6CHRI88GFUJD7GGZrC6CHJrC6CHLR6BGDWKF7FGNiAIDHbrC6CHacH8FFdjDICHHrC6CH'
        'MN6CGCPH79GEbOHEGEdrC6CGRR69FDgdF8FGRtC6CGOtC6CGTtC6CGSM98GFFrC7CGVtC6CGXMHAFERG89GETHB8GG'
        'MtC7CGULD7FGXtC7CGVOHAFDKtC7CGfrC7CGbMHDGEZtC7CGDqC7CGWIE8FGRcFGFEItC7CGZLHAFFbtC7CGLh9GEF'
        'RE89GEXgFHDFXkBHDFGtC7CGfiDHDGNJ7BFCdtC7CGDsC7CGBqC7CGZhCHCFbQGEFEeaE8DGhrC7CGdLGDFETEA9GE'
        'SO99FEPF8AFDYJF9EFSaHDECftC7CGQV79DETCAAGEbKGCFEBsC7CG'),(
        'MS0BNCYUOFMEXWOEMDMQ0AMCMU0AMEXYODMDZSNFMEMW19LEMO1BMDMY1BLDWaNFLDZQMFLEMa2DLCZWMELDMM2CLD'
        'OV2AKDWcMFKFWUMBKDNK2EKEZOLGKFMc3EKDOT37JFOM3FJGSTE3BKYaLDKDVXMDJDaMKGJFQSE3DKVeKHIGUTC3BK'
        'KX3AJDNI3DKDKZ3CJCOR84FJTfHKFJRgDLDKaUKFJENe4HIGbOKFJEKV3AJEPf8KEJXSKBJEOX39IEbQKFJEPK4FIF'
        'KS4BJEUcJHHGLK4CJDNG4CJDQN6IGIKb4CJCZYKDJCSOAJCJbKKEIEKQ4CJDReDKDJYMJHHGPh9JEIXeKEIENg6IGG'
        'QUC4BIThGJFIYcKCIDLe5EIEVgIHGGSVD5AILI5DIDUOCJCJcMJFIFOc5GHENE5BIDOO6CHHWNEIEIbIJEHEZKIFHE'
        'OZ5BHDKO5CHCPI5DIDRiDJDIUaJEHDSMAIDIUVF6CHbSIEHELG6DHDdHIFHEUMCICINC6BHDdJIEHESRD7DIbGIEHD'
        'KM6DGDLg7FGENi8GFFdFIDHDVR99GGLE6CHDXgHEGEPG7CGDPjAHEGXPEFHFJd6CGDQQD9EIOA7AGDZIHEGDdDHCGD'
        'MA7BGDLC7BGDWLFGDGO88AGERK8FEFPE7BGDViGFFEbEHCGDdBHDGDTjEGEFP68AFEZeHBFDPC8AFDJf8CFDd9GCFD'
        'M88BFDScEGCETYHCEBIb8AEDN69AFELi8EEEbCGCFDQW89DDQcAGCEIZ8BEDd7GCFDfHFEEEQ49AFEZGGDEDfDGCFD'
        'VYMCJDeLFDEEO49BFDQA9AEDdOFEEEZgGCEDfFGDEDacFAEEQ89AEE')],['the desk',['whiteboard',['magnetically',(
        'TUC0DMVUC0DMRUC0DMXUC1CMHX1BMBPUC1DLbZMFMDHZ2EMCHV29MDZUB2CLabLHKENUC2CKbXMBLDHb3FKEQcBMDJ'
        'ScBMDJOcBMDJUcCMDJHT48KFMcAMDJLVD2CJWcCLCKdXLDKDXWC2CJVWC2CJKc8KEJYcGKEJZWD3CJbUE4EJTWC2DI'
        'MXB3CIKTG4FIRWB3DIOWC3CIcbKEJDQYC3CISYC3DIUYB3CHKXB4CIdVJAJEOYC3CHJa5FHHdZKEJDJVC4FIHR67IG'
        'adJFIGJRH7HGWYC4CHTeBJDJReBJEIZZJCIFId6FHGVeBIDJFX5CIBPeCJDIXeDICJFV5BICbSB5EHNSD5CHFZ5CIC'
        'PSC5CHNeBIDIVSC5DHdTD6GHZSA5DHRSC5DGTSC5DGXSB5CHLeBHCILa9EDJFT7AGDHP99GEZfFGEGJPF8GEXaEECI'
        'LRG8EEdR98GFNaAEDIFb7BGDGd7BGEWgBGDGVLBGDGUgBGEGJfAFEGSgBGEFPaBEDHXLCGCGVaDECHTLBGDFNgBGDG'
        'QgCGDFLgCFDFSaCFDGdP9AFDfVFCFDIX39KDbWK8KERLCFCFZLBFDFLPFBECfTEAFEQWB3CIcdFBEELTF4DIJTG5GI'
        'JNDAEEfQAAFEidD9EEYhDFDFRnCACGaoCADFHfADEEEdA9DEFR9BECdnBADFToCACFfOABFDPoCACFJhBEDFYoCADF'
        'bQA9EDLoCADFNoDADFbfEDEEdN9CEDJZ5DIGfoBADFJoCADFbLBEDEWoCADFMYA5DHZXE5DHBdCADEFoCADFPLCFCE'
        'LNFCEDahDEDEedDADEHoCADFdpBBCFXYC5CHDoCACFibDAEDHNBAED'),(
        'TVC0DMVVD0DMRVC0DMPUD0DLXVC1CLZZMGMENUD1CLFX2BLBFV2ALCaXLBLEYbLHKFFZ3DLCFT39LDLUE2DKZVF3EK'
        'RTC2DKTTC3DJPWC2DJKWC3BJbZKEKDMWC3CIQbBLDJObBLDJWXD3CJJUG4EIGb5HJFMcBLDJFR58JFIRJ7IFVTC3DJ'
        'KbAKDJScBKDJUXC3CIIb8JEIIWD4DIYXH6HHWbHIGIUcCKCJQYC3CHSXC3CHGP67IGOYC4DHabJDIEbVG7HHXTB4DI'
        'HTE5GHXZJEIEMYC5CHJPJAIDHZ6DHHEb5CIDXdIFHGKSG6FGcXICIEZTB5CHQdBIDIOdBIDIDX6BHCKYB6CHSfBHDI'
        'KdBHDIUeCHCIQfBHDHMSE6DGHd8FFHOSD6CGOfBHDHDZ6BHCTLBHDHMaBHDHWfDHDHbTB7FGDV7BGDVLBHDHMeCGDH'
        'UgBHDHFd8CFGUZD8CHXMBHCGSZC7DHZdGCFGHNA8FGRLBHDGJNGBGDKfCGDHcR89GEZMBGDGIfAFDGdP8CGDMgCGDG'
        'DT8BFDYfFEEFGfAEEFdTB9FEdVEAGEPLCGDFbMAFEFQhAFDFGX3AKDWhCFDFShBFDFbdE9DFGV48JEbO9DFDOWC2CI'
        'eR9AFDHhBEEFDdA9DFKhCFDFecC9CFGR67IGgdC9DFaRA9EDdN9DFDBcB9CFNLCFDFLMEEEDicC9DFOhCEDFXKCFDF'
        'SbCKDJ9dC9CFdnBADFbnCADFUnCADFkcCAEEWnBADFVNBFCEIXB5DISIABFDDRAAEDYhDEDFmcCAEELnCADEgbBADE'
        'cbEAEDUbDICJfnBADFEPAAED5cDADFLQFADCSnCADEYnBADF7dCACF')],['release',['stool',(
        'QaJNHLNbNGNDSZBOEMJc1EMDUZ6MGLTb2DMFHZ6MFLUSC1ELSd54IJWUL6KGOdM9LFOSJ4HJFZCMCMSSB2ELNQK4IH'
        'QTF2EKJa3IKFQeE2DLLQI4IIYUI4HJDaMFKDXWJ6IJMSJ5HIQRG3EJEcL8JFWSH4HIWZFLFKGS3ALCJPG5JIUQC3EJ'
        'FV65HHMOJ6IFaUD4EKDVD3CJLeAKEJOUI6FJGdE4DKGQ4AKDTX6HIHPPI5GG9QLCJDWQB3FIYSJ7IFSQD3DIHb5HHH'
        '8SKBJDYYJGHHMZH5EISU95GJVWJ9IGNWDJBKBUG5FIZWH7GJJRG7JGUUE5HIJe4CIFKNG7JFLVAJDJHO95GIBSI8HG'
        'MgBKCIDYIGGIMMH7IEET86GH8UJAID9OJDIEbS87HGQcHBGJBQJBIEONI8HEFX8GEJLJE8HHPWGHEIKLF8JEBOJEHF'
        'WO96GGCcICIEOZJCGGcQ6CIELcBGJEXDDIEIFO6BHEEeH9GGBWE7FHQYHGEHaYIFHFER79IEIWHBICROF6DGJUBHFH'
        'KYF6CGZKB7EIYQG9IEUd79HDOfHCGHUOC5EGNKF8HFKgAICHbJ97GHHMA7GGZECHFHJIF8FHdS79HEXM89HDLHE8FH'
        'VDCHEHNID8GH9MICHCcH8BIE9WH9GEXKA8FGbE9GGGBMIDGE9JHBHCSfA8EH9HHBHCcUB7FGXFEFGGOhDHDGQMG8FE'
        'GfFADI9FHBGCYID9FGbWGAGFdF8EGEYaFGEFEgFFEGPDBGFG9DHBGCJGFAGFVb8FGDOGBBGGRCDGDGObMJLHBaGDHD'
        'RWCFDHbO8EFFPKF8FFHKAAHEKDFFGEBKGBGCCeFDFF7QGBGCYOB9GE'),(
        'QTCOAMSSFOCMUSIMGKVQLKJIOT9NCLWONGLEXMNDLBMS7MFKXKNBLBKR5LHJXQLIJHTQGMEKWIM8KEJP3JIHIM1DKB'
        'OXE2CKVGK5IHYOMFKEMWE2CKIK2AKBQEC2AKQR9MEJQXD2BKTFH3FJVMMCKBaQ38JFOR7LGIZS37JGbN2BKCJI38JE'
        'SUFMDJOEA3CKVKM9JDbL2CKBSDF3DKHO3GJEKG55IHMF64GIKWG3EJYU46IGbJ3EKCEOLBJCVEI5GIEMLCJCMQ7KGI'
        'YIL9JEMD84EJIUH4FIXGK7IGEQLAJCEKLCJBQCC3BJaH4FJESWB3BJUIK7IFKE65GHKK39IDHI39IEIG57IGGSJ7HG'
        'EIKDJCLI47IFZF5GIFOCA4CJUOKGIDYD6IHHUWA4CIWV75FHFGKFIEVB8JEIWSIIGGTAAKDJOADKBJKBGJEIRABKBJ'
        'GEJHHGICHIGHOG66GGLO8JEIMAEJDIPP7IGGESKAIDRGE4CINO8JFHKM4EHDNI57HEMK59HDGUI7FGXB8IFHRP7IGF'
        'IR6HFFIWF5CHGL5CHBXX78HEEUIBHCPN8HEGEWIAHDMYE6CGCMH8EGMU9IDFNM7FEGUbB7FGZLICGBWZ88GFFYH9GE'
        '9P7AGDGQI9FDAN79FFCOHAFFKT8HEEPI87EE9R7BGDcP7AFEOK79FDScC7EG9V7DGD8T7CGCbF7EFDQ8DHDGTKG9FE'
        'SYF7EEGCGGFFCKG8EFGaF9FFCQHBGD9X8EGEO8DHDGQdD8DGCb9FFFAL89EFSIF8EEbS8AFEBZ9FFEIbE9EGUZB8FE'
        'CSGCGCK9EGDFcH8EFDWbB8FFQZGAFCQUCNALOdE9DFEdAFEFaU89ED')],(
        'XW1ANBRVCOBMTVCOAMSYB0BMUYB0BMPVCOBMQYC0BMNVCOBMOYC0BMMYC1BMLVCNBMaUC1AMZZBNBMJVDNBMKYC1BM'
        'HVDNBMIYD1BMXY29MEVV9NDLGYD2BMbZGMELXaCMBLUKC2BMdXMDMBOKC3BMWKD2CLcUE2CLFVGLELYKC3CLXU3DLF'
        'aWC2CLTABLBLSKA3DLEXK8KFVACLBLdZJJIIRA7JGKQKE3DKaKE3DKWP4FKDXACLBKdKB4DKR84EKDLFKCKCiS4CKB'
        'ZACKCKLDKCKCLHKCKCiU4DJBMKD4DKfKD4CKZbAKCJbACKCJTb5FJCR64CJBPTCKCILBKCJCdBCJCJVeAJDJiW5FIE'
        'UODJDJWR5DJAiQ59JDXcJCJASd5CJAfBCJCJhKC5CJP85DICDVJEIEjY7IGHd9CJCIR45CIBL9JCICITHHGGhACJCI'
        'P65CIBjKC5CIf9CJCIMT8IFGTgHHGGNO6DIClZAIDIUj87GHkP96FHSTFJDHeVI9HDlKB6CIbbDIBHjACICISM6BIC'
        'R26CHBP46CHCcN6DICHbHGGEnZAIEHTQIDHAKTDIDGNM6CHCL7ICHC9S6BHCIRICHBlBCICHPMIBHCnKC6CHMR7CHA'
        'KJHAHDR06CHCWg7GGFaNICHBP26CHCPA7GFFdP7BHBl9CHCHIhHDHDpaBHDHQPHCHAnO97EGpKC7CHXeHEHClX9HEG'
        'WjE7DHNaAIDG9Q7CHCUTCICGcR79GDIPHCHCnACHCHEZD8DHraBHDGaPHCGBTl7CHCJbGGFE5Z8EGET89GEGkN88GE'
        'ffHCGCP07CGCPaEHDFL5HCGC6b7CGCrKC7CGWN8FGD2OB8CHoMA7EF')]],['meeting',['designated',(
        'QGC0CNSGC0CNUGC0CNOGC0CNWGC0CNMGB0CNKGC1CNYGC1CNIGC1CMaGC2CMRaC2DLWZB2DLTaC2DLPaC2DLYZC2DL'
        'GGC2CLcGC2CLNaB2DLLaB2DLaZC2DLJaB2DLcZC3DLeGC3CKHaB3DKEGC3CKeZC3DKVEC3DKXEC3DKTEC3DKgFC4CK'
        'ZEC4DKFaC4DKREC4DJgZB4DJbEC4DJUYC4DJCGC4CJdEB4DJPEC4DJiFC4CJVbC4DJSYC4DIDaC5CJiZC5CJQYC4DI'
        'NEC5DIAGC5CIOYC5DIpaJCIEXbC5DIocJEIEkFD5CIkYC5CIoeIFIEMYB5DIqYJBIDqWJBIDpPJCICqSJBIDBaC5DI'
        'pNJCICqUIBIDpLIBICKYB5DH8GC6CIngIFHELEC5DHZbC5DHLIB5DHqcIEHEIYC6DHNIB6DHmGE6DHHIB6CHJIC6DH'
        'JEC6DH9aC6DHpJIAHDdXC6DHfXC6DHFIB6DHmYC6CHPIC6DGhXC6DHbbC6DGgHD6CHbXC6DHGYC6DH6GC6CHoHG9GF'
        'DIC6CHoYH9FFZXD6DGHEC6DGkaC6CHHcB6DGmiHEGEJcB7DGRIC6DGraHCGEFcB7DGdbC6DGBIC7CGEYC7CG7aC7CG'
        'FEC7DGLcC7DGmeHEGErQHBGDmED7DGqeHEGDXXC7DGDcB7DGiHD7CGpgHDGDNcC7DGfbC7CG9IC7CGDEC7DGrOHCGC'
        'oFF8EGTIC7DFCYC7DGPcC7DFRcC7DF4GC7CGmaD7CGkHD7CGBcB7DGTcC7DFfDC7DGrMGBGD5aC8DGoWG9FEoRHCGC'
        'BEC7CFqHGAGD7IB7CGoiGDGDhDC8DGVIC7DFAYC8DFrKGBGCmkGDFE'),(
        'SSCOCNUSCOCNQSCOCNOSCOCNWSCOCNMSCOCNYSCOCNKSCNCNaSCNCNISCNCMcSCNCMeSCMCMGSCMCMgSCMCLESCMCL'
        'iSCLCLCSCLBLASDLBKkSCLCKmSCKCK8SEKCJoSBJCJ6SGIEHQQCJDHqSAIEHSQCJDHOQCICH4SHGGFMQCICHUQCICH'
        'KQCICHWQCICGYQCIDGaQDIDG4QHBHDcQCIDG3OH9GE5UHEHDeQCICGIQCICG3UHDGDGQCHCG5WHCGDgQCHCG2MH9GE'
        '3WHCGDEQCHCG5YHCGC2SGFFEiQCHCG3YHCGC2QHBGD1KGAFE5aHCGCsS8FFE5OG9FE6QHDGC3aHCGCCQDHCF5cHCGC'
        'kQCHCG1OGAFE7UGEFE3cGCGCrU8DGD4MG9FE5eGCFCmQBGCF3eGCFCrW8CFDAQDGCF7WGCFD3KFAFErY8CFC0IFAFE'
        '0MFAFEra8CFCsQ8CFE7YGDFC5gGCFCOTCMCK3gGCFCtO9AFE7aGDFCQTCMDKSTCMDKUTCMCKMTCLCKoQBGCFrc8CFC'
        'WTCLCK7cGCFCKTCLCKYTCLCK8QEFDEITCLCKaTDLDKre9CFC7eGCFC2IFAEDuM9AEDcTDLDKGTCLCJ5iFCFCeTCKCJ'
        '0GFAED3iFCFCOmB9DF9UEFDEETCKCJqQAEEEMmC9CFrg9CFCgTCKCJKmC9CF7gFCECQmB9DEImC9CFCTDKCJGmC9CF'
        'iTCKCJtU9DED5kFCEDEmC9CF3kFCECSmBADEri9CECtWACEDCmC9CEkTCJCItYACECAmDACE7iFCEDgmDADEuKAAED'
        'emDADE7OEADDpUAEDDimCACENoCACELoCACEtaACECuSCEEEmTBICI')],['place',['from',['shelf',['refrigerator',(
        'VUOENEWROFMEIKNCNCWPNEMEVWNELEIINCMDIMNBMDIGMCMDTS2BLDXNMELEUO3ALEGJ3CLDIELBLDTU3BLDGL3DLD'
        'IOLCKDXLKELETQ3AKEGN3DKDUM4AKDVYLEJDGH3CKDJQKBJDJSKBJDGP4DKDFF4CJDUK4AJESW5BKEXJJDKEICKCJD'
        'JUKCJDFD5CJDGR5DJDVI5BJDUaIEIESY7CKEJWJCIEYHHDJEVG6BIDGT6CIDIAICICSa9DKEFB6CIDJYICIDScBDKE'
        'YFHCIDUcHDIEVE7BHDSeCEJEGV7DHDI8HCHC3a7DHDF97CHCJaGCHEZDGDID5YHBHDGX8DHDZBFDHD2X8EGE4VGBGD'
        'ZKFDHEWC9BHDSgBDIEVTOEMEUeFEGEF78CHC6bGBGDHZ9DHDKcGDGDYPECHD2V8DGD4c8EGDI6GCGCIcDDHE4e8EFD'
        'ZMDDHD4TGBGDZ9FDHDWA9BGDTI8CGDSO8BFDUhFDGDQeADHDJeEDGDGb9DGDSiBDHDYRDDHEXTFCGEQgBDGE3RFBGD'
        'UjFDGDaIEDGDW89CGC5g9DGDWaFCGDUC8CFDH4ECGC1T9DFDTG9BFDQc9CGDGdADGDWNLDLEVRLDKELeFCFDF59CGC'
        'RU9BFDJgEDGEaGEDGD6dFCFDW69CFCUlFDFD7fFCGDSkCDGDSM9BFDQa9CFDFZACGDa7ECGDUA9CFCLaFCFD6iADGD'
        'TE9CFCWdFCFDJOKBJDQiBDGDFH4CJDUYJEKEY7DCGDH2ECGCFJ4CJD2PEBFDLgFCFDLYFCEDW49CFCIQJCJDJMKBJD'
        'KiEDFESK9BFD1RACFDFL4CJDGfBDGDYVDCFDa5ECFDF3ACFCUWIEKE'),['bottled',(
        'dWODNBaZ0DMBRcNGMEdYODMBaX0DMCab0DMCPfLKKIdaODMBdUODMCaU0DMCSaNGLEad1DMBLhCNBMHb1CMAdSNEMC'
        'dcNDMBNhHMGLHd1EMBaS1FLDaf1DLBGZ1BLBReLIKHPdMHLFdQMELCdeNCLBJh8MELHf2GLESYNELFPhILGKah2DLB'
        'QaMELCFb2FLDdOMELCdgMCLBFd3GKEaQ2FKEHh6KHJTWMDJGNfJJHILjCLBLaj3DLBdMLEKCdiLDKBTcLGJFFf4HJG'
        'IZ47IGal3DKBaO3GJEFX3DJBdKLEKCdkLDKBEZ3FJDTULCIHRWLAIFNjFKDJQYLCJDdmKDKBUYKGHGIX66GHdIKEJC'
        'Jf5IHGan4DJCJjBKCJRUJ9HGTeJGIEDb6HHGaM5FIEFV4CIBDX5GHEDd7IGHKX66FHdGJDICTSJDHHdoJFIDOrC5CI'
        'VrC5BIFh7IGGXrC5BIMrC5CIQrA5DITrD5DIRgGIFHKrC5CIQSHAHGUaIHFGZrC5BIKV77HFbK6EIDIrC5CIdEJDIC'
        'GT5AHDDV5FHDVVIEFHWQFHDICZ6GGFSQHDHHTgIFHDGrC6CHPUH8HFbrC6CHVTHFFHQQGBIHDf8IEGSOGDHHerD6BH'
        'ErC6CHGO6CHCUQFFEIKT88HEXSFHCHgrC6CHdCICHDGm7DHCPWH8GECrC6CHYQEHCHaI7EHDBb8HEGXOEHDHBX8GFF'
        'TiIEHCbpAHEGdAICHCirC6CHTMFEGGBV7GFEBdAHDGITC8HFArC7CHIOGCIDUOEFFHJd6DFAbG8DHDMV97EFQn7CHA'
        'MS98GEGI7DGCYMDHCGd8HCGCfSFHCGQl7EGBQj7FGDTkHDGCAZ9HDF'),['designated',(
        'QjCOBMOjCOBMSjEODMUiIMIKMjCOBMKjCNBMVgJLIIIjCNBLGjBMCLXgHMGJWiFMEKWeKKIHEjDMCLCjCLBLYeJKHH'
        'ZgGLEIXcKGIEYiELCJUkELDJadIJGH9h4DKBAj9KEJAf4CJCSc5GJEccGJFHOlCKCIbfGJEHZbJGHELbCJDIQlCKCI'
        'UeCIIFMlDKCHbhEKDHAd5DID8f5EICSuC5CIdeFJEHUuC5CIQuC5CISlCJCHNZFIFHVZH9HGWuC5CIOuC5CIecFIFG'
        'VcGFIFYuC5CIMuC5CIIZ9HGHNbEIFHDlCJBHauC6CIQc7GHFKuC5CHSa7CIESe6FHCeaGIFGKZBIFH8d6FHDFlBJCH'
        'DdIEIDWkDJCGcuC6CHPaBHHGJbAHFH8j7GGFIuC6CHdgEJDGHXCHEIIpBIDHcaHHFFXaIAGFVXGBHHSTECGIgaFIEG'
        'euC6CHGuC6CHgcFIEGfeEIDGKlDIDGNfB5CGDhIDHDPYFFIFDfHEHEBlCICH7h7FGDAb7CIDHn7EHC7b7FGEKoGHGF'
        'QWEDIGUTEBHHEuC6CHQUEBIHajDICGdiDICGVRFDHHguC6CHPPD9EIgYGHEFKSF9GGNQC9FITYBAIGGZDGHGKfC6BG'
        'SQEBFILUGCHFWVFBHGFXBGGHCuC7CHRYCCIGLOEDFISVEBHHHl9HEFYkCICF7Z7FGENSECGHibEHDGiuC7CGCYACIE'
        'WTEBGGShEHEFfhDICG0bHEGD7X8FGEUVDAHGEbFFGFiZEHDFeYGGEEXYGAEGUPEAFHISD9EI0dHEGDEVADGG0ZHEGD'
        'LQD9FH0XHEGDPgC6BFJXBFGG6d8GEFidEHDFCaBCIDJPEDFHEZEEHF'),(
        'SbOANAQZB0BMJXB1AMOaC1AMZaLJKHNd6MGKbZILGKMYMDMCLWC1CLWY63GJHXB2BLGb2GLDLcAMCLFZ2ELCSZH2FJ'
        'Gd2GKETdMBLDJcJKHIJeMCLBWb4IJFSfHLGJPe7LFJbdC3BKGf3GKEPXFLDKSWGKFJHh4GJESTE3EKUTE3FKYg4FKE'
        'dgLDKCWTB4EKdYFKGJUYA3FJKgLCJBUfIJGHPNCLDJNNELEJYTA4DJQgCLDJLOFKFJOSC4CKQTD4DJZe94EJRNDLEJ'
        'VOCKEJah8JFIYcJHIGdeJ7IGIj5HHGXLDLCIVMDLDITMCLDITOBKEINf5GIERLDKDIXOCKEJEb5HHFMSD5CKYX85FH'
        'diIGIEaUB4DINVA4DIZLDKEIUWDJGIJPHHHGPLCKDIIl6GHFNLEJDIShEICILMEJEHMaG6EHbjCJFHFX68HEZNCJEH'
        'TKCJCHKiIDIDbLCJEHUaDIIFNPEIEIIRICIEKaIGGEGj7HGGYi6GHFaS96EHRPEIFIVKCJDHKSF8FIJNFIFGdkGHHF'
        'bfE7DJPPCIEIbNAIFHfgIFHDcR6AHEEd8HEGaWC5DGcP7EHEWW7DHFHUHFGGcUB6FGZPBHFHfYDIEGWQBGEIJn7GGF'
        'QiFHEHfiHFHDRRE8EHPVC6DHYV87FGFh8HEGLQGFFHDZ8GGFLeGGFFHPHFGEWd8HEFdcC7FGaJDIEGPcCIBGLkGDHD'
        'Oh8GGEfeHEGCUQDGEHKp8FGEeWHDHDdMAHFGYR99FHRdGHEEdmGGGEfkGFGEToCHBGYJDHDGHZ6AFCDX8FGDEfAHDG'
        'Gl9GEFBT8FFEVoCHCGLr8EGDOqGEHDRoCHCGLKCHDGXoCHCGBV8FFE')]]],['leaning',(
        'aTODMCaVODMCaRODMCaXODMCaPNDMCZaNCMCZcNDLCaNMDLCZeMDLBbLMDLCZgLDKBZiLDKBbJKDKCQi4HJFVmDKCK'
        'HdKFJCHfKEJCQg4HIEaHJCLCbZKDJDRk5HJFPe5IHGIbKGIEOg7JGHXmFJEJZkKFJDHhKEJCNe8KFITm9JFJNc8JFH'
        'LfBKCIPc6IHGbFJDJCLdAKDIHjJEJCOi7JFHRm7IHHMa8JEIMhAKDIbbKDIDYYH9JFPk7IGGYVBCMCJdGIFHKaCJCI'
        'HU7CKCZLGCLCZmGIGHbDIDJCYTBCLCHlIFIDSi5FIDHR6BKCJfHIGGcNJEHDHW8CLBQSJCJCZJFCLCHP6BJCRe5GHD'
        'UZB6AJOa7IFGbdJDICQQICICKYBJCIKhEJDHYRBCLCRUIBJCUoCJCIQOIBIDRWIBJCHN7BJDcPJEHDQMIBIDXkHHGG'
        'aBIDIDXdJDHCEnDICIMY9IEHTk7HHFbfJEHDCnCICIIZIGHEYPBDKCMjBJCHXbJCHDQKICICGnEIEHEZA7CIWoDICH'
        'cRJEGDbhIEHDcHIEHDYNBCKCZFFDJCWZB7CIAmCICHKWBIDHJjHGGEXfIDHCCZB7CIFV6CHCRYHAIDIL7BIDa9IDIC'
        'GY9AJEZDGDJDbjIEHCSoAIDHFT6BHDSSHCIDIJ7BHDOY8HEGAWHCICQIICHDSg6FGD8mCICHXhIDGCATHCIDcTIEFD'
        'InFGFFJlGGGEMWAHDGSQHDHEPm9HDGAPGCHDARGCHDGbHCHDSaC7DHAoCHCHGL8AHFAYGAHEJN7CHDPUHDHCQGHDGE'
        '6mCHCHa7HDHCIH7BHDYHCCJCSOGBGFFlFGFFcVHEFDWX89FGANGCHE'),['kitchen',(
        'QWA0CNOWB0BNSV90ENVU71GMMWC0BMXT62HLKWD1CMZR54IKIWF1DLGVG2ELaP46KILYE2DKEUH3FKJYE2DKNYF2DK'
        'GXF2DKcM48KFCTH4GJEWF3EKUWB3DKdK4AKEXR66HHSXE3DJASH5GIPYG4FICVF4EJcO67JG9QI6HHdI4BKDIUE4DI'
        '8OI8IGeG5CJCQU95DHQaJFIDVS76GGTT86FGPcIGHE6MI9IFOaIFIEeE6CICSZJDIDCRH7GG6KIAIERcIGHENcHHGF'
        'AUC5DI7QE6EH5IIBIDNeGHGFTbIFHDUZIDHDLbFIFGeC6DIDAX6DHCPeHGGEJbDIEG6OG7GG8SC6DHZTB6EH5GICIC'
        'CZ7GGEAZ6EGDLdFIFGEa8HFFdA7EHDHbBIDGaN7AHDGTF6EG8V6CHCJdDIEG8X6DHCCb7GFEReHFGELfFHFFEc8HEF'
        'Ab7FGE5EHCHCWYICGCNgGHFFTdHFGDVbIEGDHdBIEGPgGGFEESF7EF8Z6EGDKUD6BGCd8GFEJfDIEF5CHDHCLhEHEF'
        'Ee9HEFNiFHEFXVE7EGHfBIDGFgAHDFc88EGEAd7FFEJiCHDGRgGFFEHhBHDGLjDHDGCf8GEF8b7EGDOUA7CFXaHDGD'
        'YXHCGCbRB8FFCX7CGCPiFGEF5AGDGD6V7CGCVdHEFD8MGAGDTfGFFEHjBHDGFiAHDFDh9GEFAf8FFE6X7DGC68GEGE'
        'b68EGE6T7BGCXcHEFEa49EFEZVHBFCJkCHDF8d8EFDMUC7BF6Z8DFC4KGAFEZZHCFD76FEGENkEGDFRiFFEEVfGEFE'
        'Bh9FEEFkBGDFYP8AFDDjAGDFfI8BFDThFEEEPkEFDF94FEFEY29FEF'),['and place',['coffee',(
        'XSOENDXQOENDXUOENDWWNEMDYONEMDKS0CMCKQ1CMCYMNDMCWYNDMDKO1DMBKU1BLCYKMCLCVUNELDVaMELDWOMDLD'
        'ZQLFKEKM2DKCYIMDLDVSMDKDDO2BKCCQ3DKCKW39KEVcLFKEDM39KDYWLEKDFPLDKCYGLDKDDS3EKDIP3EJDFRLBKC'
        'GNKHIGUYLDJDDU4FJEXaLDJCZSLBJDWIKFIGEK57IGKG4CJCYEKCJCUeKFIFGTK9IFQKBJCKUWKDJDIR3BIDIN4GIF'
        'Ka4EIEKY4AIFGI76FISKDJCKKE4BJCMI5GHGVQKDICWKJDIHYCJAJCEW6GIFIZ6GGIKc4DIDTcJFIEBO5CJCEI67GG'
        'OJ8IEIPMC6CKIL9IDJIG69IFUJFIEJIb5CIFIVA6DJXcJFIEJC5AICNf8IGHWMJ9HGSfIHGGGZ6GHHXAI8IFaJJDIC'
        'PhCJDITMD7CKLf7HGGIE5AIDBS5EIDWeJCIERhFJEIGX7FHHaHJEIDNMD6DJJe7HGGNh9IEHMd6GHFV8G6FHMG5CIC'
        'CK69HEYYJBHDaLJDIDT7E6DIII87EIRMC7CKLC5AIDHd5DIEKA6AIEUgIFHEGVG9HIQ6B6CIIXA8EJEY6FHFX8H8GG'
        'GLGFGITaJDHDKK5BHEWGJDHDO796EHaDIAHDIT6AHEM887GGNjAIDHaFICHDGG78GGZAIAHEBM6BHCV6F7EHPjCIDH'
        'TiGHFGGb6BHFZUIEGELjAIDHKI6AHFLh8HFFK879GFME6AHCM697FGaNIDHCPfCIDHS5D6CHMA79GEJj9HDGRjEIEG'
        'MV6BGCO5A7DHFd6BHDGf7EGDMT6CGCMX6BGDYfG8EFHj9HEGMb7CGD'),['adjacent',(
        'SYJNHLUXGODMLb1CNAQZLLJIWWCOBMPbNEMCJY5MHJLZ2ILFGXBNBMTc92DLVa28LEYWHLEKRcH3FJJa3GKFJc64HI'
        'aVJIIIHcE3CKEXDLCKFaLAKDNXB3BJHZALCJbTKCJFSaJHHHWY6JHHZTKBIGNfDKCJCV4DIFbRJ9IFOZKEIEFcH5FH'
        'ZRI7HGDS76GHYPG5FHcVIGHFPdJCHHUVEJEIFR95FHLd5DIFBT59IEdTJEIEWPE5FHaPH6GGaXHHGGDQ96FHUND5FH'
        'LfBJCIPgDJCIRMC5FHQKC5EHGPA5GGMMA5FHTLC5FHXRG6FHWNE6GGAV5DIDFT96FHSOC6FIIWAIFHHRB6GHNKA5FG'
        'PMA5FHCX7HGGBR78HFNbDIIFVLD5FGUPD6FIYNF6FHLKA5FHdRIAHEIPA6GHRgFIDHVcA6EHSJC5FHcPH9HFUfHGGF'
        'WID6FHPXD5AGUJC6FGJKA6EHJN96GGaNF7GGQOB6FHOO96FHYID6FHNdEIFHXLE6FGNhCICHJgBICHMOA6FHOIB6FG'
        'WeIFGEQIC6EGLhCICHReFBDJHIB6DHXUFFFHHKA7EHLWC6DGKIA7EGcNF7GGYYHGFFWGD6EHKPB8GGSWGHFFMIA6EG'
        'HNA7GGUHD7FGZLE7FGEV7DFHXcIDGCYGD6EGEOA7FFaIE7FGHTC7FGIe98DHVRD7FGYaIDGB9T7BGDFLA8EGAX7DGD'
        'QQA9FHHhAHEGcIE7FGbLF8FFBP98GFSHC7FGLGA7EGJRC8GGFJA8EGSQB8EHePGAGEaGD7EGThFGEFNGA7FFFg8GFE'
        'NQA9FGdKE8FFGVAEEHJGA8EFQGB8FFJiCHCGJUGAGEPiDHCFUFE8FF'),(
        'RIE0FLVHC0DLTHB0ELXIE1FLPHD0DLYKH1GJTJE1EKLYMDLDNHC1DLZHB1EKNJE1EKLWMFKEbHD1EKLaMDLCdJF2GJ'
        'XGC2EKLHC2EKRGC2EKdHD2EKLUKGJHVJ83GIJHB2DKLJC2FJHIB3DKKcLCKDbJ83GIfIA3FJhIC3EJHGB3DJZVCKDJ'
        'FIC4DJPJ94GIIKC4FJDP4CJFNUHIFJDR4CJFjJF4FIDW4CJCbVCKEJXVDKEJfKD4FITUCJDKfGC4DIDL5BKDVVCKDJ'
        'JYJDJFRUEJCKCN5BJEJaJBIEPUEJDJLSJEIGjHD4EIdVDJEJXOBIDKUODIDKVTCIDKFGD4DIaFC4DIKeKDIDCU4AIE'
        'SOCIDJDH95FIZODIDJYTCHDKPOFHEJUFD4EHOLG7GINWHIGHhGC5DIDJ6BJERKC5FIaTCHDKET69HGOFD4DIJWJDIF'
        'NRGGFJlIB5EISSDICJTLG8GIbOCIDJEY5BIDQSEIDJFL6CJFbL87GHMcJBICfVCJDIdOCJDIJFB5DHEN79IGPQEFDK'
        'cTCHDJhK86GGEa68HFSQDGCKWQCGDKBW5CIDNOFHEJMFC5EHcFC5DHLgJCICWL89HHnID5EHUQDGCKaQCGDKYQCGDK'
        'LQGDGJEc5CHEQWEIDIeTDHDJSWDIDIhVCJDHEe5DHDcQCGDKBJ6CIEBL6BHEFV79GGfODHDIkLF7FGdLD6GGBP6BHF'
        'GOA8EIeQCGDJFR7DHHLL98FIIQ9ADJCY79GFHS7CFHpKF6FGBR6CHEgTCHDICe6DHDCc7FGFMeICHCDg6BHDDFC6DH'
        'BH79HEjVCIDHgQCFDJHM8EGGLiICHDmK97GFlGC6DHiQCGCJiOBHDH')]],(
        'QOOHLDPRHNDLOM16KGRMNHLEPJ0ALCSJMIJGbSHLGKWXFLDMaPC2CLRRJLGJWMJKGJTHLJHIUXCMBLQF28KEQH2AKD'
        'YWIKHJNO2BKENRDMEKYLKJHHZSCLDKPYKELDdRJIIIUUF3EJUOIJGJTQIJJHLP3CKEUFJIGHZJKHIFcPD4DKRD39JE'
        'XS7JGIPWKBJGMM75GJKJ48IFLR5HIGaVJGIFYPC4FJSWCKEJWEKGHGLH58IGPD4BIFJL58IGOaJDKEaLJIGGLX58IG'
        'IN69JFbIJGHFWUB5DJIP5BJFRbG6DIRB5AJEOF6AJFMF69IFOH69JEHR6AIEPB5AHFOTJFHGXCJ9HFZHJEIDLZ7DKE'
        'UK6AIENWD7IINdDIGIND59HFYNIFFIKN89IGNYECKFTbE6DITSIFHDNK6CHFXJIEHDdTGHGGWOGEFJGP6AHEFS69HF'
        'cGIFHEfQHFHFWdJCHCQ969HEYYHGGFPeDIEIeOE6EHdIHGGFLT7GFHLV69GGVBF7HGcKHGGFSUE6EHWbIAGFYEIBGG'
        'UMCHGHWfICHCTC97HFRYIFGEVR9GIDeGHFGFEU89GFXAH9GELb9DIFLdAGGGR77AHEVI8BIDS99AIEeEHEGEHT8CGF'
        'PcGAFHWhHDGDcNC7CHNB79GEDW89GFJR7EGFJZ8BHEJX8BHDSODGGGYUD9EHZCF9GFLfEFGHaXGFFEUdHCGEHL79FE'
        'aFHAFFCZ7BGDGN79FES58AGEYdHCGCaNGBFGV9GBHDRdFFFGT7ABHFFWBAHEJdADHGSF9BHDCc8CGDIJ89FEgEGFFE'
        'O97AFDYfHCGCYbHBFDWZGCFFIbBAHEa4DGEGJTBFFGEYABHEW7FDHE')]]]],['designated',(
        'ST0ILGNVN5LITV1JLHRR1JLHMTN5LHUX1JLHPXN5LHQP1JKHQZM6KHVZ2IKHLRM7KHON3IKHPR3IIHQT3IIGOP4IIH'
        'RbL7JGKPK7JHPVK7JGVV4IHINL4HIGRV4IIGWX5IIHXb4HJGQN4GIFINJ8JGOTJ8IGXZ5HHGUT4FHGTR5GHGSP4GHF'
        'MJ5HIGlLKBJESdJ8IFNXJ7IFkJKBJDIPJ7HGXd6EJGJRJ7HGPL5GHFlNKBJDMN7GIGLL7HIGkHJBIDlPJBIEVb6EJG'
        'lRJBIDHLI9IGZd6GHGKJ8GIGjLJBIDkFJBIDSX6FIFSN5FHETbG9IGRG6FIELH6GHFSL5DICQE6FHESZH9HGmTJBID'
        'TfI9HFOJ6GGFSJ6EIDKTI8GFUdF8JFkDJBIDjNJBIDmJIBIDPC6FHEKNGAIGXf9BJGOZI9HFJH8GHFVDIBHEZb7GGF'
        'iFIBHEkBIBHDNRHBHGGJGAHGkTICIDWGIAHDZf8EHGmVIBHDiHIBHDNH6FGEUBIBHEjPIBHDUP7GFFOA7EGEVfE9IG'
        'YPHCHEJF8FHFiDIBGDnRHBHEmHHBHDLF7FGEXKHBHEWIIBHDXMHBHDGNH8FFU9HAGEVhF9HFk9IBHDHGAEIFnPHBGE'
        'ZTGCHEiBHBGDIJCDIFZRGCHFkVHCHDiJHBGDO87EGDi9HBGDFLG9GFFHFBHFID9FHFYhACIFjRHCHDJLECHGT7HAGE'
        'PbHAFFmXHCGDEJGAGFbf9FFFKD8FFEGEAEHFmFGBHDi7HBGDLVHAFDnNGBGDah9EGFVRAFEHThGBGEN67EGDQI7EFD'
        'QdHBGERfGAFEkXGDHDaVGDFFdh9FFFMPDDHFlZGCGCbd9FFFWPCFFG'),(
        'RQC0CMTQC0CMNLNBNAVQC0CMPQD0CMXQC0DLNJMFMCROC1BLNNM8MDZQC1CLTOC1CLSGCNCLPOE1CLUGCNCLVOD1DK'
        'QGDMCLWGCNCLbQC1DKXOD1DKYGCMDLNHKIKGZOC1DKaGCMDKbOC1DKdPC2DKcGCLDKGJ3BKDfPC2CJGH3CKDNQB3EK'
        'eGCLDJhPD3CJDU4AJFOFFKEJdNC3DIJNBKBJdRD3DJTMD3CIFS58IFHL4GIEVMD3DIDW49IFLJJGIEGF4DJCDS5BJE'
        'RMD3CIKRB5CKgGCKDJjPD4DIXMD3DHCQ5CJDPMG5FHfND4DIPIHJGGCO5BIDFU59IEIQE8CLEK68HGfRD4DIDM5BIF'
        'LLIEJCZMD4DHSECJCIlPD5CIEI5AHFiGCJDIQEDJCIUECJCIZICKDHBX69HFhND4CHFD5DIDbICJDHGQ88FJXICKDH'
        'WECJCHBV5AHFHN8HFHbMC4DGVICJCHdICJDHBS5CHDTIDJCHEG5DHDYECJCHfICJDHRIDJCGAZ68GFLHIFHDnPC6CH'
        'hRD6DHLP8CGIjNC5CGkHCIDHDY69GEJKCIBHhICIDHaECICHLNEHGGISD7CIEQ8AHGjRD7DHFB6DHDCK6AGEmHBHCH'
        'BM6BGDpPB7DHcECICG9X7AGEFM8DGGlRD7DHsL7CHDFW7AGDMS98EHrN7AHDPKHDGCHD7DGC9b89FFII7EFCMFGGFF'
        'lNC6CGEO9BGGeECHCGZSC7DG8Z89FEnRD7DGkFCHDGrJ8EGEbSD8DGoHCHDG7b89FFCa8AGE9V7BGDrP89GEAQ7CFC'
        'IG7CFBWSC8DGKTC8BHE98DGDUSC8DGqHAGEFnNC7CFRSC9CHgECHCF')]],['open',['file',(
        'IPODMDTYOEMETWOEMDINODMDTUOELDIROCMCTaNFMEILNDLDUSNELDEP1CLDPV1ELDEN2CLDER2CLCPX2EKEIJMCLD'
        'ScKIKIITMCLCEL2CLDPT2AKEPZ2DLDVUMFKEQdCLCLET2CKDVQMEKEEJ3CKDIHLDKDVWLEKEPb3FJEWSLEJEIVLCKC'
        'WOLEJEQR75GJEV3CJDEH4CJDIXKDJDVYKEIEXMKEIEJFKDJDEX5CJDSeGIGIRaIFJEIZJDIDFF6BJDJDJDIDXQJEHE'
        'IbJDIDEZ6CJDUcJFHEFD6BJDRYIEJEXKJDHEUOHCJDVMHCJDHdHDJDEb6DICJBICIDTQGAJEHfHDJDSSI9GFRWHEIE'
        'FB7BIDVKFBJDYIIDHDGH8BJDGJ7BIDRP98HFHhGDIDYOIEGDOR79EFEd7DICVaIEGDQfFHDGGZDDJDWIGBIEGL7CHD'
        'JdHDGEGXCDJD3b7EHEZKHDGE6bHCGD4dAGEGK9HCHDHjGDHDGbDDJDF98BHCYGGCHEKHHCGDJfHDGDEf8DHD2Z7DGD'
        '7UHBGDDF7CFDWGFBHE6ZGBGDGVCEIDKhHDGDUIEBIDZMHDFD7WHCGDOd9GEGSN9AHEHFFBHDI9FCHD7SGAFDVEEBHE'
        'Eh9DHCRUGBGDNLHCFDHlFDGDZEGCGEK7GCGC2X8DGDLL7BFDF79BGCXEFBGE6dFFEFKjGDFDLdGEEEGN8CGDaHGDFD'
        'XUGDEDGTCDHDSLABHDFP1CLDKbGDEDEj9DGCDD8CFDWCEBGDHPNDLDHDDCHDLfGDFD8YGCFCKJGCFDMQHCED5XFBGD'
        'YCEBGEJ5FCGCWAFCGDHRMDKDFR2CLDHBCCHC8aGCFCUGEBGDJlFDFD'),['warehouse',(
        'ciJMILehJMILggJMILYZC0DNajJMIKYkJMIKaYD1EMWZD1DMifILIKWlJLHKddKKIIjdIKHKUYF2ELYiJKIIahJKII'
        'UmILHJbeJKIIlcIKHJWjJKHISYE3DLcgJKHIgeIKHJefJJHIcYD3FKSnHKGJYmIJHHnbHJHJUkIKGIQYE4DKalIJHH'
        'dQDLDKYgIJGHaQDKEKYQDKEKWnIJHHQoHJGIOYD4DKUoHJGHYXF4FISlHJGIWQEJEJfcJHHGfQCKDJckHIGHMYD5DJ'
        'hQDJEJSpHJGHkfHIGHWXG5GHfaIBHIpZGIGHnRFIGHejHIGGjQCJFJOpGIFHgYHBHIbaD5EHKYC5DIUQEIEIQqGIGG'
        'QmGIFHlRDIFHdaG7FIWhGHFGrYGHFGMqFIFHlTFFHHZSEHGHpbGHFGiXGCGHgiHHFFUaD6DHbSEHEHWSGFGGIYC6DH'
        'OrGHFGeYD7EHpQEHFGjVGEHGndFGFGOnFHEGhaHBGFtXFGFGKrFHEGUSGFGFlPCGEHSQEHDGnPEGEGdSCGEHWUGDHE'
        'ZOCHDGraFGEFMsFGFFnTEEGGhcHFEEcOCHDGnZFFEGiSCDGGXOCHDGUWGBGDeODHDGYUGEGEihGGFEGYC8DGMoFGEF'
        'lVEDGGSaD7CFUUGDGCUiFGEFIsEGEFeWB9GGhUCAGGfSCFEGZeGGEEgOCGDGQQDGEFpOEFEFiOCGDFlaFEEFcWB8FF'
        'SSFEFEKtFFEFVODGDFSUGDFCKpEGEFpSCFFGQsFEEFagJKIIWpFEEEUqFEEEuVEEEFtZEFEFSrFEEFjbFEEEOtFEEF'
        'QaD8CFYoFEEEaWD8EEfUCBFFSWGBFDldHJHJGtEFEFEYC9DFrOEFEF'),['contacting',(
        'XRM4LKYTN6MIVPK2JLSNJ1IMQMH1HMZVO9NFOLH1GMHHD0CLMKG1FLLIE0DLJHD0CLKKF1ELFHD1DLOJG1EKUNI3HJ'
        'IJE1DLQKH2FKaXMCLESLH2GKGJD1DKDHD1CKEJD2CKBHC2CKTPI4HJULG3FJaZLEKECJC2CKXPJ5HH9HC3CJLCALEJ'
        'OD9LEIJCALEIAJC3CJHBBLDI7HC3CJQE8KFIRBG4FIWNH5FIFBBLCITCG5GIPAF4EIGEAKEIVRI6GHM9E4EIZbJGIF'
        'EEBKEJVDH5GHIE9KFI8JC4CISF8KEHDBCKCIK9E4DIaTJ9HECDCKDI5HC4CIZRJ8HFUH8JFGcYKDHEWJ7IGGXEH6GG'
        'I8D4DIADDKDHbbJFHE6JB5CIYdIGHFBBDKDHLF9JFHbVJBHESH9JFGZGH7GFbII8HEQG8JFG8EDJEHG8D5DHNF9JEG'
        'dLJAIDMMF5EG6EEJEHadIFGEdaJEHEdWJDHE4JB6CHYXIDHDXfHGGF9BDJDGE8D5CH3HC6CHeNIBHDTAF6EGYK7HFF'
        'YZIFGER9E6EGZfHGGFVBF6EGO8E6DGdUIDGDC8D6CGILD6DG4EEIEGePICHDZEG8FFbGH8GEeYIEGE2JB6CGVgGGFF'
        'cdHEGEdJHAGD7BDIDGK7D6DGA8C6CGXCF7EFONF7EFWH9HEFXhGFFFM7D6DFXbGGFFeSHDGDNHC6DF88C7CGWdFGFF'
        'SJE6DFQOF7EFThFGEF1HC7DGViGGFF0JB7DGbfHFFE68C7CG5BDHDFfUHDFD2EDHDFG6D7CFI6D7CFRiEGEFE6D7CF'
        'bKHBFDUFBHDFZhGFFEfWGDFE48C7CFC6D7CFQ7D7DFZM8EFDTjFFEF'),(
        'TPCOCNRPCOCMVPCOCMPPCOCMXPCOCMNPCOCMLOCNBMZPCNCMJOCNBMHOCNBMbPCNBMdPCNBMfODMBLEM2CMBFO7KGK'
        'EK3CLBhOHKGJQIC2CKSJC2CKEI3DKBeG3CKBIGLCKCUJC3CKOJC3CKMJC3BKiMKCKCWJC3CJIELCKBeE4CKCKJD4BK'
        'EG4DKCIIK8JEICKAKCeI4AJDYJC4CJiIKDJBjKKDJCEE4DJCeC5AJDaJC4CJiGKCJBDO5FIFjOIGIFEC5BJCLQBKDI'
        'IAI8IFcJB5BJfQCKCIJQCKDIG9D5CJiEJCIBXMC4CHEA77GHHQCJDIUMC4CHZMC4CHfA77GHbMC5CHSMC4CHdMC5BI'
        'iCJCIBQMC4CHMMC5CHhAE6DIKMD5BHfMC6BIOMC5CHhKIFGFFQAIEHIMD6BHCE6DHDhQEIDHjAH9GFQKC6CGkIICHC'
        'GBF7EGCG6EGDkEICHCCC7AHDkCICHCkGICGBkMHDGDdA88FFCL7CGCg8B7CHCI7DGDCA88FFfK9GDGE898EFOHE7EF'
        'XCA8DFTOCOCMROCOCMVOCOCMPOCOCMSHC7DFNOCOBMXOCOCMaCB8CFIKG9EEKBD8CFZOCNCMi8D8DGbOCNBMcCA8DF'
        'VCA8DFdOCNBMGDGCFBGMB8DGI8E8DFKHF9DFUHB8DFMBE8CFMHD8CFGFGCEBAD8DFCKDFAEDe89AEDKFGDEEWHB8CF'
        'cHA9DEOBD8CETQCLDJAAA9DERQCLDJVQCLDJgIFEEDXQCLCJfG4CJBGHGCEBZQCLCJXAA9DEmCFDECQCD9DEPQCKDI'
        'bQCKCJYHB9DENQCKDIdQCKCJbAB9CEfE4CJCcEADCFZAC9CEaFCDDG')]]],['checkout',(
        'Rd0DMCRf0CMCQb1ELGRh1BLBcaL5JJaaJ3GLYWM9MEUcA2AMdcM9LDYYL7LFdeMBLCTg1BLCbcL7JGRj2BLCcgMBLB'
        'Ti2CLBbeM8KEXUK8LFYaI4GJTe28JEWfC39KPd2EKFciMBKBWdB3AKaYJ5HJagM9KDRl3DKCPf2AKDXSK9LFaiLBKC'
        'ZcJ6HHPh3AJDSb46HHdkLBKCPj3CJCWoCKAKPZ4FJFSn4GJEYoDKAJTk3BJEegKCJBbkKAJDZeJ7HGUo9KCJQn4EJD'
        'eiKCJBPl4CJBdmKDJCaoEKCJWb75EIYgG5DIWQI9JERp5FIDcoIHHGWqCJBIUa95CIOX5FHFbmJEIDYqDJBIUqBJCI'
        'Ob5FHGST5EHEWWH9IEcYH7FHaqFIDHNZ6FGFRR5EHEVSH9IEcqHGHEVY5DGDUW5DGDMW6FGFYjHHFFQP6EHEVOH9HE'
        'WhB69HWjBIAHZUIAHDPp6DHBeoIEHDQr6DHCQN7DHELU7FGEeaIAGEaWIAGCPL7DHERZ6BFDUQGAHEJS7FGEOJ8DHE'
        'UMGAHEVUGAHETOFAHESr9GEFSLFAHESV6DFCOn7DGCNH8DHEUm7FFEcsHDGBIQ8FFEKW8FFENU7EFDYQHBGCON7EFD'
        'LY8EFELS8EFEfkHCGCJU8FFERJFBHEXOGBGDQt8DGCNF9DHEfeHBFCPR7DFDTJFBGEZSGBFCQHEBHEQT8DFDOP8EFD'
        'QX7DECHO9EFEKQ8EFEUsCGCFfmGDFCMCADGENL8EFDcuGCGBOr8CFBPV8DECWsCGCFZOGBFDYMGBFCQFEBGDTY7CEC'
        'JO9EFEasFEFDZlGADELE9DGESHFBFDFN9EEENh9ADEYsDGDEODDCGE'),(
        'SN0BMCSP0BMDSR0CMCSL0BLCRT1BLCSJ1BLDRV1CLCWMNCLDSH1BLDRX2BLCWKNDKDWONCKDWIMDKDVQMCKDRZ3BKC'
        'SF2BKDWGMCKDVSMCJDWULCJCTD3BJCQR3BJDWELCJDWWLCJCTT5CKDQP3BICRb4AJETB4BJCWYKBIDQN4BICTV6CKD'
        'WCJCJDTX6CKDWaJAIEQL4BICT95BICRD4CICTZ7CKCQJ5CHCWcI9HEXQICIDXSJCIDWAICIDTb7BJDSf6EIDSd6CID'
        'QH5CHCRB5CHCT75CHCWgICIDWeIEHESh7BICQF6CGCW8HCIDR96CGCUF6BHDWiHAGEPb88FGPU6BGCPW6BGCT56CGC'
        'PY6AFDUH7CHDW6GCHDR77CGCSj7BGDQfAFGFQd9AHET37CGCYbF9FFUJ8CHDTl8EGENb98DFOf8FFFQiA9GEYEGCGD'
        'UhABHCR57CGCYHGCGCWkGDFEW4GCHDYBGCGDUeAEHDY9GCGCOd8AFEXmGCGDOi99FEUL9CHDYZFAGETn8CGDYJGCGD'
        'YfFFFFYXFBGDUNACHDYiF9EFT18CFCYVFCGCY7GCGDUj9BGDYLFCGDR38CFCYOFCGCXoGBFDRl9EFETp9CGDYdFBFE'
        'TP2CKDW2FCGDLcB9CFY5FCFCNZ99DFbbBAFFR18CFCPD8CECYkFEEEPB8CECTR3CJDVmECGDVULCJDdbDAEEciB9EE'
        'LaB9CFTr9CFDW0ECGCPlAEEEXqFCFDMfBFEEfbDAFEJcB9DFRnACFDP99CECcfBEFEVWKCICbZBAFDaiC9DFY3FCFD'
        'VoDBFDffEDEEfdDAEERpACFDTtACFDMiBAEEeiDAEEOS9BDCVYJBIC')]]]]]]]]]]),28)
    d.effects=[]
    if d.ng>0:
        e=SimpleNamespace()
        e.level_fraction = _choose(w,['open',['inside',0.05819,['contacting',0.74242,['door',['designated',0.89394,
            0.9456],1]]],['push',['basket',0.13021,1],['marker',0.90511,['barcode',0.53691,['use both',['medium',[
            'designated',0.02068,['supported',0.02633,0.02974]],['surrounded',0.05538,0.04344]],['supporting',
            0.32168,['magnetically',0.25996,['coffee',0.032,['floor',['checkout',0.06014,0.08235],['whiteboard',
            0.07518,['behind',['designated',0.07988,0.11677],['mounting',0.11274,['the counter',0.12357,['the table'
            ,['cardboard',0.15119,['kitchen',0.13945,0.13587]],['from',['against',0.14844,['place',['upright',
            0.16696,['and release',['basket',['shopping',0.17959,0.17991],0.17887],['leaning',0.17787,0.17737]]],
            0.16145]],0.14267]]]]]]]]]]]]]]])
        e.level_motion = _choose(w,['wheeled',['conveyor',1.96099,1.99345],['products',1.56484,['open',['inside',
            0.06268,['against',0.24777,['contacting',0.29881,['release',['refrigerator',0.53864,0.49546],[
            'completely',0.6367,0.71417]]]]],['against',0.18626,['release',['up the',['shelf',['drink',['designated'
            ,0.09055,0.0922],0.10915],['desk',['basket',0.0656,['storage',0.0605,0.06113]],['shopping',0.047,
            0.05088]]],['remains',['countertop',0.08601,0.0597],['carry',['surrounded',0.03319,['designated',
            0.03755,0.04143]],['mounting',0.03986,['cardboard',0.04619,0.0524]]]]],['leaning',0.14507,['of',['and',[
            'supporting',0.09658,0.11321],0.06848],['table',['coffee',0.05947,['kitchen',0.04626,['cardboard',
            0.0417,0.04085]]],['and',['cardboard',0.06954,['whiteboard',0.07784,0.07409]],0.04373]]]]]]]]])
        e.spread = _choose(w,['chair',['workstation',0.21151,0.28899],['lowest',0.106,['both',['storage',0.59109,[
            'arms',['cardboard',['supported',['carry',0.44884,0.44723],['handles',0.45269,0.45332]],0.49084],
            0.33371]],['receiving',['transfer',['mounting',0.46348,0.46987],0.41819],['cardboard',0.36779,[
            'conveyor',0.50278,['using',['designated',0.54681,0.59976],['floor',0.55971,['remains',['refrigerator',
            0.6979,['second',['magnetically',0.78143,0.77809],0.83646]],['shopping',['counter',0.82692,['supporting'
            ,0.77642,0.72752]],['and place',['kitchen',0.74806,['leaning',0.72135,['adjacent',0.71639,0.71437]]],[
            'marker',0.7349,['designated',['checkout',0.65917,0.64359],['completely',['against',0.65255,0.66865],[
            'whiteboard',0.65546,['release',0.71334,['and',['warehouse',0.69479,['contacting',0.69669,0.69777]],
            0.68001]]]]]]]]]]]]]]]]])
        e.rise = _choose(w,['floor',['designated',0.96246,1.10787],['pick',['marker',0.1116,['bottle',['inside',
            0.21852,0.18169],['barcode',0.15272,['to',['shopping',0.59387,0.50632],['and',['pneumatic',0.30369,[
            'pick up',['coffee',0.32234,['basket',['counter',0.43795,['shopping',0.35233,0.37877]],['into',[
            'storage',0.40789,0.43039],['place',['adjacent',0.45599,['designated',0.47562,0.48516]],0.44265]]]],
            0.32077]],0.54277]]]]],['basket',['lift',['supporting',0.38373,0.42346],0.51846],['leaning',0.49685,[
            'countertop',0.33688,['by',['contacting',0.24569,0.18862],['cardboard',['box handles',0.11445,[
            'supported',['reserved',0.16046,0.16923],0.19092]],['door',['designated',0.10596,0.10113],['wheeled',[
            'conveyor',0.02388,0.02057],['to',['completely',0.01759,0.01545],['refrigerator',0.01303,
            0.01363]]]]]]]]]]])
        e.back = _choose(w,['bin',['mounting',-1.32884,['workbench',-0.99485,['pneumatic',-1.14763,-1.08672]]],[
            'carry it',['surrounded',-0.08674,['shelf',['designated',-1.42127,-1.28508],['designated',-1.10883,
            -1.08134]]],['place it',['checkout',['shopping',-0.74486,-0.479],['table and',['coffee',-0.69826,
            -0.45292],['cardboard',['reserved',-0.35734,-0.49371],['bottled',-0.28704,['basket and',['shopping',
            -0.00547,-0.05547],['refrigerator',-0.00041,['adjacent',-0.03158,['desk',['leaning',-0.19291,-0.20082],[
            'designated',-0.2233,-0.24301]]]]]]]]],['workstation',-0.7176,['parts',-0.34781,['against',-0.1047,[
            'conveyor',-0.05591,['pick',['whiteboard',['magnetically',-0.00914,-0.00848],['cardboard',0,['checkout',
            -0.00341,-0.00316]]],['on',['checkout',-0.02096,['countertop',-0.0107,-0.00902]],['contacting',-0.01255,
            ['completely',-0.00556,['supporting',-0.00073,-0.00256]]]]]]]]]]]])
        e.released = _choose(w,['handles',0,['it',['contacting',0,['supporting',0,1]],['desk',0,['box',0,1]]]])
        e.move = _choose(w,['carry',['surrounded',3.20265,['designated',['counter',2.52023,2.80502],['release',[
            'cardboard',1.97966,2.17652],2.42708]]],['coffee',3.35334,['on the',['bottle',['countertop',0.33413,
            0.72575],['cushion',0.76915,['then',['release',0.99544,1.26828],['shelf',['designated',2.0687,2.01146],[
            'basket',1.978,['mounting',1.59525,['and place',['adjacent',1.52737,1.50625],['checkout',1.56361,[
            'pneumatic',1.5332,1.54367]]]]]]]]],['in',['shelf',['refrigerator',0.56478,0.96485],['release',1.20774,[
            'wheeled',['workstation',1.94235,1.97979],1.84251]]],['bottle',1.92784,['bottled',1.16608,['and',[
            'of the',['completely',0.19785,0.17679],['by',['contacting',0.3079,0.47861],['shopping',0.43515,[
            'magnetically',0.77972,['warehouse',0.75837,['completely',0.65746,0.65438]]]]]],['cardboard',0.12269,
            0.05507]]]]]]]])
        e.cycle = _choose(w,['side',['receiving',17.33,['workstation',20.9,21.31]],['basket from',['surrounded',
            18.98,22.66],['bin',['bottle',20.76,['pneumatic',16.9,15.17]],['carry',['place',['on the',['cardboard',[
            'supported',13.9,14.22],13.38],15.43],18.99],['coffee',21.31,['erase',17.87,['cart',['place',['checkout'
            ,10.87,9.46],15.12],['place it',['refrigerator',3.37,['the shelf',['designated',6.66,7.4],['stool',7.34,
            ['basket and',['shopping',10.22,9.67],['shopping',8.57,['leaning',8.94,['on',['adjacent',9.24,9.27],
            9.46]]]]]]],['countertop',11.18,['second',['magnetically',5.79,5.03],['warehouse',4.87,['it',[
            'contacting',2.71,['designated',3.56,['completely',3.42,3.46]]],['marker',2.18,['checkout',2.54,
            2.89]]]]]]]]]]]]]])
        e.relative = array(_choose(w,['conveyor',['cardboard',['designated',(0.3286,-0.00736,0.90652),['reserved',
            (0.30142,-0.00597,0.92407),(0.29713,-0.00417,0.91862)]],(0.34211,0.21121,0.84188)],['floor',[
            'designated',(0.52356,-0.09227,0.31561),(0.38668,0.27358,0.39455)],['receiving',['transfer',['mounting',
            (0.3638,-0.14231,0.80048),(0.35603,-0.1242,0.80164)],(0.31885,-0.08017,0.79612)],['barcode',(0.39696,
            0.25556,0.99024),['supporting',(0.36047,-0.05962,1.1485),['lowest',(0.56299,-0.03183,0.35928),[
            'warehouse',(0.36385,-0.18355,0.98595),['using',['designated',(0.53523,0.10018,0.82503),['cardboard',
            (0.40807,-0.00529,0.99766),(0.44719,-0.10213,0.82696)]],['the boxed',(0.44737,-0.28177,0.99745),['to',[
            'remains',['magnetically',(0.58942,-0.14902,0.77129),(0.55578,-0.14929,0.96811)],['parts',(0.46596,
            -0.20058,0.7867),['push',['workstation',(0.51712,-0.00048,0.99472),(0.49047,0.02379,0.89159)],[
            'surrounded',(0.49462,-0.04745,0.79716),['completely',(0.51746,-0.09955,0.8869),(0.49272,-0.0766,
            0.94559)]]]]],['refrigerator',(0.50058,-0.04717,0.94959),['cardboard',(0.49278,-0.02678,0.88929),[
            'coffee',(0.56297,-0.00654,0.82652),['countertop',(0.58342,-0.20352,0.87517),['in',['release',(0.53894,
            -0.05842,0.80725),(0.57177,-0.11612,0.81107)],['shelf',['designated',(0.49766,-0.19709,0.81758),
            (0.53676,-0.148,0.84522)],['leaning',(0.58751,-0.11717,0.77162),['whiteboard',(0.50558,-0.10394,
            0.77901),['marker',(0.54476,-0.18368,0.77624),['contacting',(0.56362,-0.16745,0.64303),['adjacent',
            (0.53566,-0.17172,0.68612),['completely',(0.5253,-0.18422,0.66068),(0.5289,-0.1644,
            0.64766)]]]]]]]]]]]]]]]]]]]]]]))
        e.net = array(_choose(w,['floor',['checkout',(-0.276,1.93624,0.89915),(-0.51854,0.58878,0.64932)],[
            'bottle from',['designated',(-2.38838,0.54349,-0.22794),(-1.85718,0.46642,-0.25827)],['conveyor',[
            'cardboard',['designated',(-1.23671,-2.20024,-0.13491),['reserved',(0.27803,-1.78762,0.07829),(0.17914,
            -1.89785,0.04822)]],(1.85667,-0.19012,0.03707)],['coffee',(-0.17091,-3.33457,-0.19208),['surrounded',
            (0.79175,2.79454,0.16001),['carry',['stovetop',(-2.13623,-0.09077,-0.1211),(-2.05644,1.30977,0.03849)],[
            'products',(1.54453,-0.1252,0.02454),['receiving',['workbench',(-1.38962,0.68887,0.18953),['mounting',
            (-1.58463,-0.03024,0.07627),(-1.48112,0.35391,0.11989)]],['office',['workstation',(-0.92365,-1.64507,
            0.01889),(-0.79905,-1.26673,0.06315)],['and place',['designated',(-0.66852,0.26856,0.12479),['kitchen',
            (-1.42672,1.19269,0.25811),['shopping',(-0.73,0.55169,0.51101),(-0.14812,1.50661,0.33403)]]],[
            'designated',(-1.03879,-1.81895,0.23408),['take',['against',(-0.19133,-0.00281,0.01701),['refrigerator',
            (-0.35319,-0.43112,0.00246),(-0.52134,-0.39097,-0.02469)]],['cardboard',(-0.12121,0.01158,0.53131),['to'
            ,['basket',(0.0049,-1.24112,0.33208),(-0.64533,-0.38953,0.4261)],['roll',(-0.54988,-1.08801,0.05013),[
            'lift',['supporting',(-0.45479,-0.08558,0.37765),(-0.43974,0.87753,0.20868)],['bottled',(-0.48161,
            1.02316,0.11906),['on',['countertop',(0.23286,-0.22986,0.00814),(-0.01152,-0.17676,0.08412)],[
            'warehouse',(0.64525,0.22903,0.16855),['whiteboard',(-0.46104,-0.45388,0.27638),['contacting',(-0.20551,
            0.18926,0.27394),['shopping',(-0.04289,-0.4304,0.24615),(0.01192,-0.04432,
            0.15494)]]]]]]]]]]]]]]]]]]]]]]))
        e.sweep = array(_choose(w,['completely',['against',(-0.24164,0.00366,-0.00567),(-0.46998,-0.39489,
            -0.01611)],['workstation',(-1.02007,-1.70062,0.01975),['push',['basket',(-0.00059,-0.05994,0.05369),[
            'checkout',(1.5391,-0.10658,0.01547),(1.80085,-0.15421,0.01966)]],['refrigerator',(-0.2818,-0.41301,
            0.00967),['bend',['against',(-0.1598,-0.01364,0.03664),(-0.05741,0.00269,0.04045)],['warehouse',
            (0.60897,0.25511,0.04561),['workbench',(0.00518,0.00304,0.03762),['door',['contacting',(-0.22135,
            0.19255,0.05475),(-0.3938,0.26005,0.05533)],['place',['leaning',(-0.05278,-0.13287,0.05844),['on the',[
            'teddy',['adjacent',(0.00923,0.03065,0.05529),(0.02108,0.05725,0.05592)],['release',['arms',['carry',[
            'cardboard',(-0.00387,0.01229,0.05556),(-0.00479,-0.00201,0.05582)],(-0.00546,0.01219,0.05799)],[
            'cushion',(-0.0419,-0.00713,0.05426),['stovetop',(-0.02957,-0.04156,0.05602),(-0.08971,-0.02778,
            0.05699)]]],['cardboard',(-0.05449,0.0084,0.05845),(-0.05341,-0.01839,0.05893)]]],['bottled',(-0.01723,
            -0.01676,0.05657),['designated',(-0.02963,0.02723,0.0536),['release',['shopping',(-0.00345,-0.04077,
            0.05319),(-0.00352,-0.0581,0.05382)],(0.0124,-0.02316,0.05421)]]]]],['receiving',['pneumatic',(-0.00509,
            -0.01566,0.05013),(0.00855,-0.00361,0.04973)],['desk',['whiteboard',['magnetically',(-0.00988,-0.05588,
            0.05333),(-0.0117,-0.07005,0.05195)],(0.00573,-0.02516,0.05026)],['release',['countertop',(-0.06109,
            -0.05916,0.05314),['designated',(-0.00301,0.00037,0.05567),(0.01476,0.01922,0.05329)]],['and',[
            'checkout',(0.01006,-0.10876,0.05483),(-0.00078,-0.09146,0.05609)],(0.0169,-0.02657,
            0.05658)]]]]]]]]]]]]]))
        e.base = array(_choose(w,['bottle from',['designated',(-1.35447,0.5255,-2.86362),(-1.04284,0.27602,
            -2.98483)],['receiving',['mounting',(-1.27589,-0.56555,1.7901),['workbench',(-0.96673,0.16996,1.90728),
            (-1.10906,-0.1942,1.76193)]],['box handles',(-1.28451,1.21019,2.8182),['basket from',['surrounded',
            (1.16081,2.52781,0.40324),(-0.27083,1.96395,-0.20122)],['carry it',['designated',(-0.99043,-1.91484,
            -1.45231),(-1.06572,-0.33398,-3.02681)],['cart',['basket',(0.17363,-1.18587,-0.08119),['checkout',
            (1.65821,-0.0392,-0.14366),(1.94678,-0.14839,-0.02757)]],['bowl',(-0.42426,0.81239,2.75033),['coffee',
            (0.15571,-2.97264,-1.12001),['supported',['reserved',(0.43925,-1.47344,-1.03867),(0.36597,-1.69589,
            -0.99575)],['office',['leaning',(-0.12208,-0.83955,-1.31921),(-0.61443,-1.27394,-1.23621)],['and place',
            ['adjacent',(0.20892,0.95444,1.19638),['designated',(0.21266,0.08978,1.05592),(-0.16452,0.32273,
            1.43241)]],['near',(-0.44977,-1.44929,-1.1569),['on the',['countertop',(0.24982,-0.31731,0.30919),[
            'storage',(-0.08234,0.41382,1.34148),(-0.05019,0.12156,1.28393)]],['desk',['marker',(0.04621,-0.00375,
            -0.0222),['storage',(-0.0227,-0.59474,-1.339),['magnetically',(0.07552,-0.07644,-1.4488),(0.08014,
            -0.15956,-1.31369)]]],['bottled',(-0.20907,0.46546,1.1567),['warehouse',(0.70748,-0.0125,0.22762),[
            'product',(0.12493,-0.32762,-0.35243),['file',(0.15873,-0.03339,-0.34931),['pick',['checkout',(0.00731,
            0.00193,0.0415),(0.06142,-0.02306,-0.0267)],['refrigerator',(0.08228,0.0296,-0.22452),['steadily',[
            'completely',(0.00843,0.02048,-0.18368),(0.0269,0.00985,-0.13765)],(0.06205,0.02092,
            -0.08628)]]]]]]]]]]]]]]]]]]]]]))
        e.exit = array(_choose(w,['supporting',(-0.09213,-0.16558,1.52969,-0.13765),['bottle from',['designated',
            (0.57796,-0.16093,0.71803,-2.86362),(0.36335,-0.15897,0.57047,-2.98483)],['take',['designated',(0.06104,
            0.44746,0.9493,1.05592),['against',(0.35373,-0.13921,0.67839,-0.18368),['refrigerator',(0.17131,
            -0.51441,0.96056,-0.22452),(-0.03296,-0.47642,0.87671,-0.34931)]]],['dining',['stovetop',(0.51201,
            -0.16633,0.85064,-3.02681),(0.5244,-0.03708,0.63147,-1.12001)],['desk',['stool',(0.3568,-0.11497,
            0.85823,1.34148),['whiteboard',['magnetically',(0.42929,-0.16167,1.18403,-1.4488),(0.37677,-0.14319,
            1.05704,-1.31369)],['workstation',(0.4479,-0.02593,1.01468,-1.23621),['marker',(0.52113,-0.21805,
            0.92749,-0.0222),['release',(0.55596,-0.09921,0.86068,-1.339),(0.53158,-0.2099,0.82461,-1.31921)]]]]],[
            'conveyor',['belt',['cardboard',['reserved',(0.32444,-0.03491,1.0164,-1.03867),(0.2709,-0.00028,0.97672,
            -0.99575)],(0.26374,0.15877,0.88549,-0.02757)],(0.41199,-0.02226,0.77703,-1.45231)],['counter',[
            'product',['shopping',(0.41108,-0.25574,1.24457,-0.35243),(0.48501,-0.29179,1.06057,-1.1569)],['basket',
            (0.36663,0.29348,1.29708,-0.20122),['products',(0.37016,-0.00011,0.91669,-0.14366),(0.38305,0.08337,
            1.07054,0.0415)]]],['it',['stable',['release',['countertop',(0.53609,-0.2332,0.88039,0.30919),(0.46694,
            -0.00428,0.95717,0.40324)],(0.29845,0.05136,0.92274,-0.08628)],['against',(0.13983,0.03005,0.87587,
            1.43241),['release',['receiving',['mounting',(0.41319,-0.17504,0.87012,1.7901),['pneumatic',(0.43495,
            -0.08263,0.93403,1.76193),(0.4491,-0.07628,0.98867,1.90728)]],['shopping',(0.44588,-0.04048,0.96428,
            1.1567),(0.36691,0.00865,0.95692,1.28393)]],['adjacent',(0.39966,0.03999,1.02049,1.19638),['cardboard',
            (0.36791,0.01575,1.04054,2.8182),(0.47218,-0.08319,1.07053,2.75033)]]]]],['cardboard',(0.34132,0.00048,
            1.40871,-0.0267),['basket',(0.36816,-0.20951,1.12599,-0.08119),(0.35756,-0.11558,1.15475,
            0.22762)]]]]]]]]]]))
        e.through = array(_choose(w,['bin',['receiving',['mounting',(-1.2794,-0.56452,1.7573),['pneumatic',
            (-1.11232,-0.20251,1.75935),(-0.97818,0.17286,1.85003)]],(-0.97647,0.20746,2.87615)],['the table',['box'
            ,['release',(-0.08269,0.36129,1.41387),(0.05918,-0.02367,-0.02973)],['stovetop',(-1.12703,-0.35801,
            3.0958),(-0.46084,0.81808,2.62378)]],['shelf and',['shopping',(-0.22468,1.24785,1.0868),(-1.27048,
            1.21335,2.79221)],['basket from',['surrounded',(1.1529,2.52768,0.59242),(-0.25471,1.97597,0.04008)],[
            'carry it',['cardboard',(-0.99729,-1.85119,-1.51162),(-1.21264,0.47362,-3.03819)],['cart',['basket',
            (0.00515,-1.1654,0.12782),['conveyor',(1.96059,-0.15409,0.01969),(1.61483,-0.0341,1.26864)]],['coffee',
            (0.1634,-2.97608,-1.09694),['box from',['cardboard',['carry',(0.38121,-1.70788,-1.02861),(0.40207,
            -1.44535,-1.03227)],(-0.12231,-0.87551,-1.31805)],['desk',['workstation',(-0.61188,-1.30065,-1.12324),[
            'marker',(0.06689,-0.00909,-0.03311),['storage',(-0.00745,-0.62411,-1.31834),['magnetically',(0.03011,
            -0.06732,-1.39948),(0.07659,-0.16224,-1.30184)]]]],['near',(-0.44903,-1.44342,-0.90478),['and place',[
            'adjacent',(0.20204,0.94082,0.91101),(0.40375,0.41619,0.4805)],['warehouse',(0.78558,0.00087,0.0785),[
            'bottled',(-0.24606,0.45534,0.90588),['designated',(-0.10831,0.18427,0.96314),['countertop',(0.27563,
            -0.28759,0.17547),['file',(0.24917,-0.18192,0.19956),['product',(0.13828,-0.32936,-0.35163),['it',['by',
            ['contacting',(0.06971,0.01975,-0.16719),(0.02556,0.01019,-0.1392)],['completely',(0.10868,-0.02074,
            -0.15624),(0.10992,0.0206,-0.03974)]],(0.00626,0.00258,0.04688)]]]]]]]]]]]]]]]]]]))
        e.relative_next = array(_choose(w,['stool',(-0.21328,-0.63398,0.64766,-1.51336),['floor',['checkout',
            (0.64985,-0.14887,0.39455,-0.32532),(0.77382,-0.00974,0.31561,0.01671)],['lowest',(0.84033,0.08554,
            0.35928,-0.11992),['freezer',(0.97542,-0.03502,0.82009,1.17751),['nearby shopping',['counter',(0.51231,
            -0.36771,0.99201,0.02472),(0.64629,-0.2174,0.84151,-0.26318)],['refrigerator',(0.42356,-0.27129,0.94959,
            -0.45545),['its handle',['supporting',(0.6612,-0.01148,1.1485,0.40922),(0.70288,0.00447,0.96811,
            0.02786)],['warehouse',(0.52387,0.12005,0.98577,0.71893),['box',['leaning',(0.66946,0.13206,0.77162,
            -0.01887),['cardboard',['shelf without',['supported',(0.5318,-0.00449,0.91862,-0.04079),(0.60127,
            0.00024,0.99766,0.04686)],['conveyor',['designated',(0.60407,-0.08013,0.90652,-0.07295),(0.57933,
            -0.08565,0.92407,0.00482)],(0.75149,-0.07388,0.88929,-0.06397)]],['completely',(0.4315,-0.1216,0.8869,
            -0.00767),(0.45946,-0.04487,0.99024,-0.35466)]]],['wheeled',['conveyor',(0.51541,0.17038,0.84188,
            -0.042),(0.47696,0.03781,0.99472,0.01971)],['upright on',['countertop',(0.477,0.08665,0.87517,0.00041),
            (0.59643,0.0231,0.94559,-0.14554)],['products',(0.35636,-0.04451,0.89159,-0.09456),['pick',['upright',
            (0.51276,-0.15017,0.68612,0.16187),['desk',['and',['storage',(0.46348,-0.05834,0.80725,-0.08937),[
            'magnetically',(0.54157,-0.0596,0.77129,0.04533),(0.50175,-0.04589,0.77831,-0.03373)]],(0.41814,
            -0.08585,0.77624,0.09988)],['receiving',['mounting',(0.62801,-0.02718,0.80048,0.21805),['pneumatic',
            (0.54602,0.03047,0.80164,0.21072),(0.50396,0.01992,0.79383,0.22696)]],['coffee',(0.63672,0.03203,
            0.82652,0.04313),['kitchen',(0.53935,-0.03427,0.81107,0.02324),['designated',(0.578,-0.02575,0.81758,
            0.11194),(0.59129,-0.00899,0.82696,0.1061)]]]]]],['contacting',(0.62122,-0.11711,0.64034,0.14933),[
            'completely',(0.65656,0.01944,0.66068,-0.03742),['parts',(0.60329,-0.00378,0.7867,0.04352),(0.69231,
            0.01504,0.78691,0.06557)]]]]]]]]]]]]]]]]))
        e.uncertainty = array(_choose(w,['use both',['shelf without',['supported',(0.6832,0.24024,0.03846),(0.30304,
            0.35146,0.03384)],['designated',(0.98281,0.46824,0.11868),['cardboard',(0.62862,0.39636,0.09535),
            (0.62251,0.64691,0.09009)]]],['it stably',['pick',['checkout',(0.16333,0.1116,0.0604),(0.14623,0.09579,
            0.07333)],(0.09035,0.08305,0.10192)],['space',(0.12598,0.45019,0.00601),['lowest',(0.14564,0.47918,
            0.04424),['wheeled',['workstation',(0.26798,0.13794,0.00599),(0.13811,0.36374,0.01552)],['bin',['bottle'
            ,(0.08664,0.24044,0.02086),['transfer',['pneumatic',(0.09014,0.15554,0.04497),(0.04653,0.17247,
            0.04949)],(0.12687,0.24364,0.04462)]],['teddy',['release',(0.1126,0.04109,0.06314),(0.20076,0.06677,
            0.06314)],['floor',(0.25756,0.17209,0.06573),['on the',['basket',(0.21859,0.08965,0.05557),['place it',[
            'coffee',(0.30747,0.06003,0.01462),['leaning',(0.15134,0.11972,0.02971),(0.11787,0.1984,0.03724)]],[
            'checkout',(0.07036,0.14415,0.01178),(0.04816,0.04213,0.00822)]]],['stable',['contacting',(0.05569,
            0.07074,0.0653),['refrigerator',(0.09688,0.05376,0.04714),(0.08965,0.06856,0.04564)]],['box',['checkout'
            ,(0.02743,0.03305,0.02849),['cardboard',(0.08008,0.04059,0.05431),(0.07458,0.06896,0.0527)]],['kitchen',
            (0.15512,0.14266,0.03428),['warehouse',(0.09215,0.14157,0.02904),['bottled',(0.16132,0.09331,0.03456),[
            'whiteboard',(0.12326,0.05011,0.03672),['counter',(0.05201,0.04112,0.03677),['basket',['release',
            (0.09745,0.06215,0.0241),(0.04697,0.08118,0.02852)],['completely',(0.0472,0.03919,0.02199),(0.0219,
            0.03463,0.02922)]]]]]]]]]]]]]]]]]]))
        e.travel = array(_choose(w,['use both',['conveyor',['supported',['reserved',(0.19169,-1.7393,-0.94373,
            0.46955,0.84643,0.92571,0.03165,0.89411),(0.27983,-1.90237,-0.96582,0.19777,0.74693,0.72687,0.01623,
            0.75028)],(-1.3067,-2.20908,-1.38183,0.25793,1.09146,1.0887,-0.00596,0.91594)],['surrounded',(0.44086,
            2.96215,0.61555,0.79979,0.80991,1.04268,0.11671,0.83988),(-2.04801,1.26573,2.81945,0.20369,0.52949,
            0.51651,0.02822,0.73831)]],['release',['freezer',(-0.20781,-0.67001,2.77361,0.01538,0.16846,0.15265,
            1.7236,0.77822),['receiving',['transfer',['mounting',(-1.53648,-0.4234,2.03991,1,0.11404,0.21142,
            0.24691,0.90704),(-1.52699,0.0117,2.03841,1,0.11476,0.20426,0.20006,0.92663)],(-1.51303,0.30613,2.19231,
            1,0.13168,0.31216,0.25984,0.92415)],['and release',['stovetop',(-2.12314,-0.22766,-3.00883,0.5316,
            0.24001,0.27013,0.05477,0.90015),['cushion',(-0.48917,0.58998,1.2901,0.31754,0.20405,0.20871,-0.00136,
            0.55687),['stool',(0.86087,0.47042,-0.1731,1,0.08571,0.14074,-1.54059,0.71932),['shelf place',[
            'refrigerator',(-0.31503,-0.45178,-0.23264,0.9988,0.08428,0.12148,0.00271,0.76533),(-0.33065,1.11433,
            0.9799,1,0.08695,0.21375,-0.16059,0.91969)],['desk',['storage',(-0.57841,-1.05476,-1.35756,0.82139,
            0.09724,0.12666,-0.0569,0.66438),(-0.65179,-0.43037,-1.34893,0.99348,0.10082,0.14485,0.06439,0.69745)],[
            'designated',(-0.68439,-1.94051,-1.01793,0.61547,0.20608,0.24144,0.16641,0.90888),['shopping',(-0.01584,
            -0.43061,-0.34416,0.3934,0.08736,0.09233,0.01015,0.91209),(0.25132,-0.22916,0.25039,0.51364,0.06281,
            0.0701,0.04372,0.91905)]]]]]]],['inside',(-1.90983,0.19646,-2.89325,1,0.11988,0.26505,0.13098,0.85115),
            (-2.32324,0.90698,-3.03492,1,0.27411,0.474,-0.08901,0.91109)]]]],['place',['shopping',['products',
            (1.53426,-0.18723,-0.15738,0.54037,0.17437,0.19706,-0.02457,0.62773),['checkout',(0.18782,1.96754,
            -0.41477,0.3439,0.34682,0.35876,-0.24398,0.64546),(-0.769,0.53697,1.47953,0.38435,0.48164,0.50707,
            0.02212,0.81708)]],['kitchen',(-1.48101,1.12084,2.76566,1,0.17321,0.28394,0.01425,0.84113),['adjacent',
            (-0.45764,1.43973,1.37226,1,0.12063,0.22265,0.19307,0.85924),['coffee',(-0.12615,-3.35169,-1.15445,1,
            0.13945,0.30776,-0.01252,0.83347),['basket',(0.17913,-1.24811,0.03702,1,0.12031,0.23551,0.08597,
            0.88377),(-0.7765,-1.26132,-1.30794,1,0.12537,0.21098,0.02145,0.77458)]]]]],['desk and',['workstation',
            (-0.96308,-1.677,-1.20534,0.82658,0.33531,0.43798,-0.00707,0.51225),(-0.49573,-0.44637,-1.29403,0.51848,
            0.15861,0.17742,-0.04264,0.80035)],['pick',(0,0,0,0,0,0,0,0),['against',(0,0,0,0,0,0,0,0),['conveyor',
            (1.85489,-0.18694,0.02045,0.31491,0.43116,0.44051,-0.00864,0.88922),['warehouse',(0.67247,0.18872,
            0.27777,0.7539,0.17366,0.21819,-0.00411,0.68237),['completely',(-0.46699,-0.4512,-0.20509,0.258,0.11877,
            0.11848,0.11884,0.52049),['contacting',(-0.23852,0.15819,0.00126,0.06105,0.11925,0.10995,0.12379,
            0.76849),(-0.37391,-0.28041,0.22164,0.1051,0.10984,0.10302,0.46345,0.71269)]]]]]]]]]]))
        e.support = array(_choose(w,['coffee',(0.24889,0.24833,0.9418,-0.05238,-0.01275,0.9937,0.34324,0,0.411,
            0.411,-0.411,-0.411,-0.411,-0.411,-0.00014,0.28113,0.0365,-0.04106,-6e-05,-0.16331,-8e-05,-0.02323,
            -0.09863,0.29248,0.86646),['pick',['and',['receiving',['mounting',(0.22261,0.20534,1.16857,0.84479,
            0.02119,0.50226,0.44141,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00233,0.43842,0.03965,-0.01786,0.00107,-0.02527,
            0.00237,1.14132,-1.30694,-1.16865,0.73632),['pneumatic',(0.27328,0.17733,1.03482,0.50658,0.7011,0.45454,
            1.38279,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00766,1.37816,0.01811,-0.03947,-0.00751,-0.08309,-0.03832,2.28738,
            -1.41313,-0.1972,0.50609),(0.27063,0.15525,1.04709,0.63922,0.6724,0.38096,1.42633,0,0.7,0.7,-1,-1.5,-1,
            -1.5,-0.00431,1.42517,0.0402,-0.01534,0.0008,-0.02061,0.00075,2.1124,-1.62532,-0.26599,0.63057)]],[
            'whiteboard',['magnetically',(0.40495,0.23917,1.23284,0.62623,-0.75031,-0.0201,1.23495,0,0.7,0.7,-1,
            -1.5,-1,-1.5,0.00679,1.22805,0.01164,-0.06585,-0.03934,-0.0875,-0.04975,-0.18419,-0.04466,-1.02527,
            0.67473),(0.40819,0.00292,1.07815,0.05925,-0.64495,-0.70859,1.05536,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00353,
            1.03286,0.03405,-0.05003,-0.02178,-0.18125,-0.04112,-1.06514,-0.44884,-0.7788,0.63805)],['in',[
            'shopping',(0.32567,0.02394,0.60402,0.06421,0.37862,0.87375,1.0472,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00629,
            0.89092,0.03729,-0.14415,-0.06093,-0.19203,-0.04865,0.15713,-0.30796,0.26739,0.46082),['kitchen',
            (0.36558,0.09359,1.21241,0.75222,-0.53455,-0.18142,0.60219,0,0.7,0.7,-1,-1.5,-1,-1.5,2e-05,0.59921,
            0.04007,-0.03052,-0.01095,-0.03539,-0.01295,0.0193,-0.1916,-1.13731,0.54183),(0.36906,0.18389,1.07674,
            0.51046,-0.09567,0.82663,0.63358,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00238,0.6276,0.03829,-0.05398,-0.01738,
            -0.03119,-0.01158,1.29109,-0.11891,-1.02348,0.58341)]],['product',['shopping',(0.28438,0.12281,1.38906,
            0.9639,-0.01314,0.07652,1.11152,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.00055,1.10999,0.04152,-0.0264,-0.01534,
            -0.02766,-0.01055,-0.37868,-1.61297,-0.38427,0.61468),(0.2829,0.21152,1.22321,0.83932,-0.06151,0.50515,
            1.06853,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00101,1.06443,0.024,-0.05832,-0.04465,-0.06959,-0.04827,-0.40066,
            -1.40671,-0.55632,0.67574)],['table',['bottle',(0.28105,0.17061,0.9697,0.24558,0.196,0.93972,1.47073,0,
            0.7,0.7,-1,-1.5,-1,-1.5,-0.01759,1.4304,0.06416,-0.24114,-0.05213,-0.23769,-0.0521,0.1416,-0.49539,
            -0.19282,0.76353),['adjacent',(0.33141,0.11128,1.06279,0.43559,0.25057,0.83672,1.10965,0,0.7,0.7,-1,
            -1.5,-1,-1.5,0.00223,1.07735,0.04062,-0.03109,-0.01281,-0.06403,-0.0241,0.42413,-0.75673,0.0636,
            0.58087),(0.25352,0.09965,1.00267,0.50077,0.48672,0.69916,1.03952,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.00683,
            1.01905,0.04245,-0.05794,-0.02256,-0.03569,-0.01203,0.75024,-1.05075,0.47061,0.75967)]],['counter',[
            'checkout',(0.38155,0.14982,1.0336,0.14256,0.29723,0.92357,1.03707,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00344,
            0.85898,0.01691,-0.34305,-0.0735,-0.33767,-0.07293,0.34175,-0.20523,-0.3808,0.6456),(0.39936,0.19313,
            0.98554,0.1759,0.21276,0.94731,1.46002,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.01264,1.42682,0.03079,-0.27466,
            -0.05923,-0.24393,-0.06108,0.09264,-0.36483,-0.23592,0.663)],['shopping',(0.31009,0.06591,1.13412,
            0.5526,0.25605,0.6995,1.42586,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.03103,1.28147,0.00076,-0.43734,-0.07282,
            -0.41894,-0.07307,0.37324,-0.78739,0.53432,0.58725),(0.39332,0.15461,1.14025,0.64997,0.11773,0.72255,
            1.40714,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00176,0.99512,0.02659,-0.57363,-0.05223,-0.66715,-0.04058,0.34148,
            -1.03354,0.13617,0.5868)]]]]]]],['cardboard',(0.34837,0.19908,1.38622,0.47039,0.71492,0.40824,0.0232,0,
            0.7,0.7,-1,-1.5,-1,-1.5,0.0015,-0.0012,-0.00048,0.00041,0.0007,0.00028,0.01274,0.61192,-0.77539,0.52972,
            0.68061),(0.55257,0.18621,0.78159,-0.50452,-0.85046,-0.01285,0.62703,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00253,
            0.514,0.01307,-0.11185,-0.02632,-0.14631,-0.02849,0.00988,0.00059,-0.06775,0.81965)]],['lift',[
            'supporting',(-0.08535,0.18096,1.5176,0.81656,0.39012,-0.07383,0.05871,0,0.7,0.7,-1,-1.5,-1,-1.5,0.001,
            0.0549,0.00095,0.00185,-0.00089,-0.00493,0.00014,-0.95576,0.28111,-1.22912,0.63689),['checkout',
            (0.34207,0.35572,1.13044,0.36436,0.86959,0.32322,0.05001,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.00566,0.04961,
            0.00425,0.00091,-0.00177,0.00059,-0.00041,-0.37689,-0.14085,1.11565,0.62112),['surrounded',(0.14325,
            0.25841,1.20412,0.89521,0.29455,0.20715,0.00691,0,0.7,0.7,-1,-1.5,-1,-1.5,2e-05,0.00206,-8e-05,0.00288,
            0.00076,0.00284,0.00077,0.36306,-1.46106,0.03066,0.6241),['designated',(0.24732,0.22753,1.0698,0.69471,
            0.0944,0.69341,0.04233,0,0.7,0.7,-1,-1.5,-1,-1.5,0.0025,0.00224,7e-05,-0.0116,0.02202,0.003,0.00078,
            0.09913,-0.788,-0.07468,0.81304),['supported',(0.24904,0.23224,1.06679,0.66295,0.08062,0.72986,0.05757,
            0,0.7,0.7,-1,-1.5,-1,-1.5,0.00281,0.00194,6e-05,-0.00548,0.03587,0.00289,0.00105,0.12976,-0.48721,
            -0.16822,0.75634),(0.24813,0.23265,1.07337,0.68934,0.14317,0.7056,0.05486,0,0.7,0.7,-1,-1.5,-1,-1.5,
            0.00253,0.00197,2e-05,-0.0086,0.04001,0.00247,0.0018,0.09159,-0.65531,-0.06955,0.81876)]]]]],['open',[
            'against',(0.40206,0.15368,0.63986,-0.70111,-0.70165,0.15413,0.2498,0,0.7,0.7,-1,-1.5,-1,-1.5,0.01849,
            0.0768,0.02744,-0.07518,-0.05475,-0.06319,-0.0009,0.13698,-0.05834,0.38847,0.734),['take',['out',[
            'completely',(0.47085,0.09942,0.89569,-0.1655,0.0768,0.97164,0.41808,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00918,
            0.24493,0.00051,-0.06915,-0.0485,-0.26346,-0.01431,0.00966,0.0529,0.15597,0.83036),(0.53013,0.08475,
            0.82471,-0.14654,0.00219,0.98444,0.40726,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.01068,0.2502,0.00019,-0.07664,
            -0.03837,-0.25518,-0.05194,0.01032,0.01468,-0.08577,0.85459)],(0.45662,0.09336,0.94885,0.02004,-0.0076,
            0.99118,0.15474,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00682,0.08446,0.00329,-0.02791,-0.0167,-0.0115,-0.00743,
            -0.00234,0.03497,0.04321,0.79552)],['contacting',(0.53162,0.13181,0.64218,-0.41336,-0.63446,0.62747,
            0.87573,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00398,0.22709,0.01723,-0.0292,-0.0046,-0.26898,-0.00152,0.07862,
            0.05701,0.1735,0.68098),(0.3779,0.20937,0.99592,0.16907,-0.98062,0.07241,0.62336,0,0.7,0.7,-1,-1.5,-1,
            -1.5,-0.00306,0.56391,0.00412,-0.05468,-0.02986,-0.10022,-0.03766,0.10133,-0.1237,-0.02969,0.84124)]]],[
            'conveyor',['cardboard',(0.24628,0.21432,1.0569,0.691,0.15279,0.70724,0.08417,0,0.7,0.7,-1,-1.5,-1,-1.5,
            0.00259,0.00189,-1e-05,0.00097,0.02742,0.00272,0.059,0.34896,-0.68659,-0.1319,0.78531),(0.27746,0.20806,
            0.84999,0.06924,0.95571,0.23837,0.42411,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.00746,0.34891,0.00952,-0.15128,
            -0.05364,-0.03966,-0.01805,-0.18837,-0.10187,0.25387,0.74458)],['to',['basket',(0.2691,0.1581,1.2299,
            0.76334,-0.62701,-0.02856,1.37489,0,0.7,0.7,-1,-1.5,-1,-1.5,0.009,1.37022,0.01207,-0.06241,-0.03838,
            -0.08393,-0.04936,-0.00326,-0.55002,-1.50283,0.72303),['place',['stovetop',(0.38277,0.15372,1.08599,
            0.34364,-0.8901,0.23759,0.37668,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.01594,0.36042,0.00094,-0.05912,-0.05887,
            -0.03188,-0.00039,0.17458,-0.34977,-0.37166,0.6789),(0.4032,0.12303,0.89588,-0.04925,-0.97478,0.17307,
            0.41714,0,0.7,0.7,-1,-1.5,-1,-1.5,-8e-05,0.36572,0.01121,-0.1458,-0.09366,-0.05848,-0.04406,0.19056,
            -0.08884,0.00368,0.82523)],(0.44809,0.13701,1.00781,0.08211,-0.92667,0.35022,1.07635,0,0.7,0.7,-1,-1.5,
            -1,-1.5,-0.00694,0.96687,0.03456,-0.13562,-0.05554,-0.39554,-0.05788,0.25639,0.12262,-0.09124,
            0.79425)]],['countertop',(0.46051,0.19403,1.08501,0.27653,-0.16268,0.93416,1.15972,0,0.7,0.7,-1,-1.5,-1,
            -1.5,-0.00322,1.09169,0.00064,-0.27721,-0.06929,-0.26465,-0.06531,1.44336,-0.25123,-0.50188,0.45354),
            (0.36602,0.21002,1.14166,0.78951,0.02832,0.57763,1.14702,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.00177,1.14445,
            0.03656,-0.03564,-0.02498,-0.04757,-0.01942,-0.04084,-1.03234,-0.52028,0.10414)]]]]]]]))
        e.spin = orient(_choose(w,['bend',['against',(0.29934,-1.30368,1.85025,-0.94536,0.84932,1.10537),(0.19572,
            -1.84548,-0.17502,-0.31189,0.32634,0.28689)],['bottle from',['designated',(-0.2627,-0.11291,-2.85873,
            0.23851,-0.04421,2.97534),(0.28367,-0.24742,-3.06017,-0.9878,1.26021,1.63575)],['receiving',['mounting',
            (0.04251,0.14943,1.69717,0.56658,-0.09057,1.75525),['pneumatic',(0.04454,0.04313,1.68213,0.72199,
            -0.01949,1.90329),(0.04502,-0.02347,1.9117,0.76602,-0.06224,1.89742)]],['bowl',(0.49993,-0.0696,2.74212,
            0.9297,0.04701,2.7395),['the box',['checkout',(0.71523,0.05535,-0.60164,0.24911,-0.02397,0.08153),[
            'cardboard',(0.42399,0.4424,2.89795,0.22849,-0.5042,2.59758),(-0.06895,0.06299,1.72914,0.53122,0.33241,
            1.14947)]],['by its',['supporting',(-0.10603,0.13729,-0.10793,0.07986,-1.87015,-0.72987),(-0.31662,
            0.36338,-2.99431,-0.16523,-0.83749,-2.99558)],['whiteboard',['magnetically',(-0.15816,-0.20397,-1.56673,
            -0.77645,-0.93634,-1.17643),(-0.67866,-0.0789,-1.23913,-1.0753,-0.00844,-0.6882)],['cushion',(0.84595,
            -0.78776,1.40149,0.49159,-0.30662,1.25748),['slot',['cardboard',['supported',(0.30422,-0.16836,-0.99714,
            -0.44097,-0.00701,-1.09644),(0.40252,-0.02021,-1.12715,0.08237,-0.01577,-1.4879)],(-0.22461,0.08668,
            -1.29193,-0.59446,0.4703,-1.0774)],['drink',['designated',(-0.22035,-0.51244,1.72025,0.22962,0.06346,
            1.26552),(0.11174,-0.17725,1.28811,0.31324,-0.16338,1.41288)],['stably',['cardboard',(-0.11179,-0.40891,
            -0.8398,-0.07979,-0.59957,-0.99788),(0.01322,-0.05911,-1.34961,-0.79721,-0.28511,-1.69244)],['cardboard'
            ,(-0.13782,-1.11339,0.11201,0.27464,-1.14693,-0.02619),['conveyor',(-1.00808,-0.20733,-0.10062,0.0989,
            -0.12842,0.26728),['upright',['countertop',(-0.03355,0.06824,0.05298,1.52724,-0.25576,-0.16455),
            (0.05043,-0.21473,1.24995,0.57723,-0.12424,1.24925)],['contacting',(-0.16515,-0.11698,0.10429,1.23728,
            0.34629,0.95359),['in',['refrigerator',(0.04653,-0.08048,-0.37259,0.54863,-0.02363,-1.84493),[
            'workstation',(-0.30572,0.05639,-1.2086,0.43907,-0.32527,-1.21892),(-0.02263,0.2327,-1.31993,0.23895,
            -0.2191,-1.68813)]],['coffee',(0.14916,0.55442,-1.24106,0.2906,0.12965,-1.25166),['completely',[
            'against',(-0.09227,-0.04904,-0.25744,0.36743,0.30437,-0.19951),(-0.02357,-0.01411,-0.41944,0.41011,
            0.11728,-1.92927)],['checkout',(-0.42335,-0.36506,-0.09628,0.5123,-0.18123,-0.17597),['surrounded',
            (-0.1082,-0.25205,0.78782,-0.0683,-0.19572,0.48309),['basket',['shopping',(0.03026,-0.09175,-0.41585,
            0.01968,-0.71255,-0.39834),(0.03047,-0.03511,0.00283,0.11374,-0.92827,0.03968)],['warehouse',(-0.01259,
            0.03351,0.46512,0.28907,-0.33512,0.76125),(-0.02382,-0.17468,-0.06845,0.0556,-0.28309,
            -0.08912)]]]]]]]]]]]]]]]]]]]]]]))
        e.destination = colors(_choose(w,['use both',['release',['second',['cardboard',(32,80,81,32,0.349,0,0,0,0,0,
            0,0,0,0,0,0,0,0,0,0),(-16,48,189,30.072,0.315,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)],['designated',(16,64,216,
            31.916,0.592,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),(16,48,216,30.072,0.862,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)]],
            (80,16,0,32,0.475,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)],['counter place',['products',(32,48,108,30.923,0.936,
            -32,16,81,28.293,0.882,0,-48,162,29.76,0.634,48,0,108,29.76,0.535),['designated',(48,32,108,30.923,
            0.382,16,-80,54,32,0.224,64,80,81,32,0.218,48,-16,81,30.072,0.112),(16,16,81,26.715,0.398,0,-128,81,32,
            0.208,0,-16,270,25.92,0.115,-32,16,108,28.293,0.118)]],['bin',['pneumatic',(-16,-80,0,32,0.852,-64,-80,
            0,32,0.504,0,0,0,0,0,0,0,0,0,0),['receiving',['workbench',(-16,-96,0,32,0.621,16,-16,216,26.715,0.207,
            -80,-64,0,32,0.228,-32,16,216,28.293,0.084),(-16,-96,0,32,0.701,-64,-80,0,32,0.301,-32,-16,54,28.293,
            0.265,0,-48,162,29.76,0.136)],(0,-48,0,29.76,1,-32,0,0,27.84,0.849,16,0,0,25.92,0.461,-16,48,0,30.072,
            0.081)]],['file',['completely',(0,32,189,27.84,0.284,0,-16,270,25.92,0.172,32,0,135,27.84,0.147,0,-16,
            27,25.92,0.126),(64,48,81,32,0.686,32,80,135,32,0.322,-48,-32,54,30.923,0.098,-96,-48,108,32,0.082)],[
            'marker',(-32,0,27,27.84,0.878,-32,32,189,29.431,0.831,16,-16,81,26.715,0.744,-32,48,27,30.923,0.302),[
            'warehouse',(48,48,27,32,0.879,96,64,27,32,0.791,48,0,0,29.76,0.267,-64,-32,81,32,0.242),['of the',[
            'completely',(-32,48,81,30.923,0.183,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),['checkout',(-16,-16,270,26.715,
            0.558,32,0,270,27.84,0.486,-16,32,270,28.293,0.202,0,0,0,0,0),['workstation',(16,16,81,26.715,0.541,-32,
            16,108,28.293,0.435,0,-32,108,27.84,0.14,48,64,81,32,0.106),['place',['basket',(-32,32,54,29.431,0.804,
            -80,48,27,32,0.276,0,0,108,24.72,0.188,0,0,0,0,0),(-64,0,27,31.68,0.597,-32,-32,81,29.431,0.47,-16,16,0,
            26.715,0.184,0,0,0,0,0)],(-80,-48,108,32,0.86,-32,-48,108,30.923,0.14,-80,0,81,32,0.121,0,0,0,0,0)]]]],[
            'it on',['coffee',(0,-32,216,27.84,0.639,-16,16,216,26.715,0.535,32,0,270,27.84,0.337,0,0,0,0,0),['from'
            ,['and place',['adjacent',(-16,-16,54,26.715,0.302,96,64,27,32,0.273,64,16,0,31.916,0.08,0,0,0,0,0),
            (-16,-16,162,26.715,0.178,-16,-16,0,26.715,0.105,-32,32,0,29.431,0.084,0,0,0,0,0)],(-128,-64,27,32,
            0.485,-32,-16,108,28.293,0.241,16,-16,81,26.715,0.137,0,0,0,0,0)],(-16,32,189,28.293,0.197,128,32,27,32,
            0.106,0,0,0,0,0,0,0,0,0,0)]],['basket and',['storage',(-32,64,54,32,1,-32,16,0,28.293,0.239,0,0,0,0,0,0,
            0,0,0,0),(112,64,27,32,0.654,16,-16,0,26.715,0.233,32,32,0,29.431,0.138,0,0,0,0,0)],['bowl',(-32,0,27,
            27.84,0.315,16,16,0,26.715,0.1,0,32,216,27.84,0.077,0,0,0,0,0),['stable',['refrigerator',(0,0,0,0,0,0,0,
            0,0,0,0,0,0,0,0,0,0,0,0,0),['contacting',(-32,-16,27,28.293,0.347,16,-16,0,26.715,0.227,0,0,0,0,0,0,0,0,
            0,0),['countertop',(-64,32,27,32,1,-112,32,27,32,0.285,0,0,0,0,0,0,0,0,0,0),(-32,32,135,29.431,0.831,
            -32,32,0,29.431,0.213,0,0,0,0,0,0,0,0,0,0)]]],['place',['shopping',(0,32,189,27.84,0.269,0,0,0,0,0,0,0,
            0,0,0,0,0,0,0,0),['upright',(0,16,81,25.92,0.106,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0),(-48,-16,81,30.072,
            0.268,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)]],['whiteboard',(-16,-16,27,26.715,0.212,0,0,0,0,0,0,0,0,0,0,0,0,0,
            0,0),(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)]]]]]]]]]]]]]))
        e.tint=d.colors
        e.active,e.pose,e.hand,e.grasp=d.active,d.pose,d.hand,d.grasp
        e.give = _contrast(_choose(w,['close',(
            'HWCNCMJWCNCMMAC0CLLWCNCMFWCNCMKAC0DLOAC0CLNWCNCMIAC0CKDWCNCML8C0CKJ8C1CKQAC1DKGAC1CKH7C1CK'
            'N8C1CKPWCMCLF7C1CKP8C1CKEAC1CKJ6C1CKBWCMCLL6C2CKSAC1CKRWCMCLD7C2CKR8C2CKN6C2CKP6C2CJUAC2CJ'
            'CAB2DJ9WCLCKB7C2CJT8C2CJTWCLCKR6C3CJ5K3BJC5M3CJC5I3BJC5O3CJCWAC3CJA9B3CJLCC3CI5G3CJC97C3CJ'
            'V8C3CI5Q3CJCABB3CJT6C3CJJCC3DINCC3CI7WBKCJHCD3CI5E4BJBVWCKCJ5S4CJBPCC3DIFCC3DI89C4CIYAC4CI'
            'V6C4CIRCC4DHKYBKCIH5C4CIX8C4CI77B4CIDCB4DH8BB5CIIYBKCI5U5DICF5C5CIMYBKCH'),['transfer',['pneumatic',(
            'KHC0CLMHC0CLKPC0CLIPC0CLIHD1CLIKCOCKMPC1CLGHC1CLKKCOCKOHC1CLGPC1CLOPC1CLMLCNCKGKCOCKEHC1CL'
            'EPC1CKOKDNCKEKCNCKQHC2CKCGC2CKQPC2CKQKCNCKCPC2CKCKCNCJSHC2CKIFD3CKAGC3CKGFC3CKAPC2CJSPC3CK'
            'AKCMCJLFB3DJEFC3DKSLCLCJCIC3CJ8GC3CJOMDMDINFC3DJ8PC3CJ8KCLCIUPD3CJKMCLDHUHC3DJAIC4CJGMDLDH'
            'IMDLDHULCKCJ6GC4CIQMCLDHEMCLDH6PC4CIPFC5DJJZCKCI6KCKCILZCKCIMRC4CHHZCKCI8IC4CIKRC4CHRFB5DI'
            'IRC4CHNZCJCIGRC4CHFZCJCICMDKDHORC4CHWHC5DIPZCJCIERC4CHWPD5DIWKDJDI4GC5CI'),(
            'FGC0CMHGC0DMDGC0CMQGC0CMOGC0CLBGC1CLJGC1DLGSCNCLITCNCLMGC1CLESCNCLKSDMCL9GC1CLCSCNCKIRDMDK'
            'MSCMCLSGD2DKOSCMCLASCMCK7GC2CKQSBLDKGUCMCKEBCMDJKUCLCKFQDMCJEUCLCJHBCMDJ8SCLCJCBCMCJDPCLCJ'
            'MUBLDJJBCLCJABCLDISSCKCKCUCLCJ5GC3CJFEC3EINPBLCJHPELEIDEC3DIHEC3DIMBCLDIBPCLCILQCLDIOUBKDJ'
            'UGD4EJREC4DI6SCKCJPQBLDIE7C4CIK7C4CJ8BCLCIJPDKDIJEC3DIQBDKDIMED4DIAUDKCIBEC3DIPED4DIH7C4CI'
            'OBCKDIUSDKDJC7C4CI9PCKCIQUBJDJ9ED4DHA7C4CIRQCKDH3GC5CITEB4EH4SCJCISBCKDH')],['use',['conveyor',[
            'designated',(
            'KTC0DMMTC0CMITB0CMOTD1CMGTB1CMQTD1CLETC1DLSUD2CKCTD3DKOVD3CKMVC3DJGVB3DJQVD3DJEVB3DJIVB3DJ'
            'KVB3EJUI4BKDAUB4CJUUD4DJUG4BKDUK4BJCUE5BJDSSB4EICVB4DIUC5BJD8UB5CJUM5AJDUA5CJDWUD5DI6UB5DI'
            'CEICIDU86CICDAICIDUS96FGCGICICD8ICIDCCICIDTO6AICCLIAIDCJIBIDYUD6DHU67CHCD6HCHCCNHAHD4UB6CH'
            'DPH9HDTQ7AHCDRG8GDIRA6EFaUD7CHGRB6DFUWF7EFLRC6DFASC7DGSWE7DFNRD6DFD4HCHCU47CGC2UB7CG8SB7DF'
            'cUD8CGAWA7EFPRC7CFWWE8EFWSC8DFD2GDGDJYB7EESH8AFDSM99FDEXA8EEU28DGD0UB8CF'),['reserved',(
            'DSJMJKKTCOCMPT6MHLMTCOBMITCOBMGTDOCMBTENELRT9NELDUHLIJDJLCLE9TCMCLPR6KJITTCMCKQH3CLDDHLCLD'
            'DLLELDDOKFLCDQKGKD7TCLCKKRDMCJDFKDLDQJ4CKEQF4DKCHRCLCJFRFLDJVTDLDJMRCLCJBREKEJDDKDKD5TCKCJ'
            'PL4CKDDBKDJDQD5DJERR9KEIPN5EJDQB5CJEPP5FJCPV7IIFXTCJDI9RCKCID9JCID3TCJCIQ96BJDTRCJDIZTCJCH'
            'BVEJEGNVBJDGHVCJCGRV9IEGFVEJDGJVCJDGQ77BIDLVCJCG7RCIDH1TDIDHD7ICIDVRDIDHXRDIDGbTCICH7VCICG'
            '9VCICGTVCICGDYG9HF5RCIDGDWGDHCVVCHDGD5HBGEQ57CHD3RCHDG5VCHDGZRCHDGdTCHDG'),(
            'CEODODSK1CNCCKNCNCSM2DNCCGMFMFCIMBMCCCL8LGCMMCMCSI2BMDDOMCMDSO2DMDRD2BMEAFFLEMDQMCMCSF4HKH'
            'SQ3CLDDSLBLDDULCKDADE4DKCAKCKC8FCKCKSS4DKDRB4AKD8DC4CKTC76HJUFAJDJDWKBJCSU5CJCC8JCJC6GDJDJ'
            '6DC5CJWFCJCJR95CICDYJCICC6IBICVCA6DISW6CICEEJCIC4FBIDIEMIBHCR76CHC4DB7DIDaHCHBYFDICHEKICHC'
            'MeC6CHQF6EHDKeC6CHOeC6CHIeC6CHQeB7CHC4HCHCXCC7DHBOICGCGeD7CHSY7DHCSeA7DGEGICGCEIIBGCEeE7DG'
            'Sa7CHBBRHBGDR57CGCCeE7DGECHBGCZBD8DGQI7DGCDcGBGB2FBGDHUeB7DG2DB8DGSc8AGC')]],['cardboard',(
            'K8C0COI8C0COM8C0COG8B0COO8D0DNE8A1ENQ8D1DNC9B1DNS8C1CMA9C2CMU8C2CMW8C3CL89B3CLY8C4CK69B4CK'
            'C7B4DJa8C5CJL6C5CI49C5CJN6C5DIJ6C5DIEAC5DIH6C5DISAC6CIc8C6CI29C6CIUAC6CHA7C6DHP6D6DHQAB6DH'
            'F6B6DHWAC6CHe8C7CH09C7DH87C7DGYAC7CGR6C7DGPT9FGEPR8EGDPP8EGDG9B1CMPH8EGDPV9FFEI9C1CMPF8DGC'
            '67C8DFPN9EGDK9C2CMO9C2DMEUFFFEPK9DGDM9C2CL5BC8CFT6C8CFPX9FFEaAC8CF7BB8CFEQFEFDPD9CFAEOFDFD'
            'ESFEFD3BC8CF9BC8CFEMFEFDDGFCFCEIFDFDDDFCFAEWFEFDV6C8CFDKFDFDCAC3DK1BC9CF'),['completely',(
            '50GOJL30GMJJ00GLGJ22HGKD70CJGH14GHIFA059HC02DHIG52FCHB928BEA20GMHJ788BFC06FEED08EEFCB29CEB'
            'A49CEB72DBC9C0AADA86AADD849BDC7A9CECJHEAEE64ECEA04EIHFHNDDDE34BFDDMCCACE59ABEB32FFHDJNBCDE'
            'QABADEMOCECEMLDBDDE0CCBAFLBBDDA6ABDDAFCACE40FNKK907CGCD2CDBBGCCACELIEBDD56BECCOBBADDXMBDDE'
            'HIACDC5BBBDDNQCDCEREDBDDJPBCECKBDBDD38DDBBZNBDDDRIDBDDOODDDD60EMIJW1BDDDR8BBDDWHDBCDXCBBDD'
            'T8BBDDIFDBDDLQDDDD10FKIIVKBDCDL4BCDCCKDCDC6ECBCDNFCCCEBCBDDDY1CDCD98BBBD'),(
            'LWCOCNJWCOCNNWCOCNHWCOCNPWCNCMFWCNCMRWCNCMDWCNCMBWCMCLTWCMCL9WDLCKJYCLCKHYCLCKFYCLCKLYCLCK'
            'VWCLCK7WDKCKDYCLCJNYCLCJXWCKCKPYCKCJBYCKCJ9YCKCIZWCJCJRYCJCI5XFJEITYCJCI7YDJCIVYBICH3XFHEH'
            'bWBHDHXYCICH1XDHDG2SG9FEZYBHDG1QG9FE4VGEGE0OG9FE4ZGEGD2UGAFD0SFAFE0MF9EE4bGDFD4TF9EDbYAFFE'
            '3QF9EE2ZFEFDNVCLDK2OF9EELVCLCKdWDFDFPVCLCKJVCLCJRVCKCK6aFDEDHVCLCJTVCKDJFVCKDJ5RE9DELJC9CE'
            'JJC9CE2bFDEDDVCKCI4dFEEDOIC9CE7RD9CDVVBJDJ0KEADEQIC9CENKC9DEBVCKCIHLC9DE')]]],['countertop',(
            'RO0CNCRQ0CNCQH1BMDRM1CMDQJ1BMDRS1CMCRF1CMDRU2CLCRW2CLC6KMCKCRD3DLE6MMCKB6IMCKC6GMCKC6OMCKB'
            '6QLCKB6ELCKCPP3DJDSH4AKDRY3CKCPR3CJDPL4CKE6SLCKCSK3BJD6CLCJCPN4DJE4GLCJCPT4CJD4ILCJCPF4CJE'
            '6UKCJC4EKCJC4KKCJC6AKCJCRB5DJDRa4CJCPV4CJD4CKCIC6WJCIC68JCJC4MKCICPX5CIDPD5EIFR95BJC4AJCIC'
            'Qc5CICPZ5DID4OICIC2FJCHC6YICIC66ICIC2HJDHC2DJCHCR76BIDPB6DHD48IBHCQe6CHC4QICICSc6CHC2BICHC'
            '2JIEGDP97BHC4SHDHD6aHCHC64HCHCR57BGDSe7CGC2LGEHD46HBGD29HBGDP78BGDOJ7AEE'),['dining',['coffee',(
            'ZK0CNCZM0CNCaI0CNCZO0CNCZG1CNCZQ1CMCbK1CMCbM1CMCZE2CMCbO1CLCZS2CLCbG2BLCZC2CLDbQ2CLCZU2CLC'
            'bE3CLCbS3CKCZA3CKCbC3CKCZW3CKCbU3CKCbA4CKCZ84CKCYI4CJCZY4CJCbW4CJCcI4BJDb85CJCZ65CJCbY5CIC'
            'Za5CICb66CICZ46CICba6CICZc6CHBb47CHCbc7CHCZ27DHDZe7BHCb27DHCbe8CGCa08DGDY0AEEEYM4CJCYK4CJC'
            'dUAEDFYO4CICcK4BJDYG4CJCcM4CIDYQ4CICcG5BIDYE4CIDR0CFCET0BFCEO0CFCEcO5CIDdQABDFdS9CDEYS5CIC'
            'YC5CIDV0CFCEM0CECEcE5CHDYU5CHCK1DEDEc0ADEDG0CEDEcC6CHDYA6CHCE0CECEI0CECE'),(
            'bM0BMDbO0BLDbK19LEbQ2DKDdO3BKDTQ3CKETO3CJDUM3CJEdQ4FJEcI86HIcS4FIEdM49IETS4DJDUK4CIDUI4CJD'
            'aS4EIEdK86GHeIB6GIZK6BIFZP6BIEeS7GHFcGA8IGcU6EHETU6DHEaI88GHTG6DIDZM6CHDVP6CHDXU7DHFTE7CID'
            'aU6DGEeU8GGFaGE8GHVR6DGDeGB8HGWW6CGFYS8DHETW7CGDTC8CHDYI8CHFXK8BGFYFB9GGdW9GGFTZ7CGDNS8CHE'
            'aEEAHFbW7EGEVT7EFEOQ8CHDWY7DFFVG8CHENU8CGDTA8BGEXN8AGDSI8DGDRE8CHCXQ7CFEYCDAGFSM8DGDTb8BFE'
            'eYAGFFSK8DGDOO9CGDWIACHENW8CGCcECAHERC9CGDXAEBGFcYBGEFT8ACGERG9DFDFC9DFE')],['barcode',(
            'US71FOWSA0BOTU17NFSW19NDYSB1ANaK1CMCaI1CMCaM1CMCaO1CMBaG1BMCSY2AMDaQ1BLBaE2BLDbC2BLCcJ2CKC'
            'Sa3BLCcL2CKCcH2CKCcN2CKCbS3BKCcF2BKCcP3CKBbA3BKDVU65HISc4BKCSS65GIXU84EJbU4BJBb84BJDUW58IF'
            'VcC5AJSe5CJBb65BIDZUF6FHRU59HDXcB6BIWW69HEd96BHDdB6BHDd76BHDdD6BHDabICHBaYIBHCUe79GEc46BHD'
            'cW7GGEZC6BGDePIDHCATHCHDadHDHCeXBHCHUY98FGAVHCHDARHBHDWeC7BH9LGEHEeRHDHCBGHDHDeNHDGCc27BGD'
            'YQ78EEYN6BFB9PGCHDBCGDHDZWG9GDBEGCHDANGDHEAXGBHDXY7CFEcYAGFFBIGDGEYL6CFC'),['products',(
            'KQD0CLMPD0CLIPD0CLOQC0BLGPD0CLQQC1BKMRC1CKEPD1CKIRC1CKLUCNCKSQC1BKGRC1CKJUCNCKCPC2CKNUCNCK'
            'HUCMCKPUCMCKFUDMCKERC2CJUJLDKBUQC2BJUHLDKCAPD2CJVFLCKCDUCMCJRUBMCJCRC2BJVDLCJBWQC3BJBUCLCJ'
            'TUDLCJ8PC3CJSH4CJCARC3BIVBKDJCSF4AJCVUDKCI9UDKCIRJ5BJDYQC4BIV9KCICSD5BID8RC4BI6QC4BIXUCKCI'
            'ULJCIC7UCJCI6H5BICSMAJEHKOD5CHWKG6EHWHJCHCZUCJBHaQB5CH4QC5BHW7JCHC896CIC6F6BHD5UBICHSB6BHE'
            '8B6CHD6OD6CHT96BHDOOD5CGUNDICG776DHC6J7AHDYLE6FGbUCIBHaLC6EH756CHCW5ICHC'),['and place',['kitchen',(
            'J8B0CMH8B0CML8B0CLN8C0CLF8B1CLAO9NEKD8B1CLDR3HLE8OBNCKCP5LIIP7C2DKDT3FLCCN8MFJAQ7LGIB8B2CK'
            'AMAMCKCX74GKP9D2DKBS3HKDEP5IJG8QAMDJ6ODMCJAX74FJBU3ELB8MCMCJR8D3DKEX84EKFR4GKD6QDMCJ98C3CK'
            'DV4CKC8X84EJEN7KGHG4C3DJCLALDIFT5FKCT8E4EJE4C4DJ6MDLCI78C4CJ4PELDIK4B4FIQIHJGHP4C4EJI4A4EI'
            'N4D4EI9S6IHFC4C4DIJaFJEI4REKDI4NEKDIR4C4DJELAKEHAKBKCIV8D5EJQKHJGGSHHIGGHAA4DHGP6HIE6XA5DI'
            'LaEJDJ58C5CI9U5FICHaEJEIFAA4DHOXD6EJGXB5DIOJFJEHJAA4DHDAB4DH8KCKCH2PFJEH'),['leaning',(
            'VHODMEVFODMEVJOAMEUDNDLFVLNALETGMGKHTIMEKEVNMCKEGIDMGJUBLAJEWPL9JFWDLDJFSELEJGQGGKEJIICLFJ'
            'EICLFJTKLBJEIEELEIOGGJEIKFFKGISCKBIFMOFKEIXFJBJFMFFJEICH9JGIXLI8HGU9K9IEGEEKEHXRJBIGSAI7IF'
            'WBJCIEGGEJFHUPJAHGP8J9HFTNJFHFNAJEHFXIJBIER8H8IGOOEJDICE9JGGKOCJDIKIDJEHEGCJFHYPI9HGJSCIEJ'
            'IGEIFHINCJEHEECJEHKDGIFGVRJEHFXNJCHFMJGIEGAG9IFGQ4IDIEBLBHHHLBIGGFMHGHEH9E8IFGP6ICHFN8IBGF'
            'LSDIDIQAH9GGBNAHIFC597EH7DAIEHDKCIFHICFIEHTSGEGH8L9HFGOKGGEHE597EHGNCIDH'),['adjacent',(
            'II0BMDIO1ANCIK1CNCIG0CMDIM1BMCIQ2FMEKRBMDNIE2CMCMRCMDMQJNDLCQHNDLDQNNBLCQLNALCIC2CMCQFMBLD'
            'QPMCLDORFLDLQDMCKDIS7KGKIA3CLDQRIIIIBGLDKDBELBKCI83DKDQBLCJDBIKEKFBCLAJEXK4CKDLTDKEKLOC4DJ'
            'XI4CKDNOG5EKI65DKCXM4BKCAKJGIGQ9KCJDXF4DJDSMKBJDAAI8IGSHKDIEXD5CJDSKKBID9IHIFI9CJ9IE8LHHGH'
            'SFKCIDXO5CJDSOJBIDQ7JCICI45BJCNTCJDIXB5CIC9GIGGG8AH7GH6LEIFIXQ6DID9EJDICSDJCHD7IGGGGSQIDID'
            'XS6DIDGO6BHDZI6CIDX96CICQ5ICHCSBIDHE4LBHDIZG6CID88F7FHZK6CHDXU7CICZE7CHD'),['against',(
            'GM2CMKRK4JKJQH3AMIOJ3GLIaI2CMDJF4GLIaP2CLEJOAHNIaK1CKEQQ3BLICQ39KIJMABMLEN4DJKJQAAOHRM4CLH'
            'GK49JJNF7HLIIH4FLGEP58JJaM3CLEbG3CLCOH4EKIQO4DKIED3GIIaB3CLFLLG5KHZG5ELEND5EKHNB5DJIMO9GJL'
            'QF6CLHIKA8JKDG4AIICO5DJIZD4EKFMHAHKJJ95DKHID5DKGa94BJFTK9HJJHR7AKIEL5CJIGO5EJHXL78FLaR3CJD'
            'SF58IIMJ9GLHDB4EIHbE5FJESI8DGLBJ7EJIa74BJDM7A8JIGG7GHIVKFFHKNL97IILQBBLGCL6CJGWN6CIILFCHJI'
            'FR8CKH9N8FIIKHBHHJTD87HIGI7AJHPBFCKIBG7AIHJ77AJHZ55BIEN96CHIOOEGHJJB6AIG'),['designated',(
            'VGO6LHWIN6LHUDO7LGRO2JKIQM2KJIXKM6KGTBN7KGRQ3JJINL3IKHON4JKITQ3JIIS9M8KFSS4JIIXGM8KFNJ3IJH'
            'ZML7KGQK3IJHUS4IIHPP5IJIS7MAKFYIK6IHWEL8JGTO3IIGNH4HJHUU4IIHR5LAKEVBK8JGZKK8IGSM4HIFU9K9JE'
            'PR6HJGPI5GIGZOK8IELF6GIHVW5GHGLLBIGJWT6GIFNP9IHIR3JAIEMN8IFJKD6HHGSU6GHGQ7JAHENF6FHFXMJ8GE'
            'TFJ8GEaQI9HEVQ6HGFQT8HGHXV7GHFWY6GHFTW7FHGXA6DHFSDJ9GERBI9FEbOG8HFQ1IAHELH7GGFX86EGEQ9IAFD'
            'T5HEHFP3IAGEMD7FGFYC7EGEZE8GGFW67EGEUY7EHEYX8FGFbSH9GEKB8FGFaG7EGEP5IAGD'),(
            'LI0EMELM1GLFKE0FLEKK1ELFKG1ELEMK1FKEKC1FKELO2GKGJI2EKEJA2EKDNO3GKFMQ3GJFIC2EJENM3FJEJ83EJE'
            'IE4FIFOR5GIFI64EIDNT5EIDMG4DHEH84EIEI45EHDRQ8HGHSSAIFIOV6EHDHA5EGEIG6EGERO8FHGOHGBIEH26DGD'
            'TQBHEHG46EGEPPEGGHOJGCIFQSFEIEOX7DHDPLEBIFNDGCHEFIHAGEPNEEHGGQHBGDUSAGEGOFFCHGFGGBGEG67EFE'
            'ZNHAGDGOHBFDGKHBGDMV7EGDIRHAFDWJFBHEM7GAGFEEGBGESEFCHEH07DGDNBFCHEVHFBHEQUFEGEITHBFDZLHBFC'
            'RLBAHEDGGAFESUCDHDPZ8DGDZPGAFDDCGBGDFMHCEEL4FBFEMI1EKEVLF9FEGSGBFDLE1FKE')]]]]],['side',['workstation',
            ('IFCOCLKFCOCLGFCOCLMFCOCLEFBNDLLAB1CLOFCNCKNAC1BLGAC1CLJAC2CLPAC2BLEAC2CLQFBMBKCFBMDJLHBMCJ'
            'RAD3CKEHBMDJGHBMCJJHBMDJC9B3DKH8C3CKL8B3CJN8B3CJNHALDIJ8C3CJF8C3CJAGCKDJP8C4CJSFDKDJA9B4CJ'
            'PHAKDICHBKEIR8C4CIT9E5EIKRA5EI8AB5DIRHAJDI8FBJDIUFHGHFMQ96FICBA5DH6AB6DH6F8HGGABB6DHOP97FH'
            'TBF7GGIRB7EHWN88FG7H9HGG5D7EHD88B6DHAEBIDGUDHCHDQO99FHATE7EGCMD9GHD7B7DGGJBIDFTHEGGGXG8CGF'
            '68C7DHXL79FFVAE7FG4B7BGD49A8EGGSB7EG9NDAGHX998FFIXC7DG8RF8EGWP8AGFGQC9FH'),(
            'KTC0CMMTC0CMITC0CMGTC0CLOTC1CLETC1CLQTC1CLCTC1CLSTC2CKATC2CKKXCMCJMXCMCJIXCMCJGXCMCJOXCMCJ'
            '8TC3CJUTC3CJEXCLCJQXCLCICXCLCISXCLCI6TC4CJWUC4CIAXCKCIJVC4CIHVC4CIUXCKCILVC4CIJaC4CILaC4CI'
            'HaC4CI4TC5CIFVC5CINaC4CH8XCKCHNVC5CIFaC5CHDVC5CIPaC5CHYTC5CIDaC5CHRaC5CHPVC5CIBVC5CHWXCJCH'
            '6XCJCH2TC6CHWSC6DHBaC6CHRVC6CHTaC6CH9VC6CHaTC6DHKcC6CGIcC6CGTVD6CHMcC6CGYXCICG4XCICGGcC6CG'
            '7VC6CH9aC6CGOcC6CG0TC7CHEcC6CGVaC6CGQcC6CG5VC7CGCcC7CG7aC7CGScC7CG2XCHCG')],['contacting',(
            'QHAOGNDEOENCDGOFMEDINFMDOGANFMSHBNEMDCNCMCDKNCMEDONCMEDQNDMDLA2AMDDMNCLFUHCNCLDSMEMDDAMALE'
            'L837KGLC2EKGWHDLDKDULCLDN766IINIGJJIOE7JGIQF9KFJC8K8JFJB3BJEDWKBKDO595GIME8IHIYHCKDJDYJCKD'
            'L666HGMGDJIHJD5DIFQ595EIKH7IGHWJDIEIJF5DIEJ959HEB6I8HGNKFEIIDaICIDaHCJDITJCIEIS4B6DHOPE9IH'
            'QLCDHJIH7GGFLJDHGHQ3A6EHN96AHEYJDIEHPRE8HGSFBIDHM497EGMMEEIHSOC9FIO3A6EGNC7GGEOMDDHHPJCGGH'
            'SLBCFJU3C6DHQPA8HFDcHCHDP797EGaJBHEHcICIDGKOBFHGIOAGEIBIFHFFRJBGFHJJ8FFG'),['shelf',['shopping',(
            'II51HNLNOJKJQDO9MIDBMIMHMKD2JNMDB2KMHK35ILPFMCMIPMLGMIPQNDMHPOLGNGIN39LJPSNCMGEKKCNIRGH4IL'
            'EHG3JKE9KHKIPKKBLKKLC3JKLPLDLILII9NHRMLFKIKDC4KKNMGILKQBL7JHGP5CMIOIC5KLG8KHIJRKLFJIDQJDND'
            'PUMELEROMFJHKG76KJ6Q2CKDCGL9IIID84FLDDKDJINOFENHODD4HK6O3DKETFC4IIIQCJIKMSIHJI6S3CKDH6JHII'
            'EOFEMHGHF7KJ6M3BKETKHFLHXJKGJGFSAFLJRSJDKGCIG8GMMBB9LJWNLBJEPWKFKFNWKDKGDMGBMHFBIFIJMFB7HL'
            'SCI9KHMYIIHIDUIDLFGU5BKGNQHCLHFEH9GLRIIAKHFM96JI7K4BKFR9KBJDRQIDLFJ5GJGJ'),['designated',['checkout',(
            'IH0BNCIJ0ANDLQBNCNIL1CNCQLNEMEIN1DMCNQDNCMIF1BMCQNNFMDJP4KJJQGNCMCQJNCLEPPKJJIRENCLCJD1ALD'
            'JR8LGLKI2AKFKG2AKDKK38JHPRHKHJRCLCKDSJLDLDJB3AKESHLCKDHP4GKFLOALEKSLLEKDKM4AJFRPKGJFONLDJE'
            'RAKEJDMSCKCJK94CJDMLD6AKHD4CJDPEKAIENJDBALPCJBIDOLH8FIJ75CIDSNJEIDLB6AIDR8IEHDI96CHELE6AGE'
            'PAIDHDOHHCFHL77AHEJ57DHDTDIDHCGM6CGCTFICGCTBHEGEHB7CGER6HDHDT9GFFFHR9FFFNEE8BHMHBCCIGK7CFC'
            'T7GFFEL58BGDGH8CFDNPENCMQHNCLDP8GCGDJ3AEFFH4AGDFM98BFDRRFEEER4FCGDGF9DFD'),(
            'LMOCNCLHODNCLKOCNCIM0DMCLOODMCIH0DMCIK0CMCIO1DMCLFNCMCIF1CMCLQNCMCIQ1DMCLSNCMBIS1DLCLDMCMC'
            'ID2CMCLBMCLCLUMDLCIB2CLCIU2DLCLWLDKCL9LBKCIW3DKCI93CKCLYKDKCIY4DJCL7JBJDI75BJDIa5DICLaJDIC'
            'Ic6CHCLcICHCIe7DHCLeHDHCL5HBHDI57CGD7M9DHD9MFDHD9OFDHD9KFDHDLIODNC7I9DHDII0DMC9IEDHD7K9DHD'
            '9QFDHD7O9DHD9GEDHDJM1CMC7G9DHDJK1CMC7R9DHDJO1DMC7T9EGD9SFDGDJF1CLCJQ1CLC7E9CGDJS2DLCNQGEEE'
            '9UFDGD9EEDHCNUGFEENSGEEEMMMDLCMOMDLC9WFDGDJD2CLCMKMDKC7V9DGDJU3DKC9YFDGD')],(
            'JLFOFLHMFOELLLFNEKIOFNEKFPFNELFMFNEKHI93FMFJA3FLDPFMEKNKFNEJKNFMEJDNFMEKNMEMDJJH94FLDJA3EK'
            'LHA3EKHQELDKBQFLEJBNELEJPMDLDJMOFLEIBKA4EKKPELEI9QEKEJNGA4EJPKEKEIDRGKFHFRGJFH9KA4DJ9OEKEI'
            'RLEKEHRIFHEIOODJDH7LA6EH7QDIEHBSFIFHPGB7EI7OCIEHPIFGFHJRCIEGRNCIDGTHEGEIRFB7EH9SFHFG5LB7DH'
            'LFA8FHVHDGDHFHA7EG5PCHEG3QCHEGTEB8EHPEA8EHDTEHFFAUFGFFTKDHEF5RCHEG8UFGFF7SEGEGLJDFDHHSEHEF'
            'FTGFFDMBDHDFOADHDF1QCGDGVKEGEFMQDGEFVEBAEHBIB9EGNIDCEHQPBHDFHOFNEKJJB9DG')]],['parts',(
            'BK17MGCI16MFCECOANAFCOBNAM27MGDG1DMDFJMILHELMHLGEEBNDMHHLIKGIFLIKH8FCMBM9O37LGADCMBLJDKIKH'
            'DNLHKGFCJIJH8Q47KGHDKIJH6FCLCL8DCLBLKBJHJHHBKHJFCPJGJHI9KGJFHJJIIH4FDKCK6DCKCKBRJGJGGFHIIH'
            'K9JGIGJ7IHIG7S58IFM9IHHHG9JGIFGLIFIF4DCJCJ2FDJCJL7IGHGATIGIGDCGJFHMBHHHGL5IGHFLDHHGGH7IFHF'
            'FHFFJF2DCICIN7HGGF0FDICIKFGGHF9VHFHF5T78GF7O78GF9K78GEN5GFHFFNGEHFJ5HFGFJHFGGG8M78GF6Q78GE'
            'AI6AGDP5GGFF0DCHCHM3HFGEO3GFGE8XHDHEO9FGEG5V89GFAdE8DHP7FGEGQ3FFFFEAHEGC'),['basket',['counter',(
            'KL60HOMK60HNIM60HNOK71HNGN71HNQJ71HNFP71HMMM71HMOI72HMKN72HMDP72HMSI72HMIO72HMQH72HLEN72HL'
            'BQ82GLUH82GLSG73GLWG83GK9R83GKUF84GKYF84FJBO85GJ7S95FJWE85GJ9P95FIZD95FI5T96FIbE96FI7Q96FI'
            'IK96FHGL96FHKJ86FHbC97FHMI96FG3UA7EH5R97EHdDA7EHdBA8EG1VA8EG3SA8EGWIA8EGOL72HMUJA8EFYHA8EF'
            'QK72HLDQ72HM1TA8EGSJ72GLaGA9EFBR83GLGP73GKDN84GK9S85GJ7T96FIYD96FI5U97EHOH97EGKM60HOML70HO'
            'IN60HNQG97EFOJ70HNeBA8EGeDA8EGKK61HMQI71HN3VA8EGIL61HMMJ61HMFN71HM0XBADD'),['release',(
            'KSCOCNISCOCNMSCOCNGSCOCNOSCOCNESCNCMQSCNCMCSCNCMSSCNCMASCMCLUSBMCL8SCLCKWSBLCKKUBLCKMUBLCK'
            'IUBLCKOUBLCJGUBLCKEUCLCJQUBLCJ6SCKCKYSBKCJCUCKCJSUBKDJ4SCJCJAUCJCIUUBJCI8UCJCIWUBJDIaSBICI'
            '2SDICI6UCICHYUAIDH4UDHCH0SDHCHcSBHCGaUAHEG2UDHCGcUAGDF0UEGDFeTCGDFKRBLCKIRBLCKMRBLCKGRCLCK'
            'ORBLCKERCLCKQRBLCJCRCKCJJDB9DESRBKCJJFB9DEHDB9DEARCKCJLDB9DEIeCECFKeCECFMeCECFLFB9DEIBB9CE'
            'GeCECFOeCECFFDB9DEURBJCIWEC9DEQeCECFbW9DEC8RCJCINDB9DEGBC9DEEeCECFKBB9DE'),(
            'LYDOCMJYDODLNYCOCMPYCNCMDZCNCKFZCNCKHYDNDKFeF2FKEXBNCKBYBMCKDeD2EKBdC2CKHeG3FIRZCLCK9ZCLCJ'
            '9dB3DJCWBKDJBaDLCI7ZCKCJCTD3CIRXCKCJGWCLEIIWDKEITYCJCJIaDKCI9XCKDI7dD4CIATC4DIOaCJCJETC4DI'
            'LWDJEJJeG5FGLaCJCI7XCJCJVYCJCIDcC4CH5YBJDIGPA6FHGUD5EHOWBJEH8TC5EHIQD6EI6TC5CHFcD5DGTaBICH'
            '5dC6CHGR8BJD3ZCICHXZCHCH4TC6CG5WCHDH3XCHDHCND6DGKQC7DGXXBHDHITCAEITWDIEFLSDDDIZZCHCHEOC7DG'
            'VaCHCGVWCHDG5aCHCG1YCGCG3dC7CGZXCGCH2TC7DGAMD7CF4OC7DFEVCDFH9VCFFGJOC7CF')]],['marker',(
            'HJC0BMKJC0BMFJC0BMMJC1BMDJC1BLBJC1BLHEFMFKJDHLHJJLC2DKFFDMCKHLB2EK9JC2BKDECMBKELE2DKLLD3DK'
            'FDELDKCLC3CKKBJIJHOJD3BK7JC3BJBEALDJHCGKGIALB3EJLEDLCJL9JFJEGWCKCJKWCJBJIWCJBJEWCKCJ5JC4BJ'
            '9E9JEINLD5DJ8LC4CICWCKCJJFEKDHAC8IFHM7JDJCOECJBIQJD5CI8C7HHG6LC5DIGYBJCIJYCJCIAWCJCI3KC5BI'
            'SKD6CIMWCIBIEYBJCI8WCICHUNICIBLYCICHUJE6EH3IC6BH7EBIDHCCCICHQEDICH7A7FHESIC6CHQLC6DHM5ICHC'
            'CYCICHULHAIDUPICHBAYCICH6WCHCHURICHB1KB7CHSEBHCHMBGGGFDGCICFOXCHCHWLHCHB'),['left',['completely',(
            'UGC0DMWKGNEMWGA1EMSHA1GLULENDLYKHMGKWMILGKUNIKGJYG93EKUIA3GJXEA3EKRK4HJFSMBKEIYMHJFHSFG5EH'
            'VEF4EIURI8HFaJFJEIQGF5GHTPJEIDQI78IGQ8JAIEUCJCIBWTF6EIaF95EHQEJAIDYIEIEIQAI9GFPK6EHEYTE6DI'
            'WOHGGFS9H7FGZDA6EGUTG8FGQCIAGEVAIBHCaLFIEGWI98FGN7E8FHT6IDGESDICGCP6F8FGU8F7EGO9HBGFWRG8FE'
            'QM7FGESRG8GFROEGGFbHFGEHWCHBGCT4GAFFbDA8EGW8G8EFOBGBGESBH9FER6GCGEHDBGEGL7D8FFcJEGDFaTD8CG'
            'KK8DFEHH8CFFM5E9FFFCAFFFNH8BFCK5EAFFWVE9EFL2FCFEXAGCFBUKCNELM9EBGFNQ9DGD'),(
            'DMC0DNBMB0DMFMG2IL9MB1CLHMJ6IIGOLAKD7MC3CKGQLBKCGSLBKC5MC4CKQMI7HIML97FKEKD6FJSMI7GH3MC5CJ'
            'ROI8HFGUJCIDOMB6GICKB5EIJMF7EJMN78GGCOA5DHSGIFHGEOG7HEFXHGGGMF86FGRKIBHF1MC6CIGKF7GHERIBHC'
            'ND78GFSIICHEDWDHFHIFC6EHOA79HEGGD6FGRQHAGFBXEHFHAOA6DGUME7FHAKC7DHUFGFFHQIGCHFJDB6DGKFB7EG'
            'GEE7EGETHCHCTOG8GFNQ7CGF8OB6CFLD97EFPC8AGFMB89FEPOE9FGQGFEGHDYBGFGIOHAFEPKGBGF9XEGFGTQG9GF'
            'EHC7EFEEE7EGFZGEGETKHBFEIKGBFFBHC7FFREFDFGFCE8FFHCE7EF8KC8DGUHGDFEOFAAGF')],['of',['conveyor',(
            'JS1JNHKU0HNFFQFOENLW1GNEHQ9NFMDQHMGLHWE1CMBSCNEMJQ5KJI9SBMCLMY2FMCJYL8LD7SEMCLFY2CLBHS6KHI'
            'FVA3DLDSGLFKBQELFKKbG3EJ5SFLDKMb93EJPbC3CJDX3BJCIcE3DJRbD3CJFSFJEJLdD3CJEa58JEGOEKDJGb75FH'
            'NdB4CI9QDKCJ3TGIFIPdC4BITbC4CIEc67HFRdC4CIIU5BHGIOCJEIBU8IFHTdC5CIVbD5CIDV5BIE7QEJDIEOFIFG'
            'JWD7IHIaG6GGCc68GF2VIGHFGd96EHVdC5CH1TGGGGLS7HGFDe6AHEXbD6CH3RGHFGCa68GEJeE6CH5UFIDH1XIDHD'
            'BW6CHC0VHEHE9UAICHXdC6CHZbD6CH7UEICG5QFHDG1ZHCHCBY7AGCBe79GEAb88FFZdC7CG'),(
            'QPDODNOPDODNMPBODMSPCNCMUPCMCLKPAMELWPDLCKIPBLCKNRDLDKGPDLDKLRCLDKPRDLEKYPDLCKRRDKDKEPCKDJ'
            'TRCKDJJRBKDJVRDKDIaPDJCIFRDJEICPAJEIHRDJDIXRCJDIPXB5DIRXD6EHDRDJEHNXB6DHcPEIDHTYC6CHKXC6CI'
            'ZRCHCHVYC6DHIXC7DHBRBHDGGXC7EGRZC7DHMZC7DHOZB8DHEXC8DHbRDGDGXYC7DGePEHDGAPBHDGKZB8CH7RDGEG'
            'ZYC8CGBN8EFDCL8CFE9RDGDFIZB9DGRNEGDFKN9FFDcNFFEFFTDGFECXC9DG5RCGEFbYD8CFPNDGEFKL9AFD8PDFEF'
            'GZB9DGeNEFEETNDGDFdRDFDFAXBAEGTWB8EEDNAEFDDTDFEEMOALDKEZCAEGWNEFDEMLA9ED')],['and',['whiteboard',[
            'magnetically',(
            'KXODMEKVMDNGKZNDMELTLDNEMRLELDJbMDLDGU28KFFY29JFFa29JFGS38JFFc3AJFFW2AJDJdKEKENPKEJEMVKEJE'
            'Ee4AJEDc4AIEHY79JGKRH9KGLPIAKFIR88KGHa98JGHW7AJEEU59HEDa4AHDNKJEHEIT98IGMXIDIEMNHCJEBW5BHD'
            'JOAAKEGQ6AHDNTJEHDES5AHECT69GENIICIDJIABKDDY6AHDBY5AGDJMBBKEDW6AHDPMIDHEDN5BGCAa6BGDLKHBIE'
            'OGHDHEIKABJDCe6AGDAU6AGDLbIDHDDL6BGDOEIDHDLIFBIECR6BGDPOIEGEKGCAJEHeHDGECP6BFDBc6BGDPKHDGD'
            'GO7AHDAe7BGDDJ6CGCORHDGDEH7BGCAS7BFDIGABID9X7BFD9c7BGDJEBBIDOCHDFDAQ7CFC'),(
            'JQ0ALFJO1AKGIS38JHFI47JGHH66HJTHA4GJMQKEKHGU49JGMHF5IIJM5FJHKWJHIGFG57HHVGC4EJHF57HHDJ47HG'
            'LSHHJHKIB6IIMFG6JHMMG9KHSJ86HILUHHIHHQ4BIFNOJEJFCL66GGMKHAJHRGB4FIOGE5GHKGD7HIHMAIGIJYHHGH'
            'EL59IFAN77GHDH58HEQJA7FJ9P68GGKKBBKGWMIFHGGW6DIFTFB6EIIJ99IHOIF7HHVID6FIQL89HHSL6AHGIU8AIF'
            'LOC9JHVOGGHGGS78HFXGD6EHMDG9IFOLC9IHIWFGIFHD69GFRN8EFIFE79FFOEE6FGTNAFGHREB6EHUQFGGGCNA8HF'
            'AL87FGTSGFGGHO8FFGPNAFHHHZFHFGGK8CHFCPEBJE8R79GFCRGDIDJEA8GGFNEFDIKBB8GF')],(
            'HJLMJLHLOHMFJIHNFMGNOFMDFJJLIKLICNFMJKJMHKOM1CMEHHJKHJGPNCKEFLLIJGOJ5IJIDKIKHJINNEKDLKBMEK'
            'NO3AKFIPMBJFJGHKFJCMKHIGHRLAIENHBKFJFRLCIEEPKDIELGDKFJOQ4AIEQL5DKFMQ59HFDSKCIEBKIHGGENJEIE'
            'DIHIGHPO6BIGAMIGHFDUJEHDJRI8GGFHGHFHNS6AHEPH8GHGHTJAGEQJ7FHFKMIHGFFTJCHE9OIFHECQJCGFCOJCGE'
            'MM7GGE8QHDGEHVIAGEDWHCGEJTG8EGMU99HEKOHDFEFVHBFEFXHCFEHFGEFEAQGBGF7SGEFERO9CGFBTGDFEBWGDFD'
            'CYGCGE9SFDFFLSB8DFNFEFFFOL2FLEHXGCFDQQ9BFFEaGCFE8MFEFENJ7LGJIDGCFD7UFDFD')],(
            'LcBOCONcBOCOPc9NENJcBNDNOU1ENEHcBMDMPW2FLDFcBMDMRcBMCLUcCMCLCcBLDLAcCKCLNW4FKDXUKDKDPY3DKD'
            'WcDKCKQU5CJFMU4CJBYdDJCJOa5FIDWYJEJCXWJDJCTaDJCINY5CIBVUJBIGLW5FIDKU5CIBVWJCIDadCICISeCICI'
            'LY6BHAYYIEHCVaGHGFRX7FHERaBIDHUeCICHBZH9HETUFAEIWeCIBHQeBICGcdCHCHUYHGFFEU89GFZUHDHCXaHEGD'
            'Ma7DGAEW9FFFJa8BGDedCGDGJW8EFDZWGDGCNdBMCMLdBMCMJdBMCMEcALEMScCMCLHdBLCLGXAFDFCbCKCKAbCKDL'
            '8cCFCFJY9BEC5PFBFDHa9BECZaFBECFeCFCEPa6GIDGUADEE5VEEEE4RDECF5TECEERU8CJG')]]]]]]]]]]]]]]]]]),20)
        e.give_quality = _choose(w,['bin',['let',['receiving',0.69192,0.69962],['mounting',0.74741,0.75101]],[
            'the table',['place',['kitchen',0.57724,['stovetop',0.37256,0.43917]],0],['take',['against',0.45035,[
            'designated',0.3768,['refrigerator',0.34409,0.35338]]],['whiteboard',['magnetically',0.3045,0.38267],[
            'shopping basket',['bend',['checkout',0.4105,0.40157],['bottled',0.45075,['counter',0.49317,0.47305]]],[
            'it stably',['checkout',0.4767,0.39218],['office',['workstation',0.49597,0.39209],['door',['warehouse',
            0.4228,0.49901],['second',['surrounded',0.51396,0.47379],['adjacent',0.4684,['upper',['designated',
            0.57815,0.55157],['marker',0.55672,['coffee',0.67763,['wheeled',0.67723,['and',['upright',['countertop',
            0.63209,0.62608],['medium',0.62595,['cardboard',0.61946,['release',0.61478,0.61687]]]],
            0.64532]]]]]]]]]]]]]]])
        e.give_offset = _choose(w,['bin',['pneumatic',0.28747,['let',['receiving',0.40195,0.39958],0.35192]],[
            'inside',['bottled',-0.39533,-0.37748],['take',['file',-0.28696,['completely',-0.15124,['refrigerator',
            -0.20685,-0.22784]]],['floor',['checkout',-0.39471,-0.16123],['near',0.47686,['coffee',0.44905,[
            'barcode',-0.2966,['table',['and place',['adjacent',-0.15062,-0.2068],['stovetop',0.10107,['release',[
            'surrounded',-0.06762,-0.1035],['cardboard',0.00948,-0.0217]]]],['desk',['marker',0.04472,['workstation'
            ,0.16224,['release',['storage',0.19267,0.19141],['whiteboard',0.22106,0.21882]]]],['countertop',0.28235,
            ['supporting',0.2211,['it',['counter',0.11853,['belt',['carry',0.02143,['cardboard',0.04707,0.06352]],[
            'contacting',0.0118,['handles',-0.02355,['designated',-0.00548,-0.00967]]]]],['warehouse',-0.15363,
            -0.05785]]]]]]]]]]]]])
        d.effects.append(e)
    if d.ng>1:
        e=SimpleNamespace()
        e.level_fraction = _choose(w,['file',0.9786,['release',['open',['refrigerator',0.11685,0.11658],0.12982],[
            'checkout',0.32934,['completely',0.24304,0.18965]]]])
        e.level_motion = _choose(w,['file',0.5677,['designated',0.40078,['storage',0.29237,['place',['refrigerator',
            0.10831,['checkout',0.09392,0.09136]],0.05247]]]])
        e.spread = _choose(w,['then',['release',0.48644,['completely',0.56042,0.57846]],['designated',0.71068,[
            'refrigerator',0.66657,['completely',0.65347,0.64569]]]])
        e.rise = _choose(w,['of',['completely',0.63509,0.53235],['checkout',0.6255,['on',['designated',0.28966,
            0.20615],['completely',0.01995,0.0953]]]])
        e.back = _choose(w,['storage',-3.31107,['designated',-1.02238,['basket',-0.16286,['against',-0.0035,['open',
            ['completely',-0.04288,-0.04158],-0.01204]]]]])
        e.released = _choose(w,['left',0,1])
        e.move = _choose(w,['storage',4.75317,['designated',3.70508,['to',['basket',0.84862,['completely',0.62077,
            0.66547]],['refrigerator',0.21389,0.16775]]]])
        e.cycle = _choose(w,['storage',25.3,['designated',19.88,['basket',8.16,['open',['against',5.45,[
            'refrigerator',4.82,4.37]],6.12]]]])
        e.relative = array(_choose(w,['box',['release',(0.30711,0.00365,0.90989),(0.4377,0.09078,0.88)],[
            'refrigerator',(0.36454,-0.20714,0.89446),['place',['designated',(0.57574,-0.11168,0.81702),['basket',
            (0.45714,-0.11477,0.76239),(0.46494,-0.1337,0.73253)]],(0.5192,-0.19236,0.58771)]]]))
        e.net = array(_choose(w,['storage',(-4.09068,1.91213,0.06894),['designated',(-0.58167,3.54079,0.15397),[
            'file',(-0.48005,0.34532,-0.08911),['refrigerator',(-0.0186,0.20612,0.0797),['basket',(0.19392,-0.80833,
            0.39663),['completely',(-0.14363,0.04146,0.54232),(0.1595,0.64441,0.39162)]]]]]]))
        e.sweep = array(_choose(w,['file',(-0.36366,0.36442,-0.04347),['designated',(-0.36756,-0.15046,0.05669),[
            'refrigerator',(0.03955,0.06553,-0.01907),['basket',(0.00422,-0.08185,0.05423),['completely',(-0.03266,
            0.01727,0.05218),['checkout',(0.04621,0.04136,0.05382),(0.00659,0.08966,0.05517)]]]]]]))
        e.base = array(_choose(w,['storage',(-3.31107,1.90313,2.86383),['designated',(-0.31768,2.97352,1.35284),[
            'checkout',(0.22135,0.14957,1.1334),['basket',(0.26813,-0.82711,0.20888),['against',(0.11923,-0.01973,
            -0.15851),['completely',(0.18804,0.05109,0.1902),(-0.00316,0.00269,0.17211)]]]]]]))
        e.exit = array(_choose(w,['file',(-0.13572,0.43998,0.78941,0.1902),['storage',(0.38534,0.03014,0.92386,
            2.86383),['of',['completely',(0.25236,-0.1235,1.13123,-0.15851),(0.3827,-0.14911,1.15585,0.20888)],[
            'release',['refrigerator',(0.39522,-0.07207,0.96895,0.17211),(0.51137,-0.10219,0.97696,1.35284)],
            (0.48908,-0.23066,1.11816,1.1334)]]]]))
        e.through = array(_choose(w,['storage',(-3.33774,1.92779,2.84213),['designated',(-0.36595,2.9821,1.11643),[
            'basket',(0.14408,-0.73177,0.05247),['completely',['against',(0.11771,-0.0195,-0.16467),(0.28438,
            0.17106,-0.31427)],['refrigerator',(-0.0479,0.00651,0.17532),(0.14298,0.11071,0.30738)]]]]]))
        e.relative_next = array(_choose(w,['counter',['designated',(0.60864,-1.13744,-0.12674,-1.29124),(0.45234,
            0.05451,-0.1857,-1.17539)],['basket',(0.01431,0.80767,-0.35422,-0.08197),['storage',(-0.09397,0.15979,
            0.02721,0.34953),['against',(0.30119,0.03806,-0.08509,0.24361),['refrigerator',(0.46526,0.50222,
            -0.07361,0.56041),(0.42564,0.7012,0.0007,0.51916)]]]]]))
        e.uncertainty = array(_choose(w,['storage',(0.93933,1.08737,0.16498),['designated',(0.39388,0.17167,
            0.01688),['to',['checkout',(0.06038,0.06228,0.02978),['completely',(0.09012,0.12611,0.04311),(0.14581,
            0.06006,0.0513)]],['refrigerator',(0.06502,0.11464,0.07867),(0.04243,0.05979,0.06943)]]]]))
        e.travel=array((0,0,0,0,0,0,0,0))
        e.support = array(_choose(w,['place it',['refrigerator',(0.39794,-0.06812,0.84448,-0.20021,0.15146,0.95821,
            0.00245,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00333,-0.00144,-0.00028,-0.00118,-1e-05,-0.00107,0.00013,-0.2838,
            0.13279,0.85688,0.73749),(0.27336,0.23196,0.98303,0.346,0.62711,0.68435,0.1435,0,0.7,0.7,-1,-1.5,-1,
            -1.5,-0.01232,-0.06313,-0.00048,0.00022,0.00067,-0.0173,0.00064,0.30581,-0.33461,0.1099,0.65022)],['of',
            ['completely',(0.24624,0.1804,1.16692,0.74071,-0.30905,0.46797,0.97279,0,0.7,0.7,-1,-1.5,-1,-1.5,
            0.01297,0.96611,0.0043,-0.06656,-0.03964,-0.07781,-0.03729,0.70525,-0.92654,-1.39992,0.26431),(0.262,
            0.1637,1.24619,0.80124,-0.56114,-0.01198,0.8323,0,0.7,0.7,-1,-1.5,-1,-1.5,-5e-05,0.82932,0.03698,
            -0.03948,-0.0101,-0.0391,-0.01944,-0.06128,-0.47336,-1.53056,0.71243)],['open',['completely',(0.34445,
            0.09664,0.89265,-0.11782,-0.05157,0.9868,0.32117,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.01228,0.19876,0.00103,
            -0.05321,-0.03709,-0.14819,-0.02225,-0.04915,-0.00298,-0.14362,0.85587),(0.28671,0.02016,1.01857,
            0.35101,0.26753,0.89021,1.4662,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.02134,1.43026,0.05519,-0.2622,-0.05172,
            -0.20974,-0.05292,0.3369,-0.48217,0.77755,0.74772)],(0.41241,0.15854,1.06957,0.29992,-0.79923,0.09279,
            0.9527,0,0.7,0.7,-1,-1.5,-1,-1.5,0.00166,0.87166,0.02308,-0.0743,-0.05147,-0.25565,-0.07151,-0.06335,
            -0.42668,-1.1274,0.1406)]]]))
        e.spin = orient(_choose(w,['box',['completely',(-0.68238,0.39074,2.20622,0.01389,0.17642,0.00179),(-0.48068,
            -0.12109,-3.07084,0.40692,0.30355,2.84245)],['release',['refrigerator',(0.01393,-0.06181,0.0015,
            -0.32777,-0.31955,0.64304),(0.07404,-0.17144,1.64397,0.31148,-0.19426,1.17966)],['place',['checkout',
            (0.11264,0.07931,1.08487,0.62946,-1.32592,0.88101),(0.00011,-0.08605,0.11536,0.32178,-0.84945,0.24112)],
            (-0.06983,-0.45585,-0.35679,1.0847,-1.29444,0.3497)]]]))
        e.destination = colors(_choose(w,['release',['on',['designated',(-32,16,81,28.293,0.086,0,0,0,0,0,0,0,0,0,0,
            0,0,0,0,0),(-64,-32,135,32,0.534,-80,-32,0,32,0.379,0,0,0,0,0,0,0,0,0,0)],(-16,-16,216,26.715,0.317,32,
            144,81,32,0.098,32,0,216,27.84,0.094,0,0,0,0,0)],['completely',['file',(0,-32,216,27.84,0.876,16,16,243,
            26.715,0.675,0,-16,81,25.92,0.284,-32,0,270,27.84,0.125),(-32,0,27,27.84,0.726,16,0,27,25.92,0.367,-64,
            -32,81,32,0.29,-16,-16,270,26.715,0.257)],['checkout',(32,48,81,30.923,0.84,0,-48,54,29.76,0.501,80,48,
            81,32,0.475,32,0,81,27.84,0.402),(16,-16,135,26.715,0.299,-16,32,54,28.293,0.279,0,64,189,31.68,0.147,
            80,64,81,32,0.124)]]]))
        e.tint = colors(_choose(w,['place it',['refrigerator',(-16,-16,0,26.715,0.193,64,144,81,32,0.162,48,96,54,
            32,0.086,0,0,0,0,0),(-64,-48,135,32,0.523,48,32,189,30.923,0.547,-64,0,135,31.68,0.105,0,0,0,0,0)],[
            'then',['completely',(-48,48,27,32,0.943,-32,0,54,27.84,0.662,0,0,0,0,0,0,0,0,0,0),(-64,32,0,32,1,-32,0,
            54,27.84,0.813,-32,0,216,27.84,0.744,-16,48,0,30.072,0.363)],['completely',(-112,-32,135,32,1,-64,-32,
            81,32,1,-96,-64,27,32,0.568,-32,0,162,27.84,0.321),['designated',(208,-16,54,32,1,160,-16,54,32,1,-48,0,
            27,29.76,0.633,112,0,27,32,0.464),(0,-64,162,31.68,1,128,0,81,32,1,64,0,135,31.68,0.832,176,0,54,32,
            0.437)]]]]))
        e.active = hands(_choose(w,['storage',3,['file',1,2]]))
        e.hand = orient(_choose(w,['box',['release',(0.05113,0.11866,0.34935,0.32232,0.0846,-0.17946),(0.02636,
            0.14906,-0.21745,0.51851,1.24429,-0.36446)],['release',['designated',(0.124,1.44249,0.00391,-0.01198,
            0.25514,-0.06594),(0.28276,1.62356,0.07215,0.34407,0.20677,-0.19315)],['basket',(0.03663,1.6058,
            -0.14311,-1.37497,0.39155,0.55384),['completely',(0.08422,1.83048,-0.08309,-1.50933,0.68415,0.49521),
            (0.08792,1.75618,-0.27273,-1.27561,0.8092,0.49346)]]]]))
        e.pose = array(_choose(w,['box',['completely',(-0.1638,0.09919,0.0289,-0.52564,0.44335,-0.07793,0.31101,
            -0.53598,0.1042,-0.02847,-0.02589,-0.39607,0.01131,1.26348,0.46493,0.12338,0.33019),(-0.031,0.00499,
            -0.00176,-0.08276,0.47715,0.03486,-0.14522,-0.48506,0.00274,0.29841,-0.04878,-0.54047,0.13048,0.0299,
            0.92184,-0.06278,0.00185)],['refrigerator',(0.01479,-0.0389,0.00499,0.22991,0.28231,0.05329,1.10798,
            0.15789,0.26594,-0.04501,-0.31215,-0.38909,-0.1842,0.30866,0.73191,0.1736,-0.00785),['designated',
            (0.24402,-0.07846,0.06896,0.0951,0.40498,-0.27111,0.85292,-0.05715,0.08705,-0.12301,-0.98718,-0.64541,
            0.20918,1.04577,0.75375,-0.04433,-0.12919),['completely',(0.18898,-0.0267,0.07115,-0.39006,0.3974,
            -0.35641,1.32875,-0.14286,0.17823,-0.34833,-1.04967,-0.65535,0.43753,1.02544,-0.71798,0.21076,0.14974),[
            'checkout',(0.35016,-0.10505,0.05199,0.0435,0.3548,-0.29436,1.1497,0.30044,0.22601,-0.39023,-0.83624,
            -0.60724,0.33058,1.03949,-0.46746,0.33105,0.39195),(0.26039,-0.06542,0.03274,-0.13718,0.36707,-0.25839,
            1.22702,0.09196,0.19546,-0.38546,-0.72278,-0.56673,0.30045,0.63258,-0.6659,0.20226,0.25558)]]]]]))
        e.grasp = array(_choose(w,['box',['completely',(0.0047,0.54888,0.68709,-0.8945,-1.44538,-0.60346,-1.4425,
            -4e-05,-0.0053,-0.00079,-0.00014,-2e-05,-0.00014,-2e-05),(0.00327,0.70085,0.69992,-0.9968,-1.50141,
            -0.98086,-1.52,0.00287,-0.72832,-0.70025,0.99924,1.50056,0.98693,1.51025)],['refrigerator',(0.00016,
            0.00549,0.00083,-0.0019,-0.0003,-0.00208,-0.00032,0.0032,-0.70129,-0.69999,0.99798,1.49205,0.99804,
            1.49206),['designated',(0.00012,0.00567,0.00085,-0.00048,-0.00011,-0.00069,-0.00011,-0.03063,0.33308,
            -0.69903,0.53262,1.29148,0.45271,1.29304),['basket',(3e-05,0.00557,0.00081,6e-05,-2e-05,3e-05,-1e-05,
            0.00091,0.08791,-0.66712,0.68506,1.46771,0.12461,1.46903),['completely',(0.00025,0.00557,0.00084,
            -0.00032,-7e-05,-0.00026,-7e-05,0.01853,0.0244,-0.68754,0.65684,1.42783,0.62739,1.43474),(0.00024,
            0.00552,0.00082,9e-05,1e-05,8e-05,1e-05,0.0233,0.09072,-0.69204,0.65757,1.34572,0.63515,1.33802)]]]]]))
        e.take = _contrast(_choose(w,['of',['completely',(
            'JHB1DNGQC0CMMHB1DNEQC0CLHHB1DNIQC0CLKUCNCMFIB1DMIUCNCLMUCNCLOHB1CMDIB1CMGUCNCLKPC1DLOUCNCL'
            'CQB1CLMPC1CLOPB1CLBIB2CLSP82FKQUBNCLEUCNCLUP92EKRR63IIQPA1DKQGB2DLAQC2CKSUBMCLPR92EJCUCMCK'
            '9IB2CLWPA2CKSGB3DLUUCMBKKRD2DJTR55JGNRC2CJAUCLCK8RC3CKUGC3DKYOC3BK7J94EKWUEKDKKWCLCJIWDLCJ'
            'MWCLCJOWCLCJ8UCLBJYSIHIGGWDLCJ6QC4BJQWCKCJWGC4CJWNB4CJ6M5CKAYUHIHHEWCKCIaRIHHH6UCKBJISD4DI'
            'SWCKBIUNB4CIGSD4DHFGB5DJaOF5EIIOC4DHCWDKCI4QC5CI3NJBJBcOJBJCBSD4DHcKJCJB'),(
            'JPC0DKLPC0DKHPC0DKNOC0DKFPC1DKPOC1DKROC1DKKUCMDKIUCMDKDPD1DJMUCMDKLNC2DKGUCMDJNQC2DJOUCMDJ'
            'EUCMDJKJC3DJJNC3DJTOB3CJMJB4EJBPE4DIQUBKDICUCKDIHND6DKJRC3DHPQC4DIIJB4DIWL77HGHRB4CGCME6EI'
            'IWCJDHVO96DHOJC5DI9PC5CHTLB6DIGWCJDHYKC6DHKWCJDHRQC6CIENE9DJ9LF7FHAVDJDHSUBJCH7LD7DIEWCIDG'
            'QKD9DJLLBHDI3N88GF2P7AHDELC8DJFRB6CH5MA7EHGKC8DILRD6CGMWBIDGANE9EITQD7CI5KA7EGCWDIDG2R7BHE'
            'PMBCDJaKE7DHDRB8CH8NF9EHXN8AHEaPHBGF7PD7DGZSHEGFOWBIDGaMGAGERMBBDJBKE9EH')],['and',['out',['completely'
            ,('OPOBNCOJODNBKQ2JLJOLODNCJO2ILHOHNAMDONNCMCMSAMDNORKJKJIM2IKGNFJ5HJHK3HJGGM4IIHHO5IIHFI4GIG'
            'KS6IHIMQ9JFJFK5HHGIQ6HGGEG5FIGLI5CICMDH7FGHGE8IGCE7FHFLG78HFIIE8IGDK8HFGPFI9GEU87EHEVB7FHE'
            'EM8HEGU67FGELBH9FFLO7FFET47EGEOTEHDGBC8EGEGEDAHFQIHCGCCI8FFFODG9FEQKHEFCYHEFHEVD8EGDZNGCGD'
            'KKA8EGYLHDGDK9G9FEQREGEFS28EGDZPGCGDYJFDGDS68EGD9A9EFEECEAGFJF8CGDaRFCGDKM8DFDFO9FDEMMHCEC'
            'CG8DFDAH9EEEJ7FAFEXDCFFEbEBGDFNBFAEEaCBGDFW9AFEEcGBGDFQPFCFEXFDEGDZABGCF'),(
            'FK0COBNNLKLIFM1CNBFI1DNEPMKKJIHO7LELJPAMCLNPLFLEPKLFLEFG3ALELOGLEKNIE4BJFP8JEJGE4AKDRNBKBJ'
            'RPB4CJUIB4BJTNBKCJDP7IGHLIG4DIPHE4DJTPB4CJDN76GHRII7IFVNBJCJWIA5DIJGJ8HFVPB5CIQWC5CIPPE5DI'
            'XNBJCIBP7HFHOWC5CISWB6CIHM5FHDVGAIDINLJEHEMUHHGGDIAHDIXPB6CICU6AHDKVIEIDYIA6DHUB87GGUWB6CI'
            'LGI8FFZNBICHTD79HEJEIAHCET88GFXGAIDHLQFIFGQFD6EHTGBHCIOUDICHJIG7EGBIBICHDR6BHCGC79HEQUCICH'
            'ZPB7CHSUBHCHHGA8HFGTA7EGLEIBGCNGG7EFWWB7CHWB97EG5GCHDHHK6BGBEW8GGFUUBHDH')],['refrigerator',(
            'VN0EMCVP0EMCVL0EMCVJ1FMCVR1DMCVH1FMDVT2DLCVF2FLDVD3FKDVV3EKDYPLFJEYNLFJEYRLEJDYLLFJEYTLEJD'
            'VB4FJDATBLDJYJKFIEVX4EJDOLGKFHYVKEJDBV6IHGMMGKFHPJHJFHBX5EJCMOGKFH8UGJFIONGJFHNJGKEHQLGJEH'
            'KPGJFHV95EIDRJGJEHYHKFHDKMFJFH8SFJEICT9JEHLKFJFG7WJFIERHGJEHHMGJEGIJGJEHPHGJEGIOGJEHaMIGGF'
            'IQGJFGGKGJEGNHGJEGFMGJEGKRGJFGYXJEIDVZ5DICMQFJFG7YJDICJHFJEHARDJCHLIFJEGQNGJEGaKIGGFBZ6AIE'
            'aOIGGFISGIFGGOGIFGOPFJEGHHGJEGGQGIFFaIIGGFRFGIEGYFJFGDSLFJCHGSHIFFTHFIBH'),(
            'OY9ODNMXAODNIXCNDNKXBNCMGXCNDMQY8MFLEXCNDMCXDNCLAXELDKMZALDJKZCLDKSY7JGI8XDKDJIZBKEJGZCJDJ'
            'STB5FIOW9JEIQTD5FHNT95FG6XEIEIUSB6FH8TD5DHVXIGGFRa6FID6TF6EHATC5DHEZCIEHBZEIDHLT96EGNM96FG'
            '9ZEIDHRc6AHCPLC6EHJUB6DH4SF7FGVZHFGECTD6EGXWFGFHPa8GGFQWAGFGHUD6EGETE7DH7ZFHEGLMA7FGNKB7EG'
            'SVB8EHRLC7FGUUD7EG6RF7EFFLE8EG5ZFGFFRe7BGD4XDGFGJMC7DGHMD7DGWUFBFGLKB9EGXYFGEFaTGBHD4QG9FE'
            'JSB8EGDLC8EG4UE8EFVQB8EFMV8BEFWSC8FGNR99GDPc8AFD2RE8FFVbGBFCGSE8EFULF9FE')]],(
            'FND0ANHNE0CMJNG0ELLOE0CMNOC0BMPN91ELDN91CMLGB1CLBP1ALCOGC1CLBN27KFGRMFLDBL2ALBBJ2BLBCR2CLB'
            'QGB1CKIQHMFKJGB1CKMSE1CKKSC2BKMLDMCKRN92DKSGD2CKBH3BLCAR3BKCEFC3CKOTG3FIEPC3BKBT3BKBISE2CJ'
            'UGC3CKGFB3DKRTB3CJCF94EJTTB4CJKQDLCIOL9KFHPQ8KFHMQGKFHBV4BJCGPK9IFSQDKCIQL5EJEFYCKBJTNB4CI'
            '9P5BIDKLGJFHFTJEIDWGB5CIHYDJDII9BJEIG9CJDIGVC5CIN9DJCIZPJCICK9CJDIUQDJCIIUC4CHZNJAHEOJAKDG'
            '9N5BIDZKJBICDYAIDHP9DIDIBX6EIDE9AIEHVS96EHZRIDHDEVE6DIMYEIDHPYBIDHYGE6EH')]]),20)
        e.take_quality = _choose(w,['box',['release',0.40044,0.52365],['on',['counter',['designated',0.59089,
            0.57018],0.62194],['completely',0.74421,0.70341]]])
        e.take_offset = _choose(w,['table',['release',-0.01494,-0.08576],['out',['completely',['file',0.19365,
            0.10238],-0.03566],['refrigerator',0.38971,0.31459]]])
        e.give = _contrast(_choose(w,['out',['file',(
            'W00GMEY02FKEX34GJFR08KHJO04DJGI09IGKK08IHIV47HGHM16BIFV25FHEc0JEIDU06GFGJ26DGGX56FGFH98AIE'
            'Z46FFES28EFHO37AGFT4AHDGJ889FFE8DFEHZ27FEFLADHEGc2GEGDa7AGCGc5FDHCe0HCGDG2BFFFG7CGCGQ29EFF'
            'F09BFGL8DGEFK68AEFN9EGEFC7AAFFR5CFFFT6DGEFA8AAEFE69BFEN7DFEFc7CFCGM3CFCGP7DFDFI5CGCFP5DGCE'
            'e2FEFDK4BGCEX23GIFa0FFEEXCCFBFM5AADFQ09KGJS07JFIe6EEFDe4EEFDY7AFDFZCCFCFH0AGHJR7CFDFE49CEA'
            'V6AEDEB0FBEBe8BFDEG49AECbCCFCEXAAAEDVBABEDO18IEHdCBECEB3CECEM07CIFJFCBEE'),['completely',(
            'DJCOBOBJCOCOGP08NEGN18ME9JDNCNFR19MEFJ9MFMHL28LF7JDMCMFT3AKEIN46IG5JDKDKEP49IDJK49IF3JDJCJ'
            'HJ5FIHHR5AJFFL5CIDFV7DIGDU59HE1JCICIJI6AHGDS6AHEEN6AGCKG78GFHVCEHHCW6AGEIP79HEOOC8FILE79GF'
            'JTFDGHGXAEIFHTADIFKRFCGH8dC7CGNC98GFMQDAGHLC89FE6dC7CGAeC7CGMGA8FFNMGCFGOA99GFLOGDFFLJ9AGF'
            'ORCBGHEX8DGFQND9EG7LEGDFCeC8DGLTBBEHNE9AFFFZAEHDJVCCFHMA99FECY8CFE4dC8CF5LEGDFEeC9DGPCB9FE'
            '3LCGCF9LDGCFAcA9DFOKFEFDQPDAEGGeB9EFDKBMBLBKCMCLKMA9EFNTCCFG2dC8CFBU8AFD'),(
            'IJ0ANEIL0BMDJH09MEIN0CMCJF19LEIP1DMDKJ1ALDKM1BLCKO2DLCKD39KEHH2AKEJR4HJGLF49JFLH49IFOTCKDJ'
            'QSEKDJID4AJDMSAKDJKB49IELQ6HHGKT7IGHSSFJEIHF4AIDORCKDIHR5EHEMUBJDIQUEJDITQGHGGGL5AHDMA69GF'
            'IT7GGFUSFHFHVPHGHEMC79GFK96AGEGJ6AGESUEHEHOVDIDHVNHFGEIB6BGDRQEHEGGN6BGDM879GETOGFGEVLHDGE'
            'GP7CGDVJHBGDUFGAGDKV9GEFPC99EFN689EFUDGBGDWHGBGDK78BFDUHGAFDKK1ALDNE99FEXNFFFEWREFEFMK99DE'
            'O99AFEMWCGDFTMFEFDI98BFDQWDGDFRCC9EFTBFAFETJFAFDRAB9EFXLFDFEP6A9EEXJFCFE')]],['table',['release',(
            'JECOCMHECOCMLECODMNECODMPECNCMFDCNCMDDDNCMRDCNCLTDCMCLBEEMELPCCMCKNCBLDKFFDMDKLCCLDKHCCLCK'
            'MRC4CL9EELDKVECLCKJCCLDKKRB4DLIRC5CLRFCLCJDFDLEJORC4DLGRD4DKQRC5CK7EDKCJXECKCJERD5DKTFCKCJ'
            'VCCKCJSRB5CKBCDJDJCRC5DKZEBJCI5EEJDIHGDKCHJGDKDHXCCJCIBGGIGGURC6DJLGCJDHARD6DJKTB6DINGCJDH'
            '9GFIFG9CEIDIWRC6CIbEBICH3EEIDHMTB7CI7GEIEHPGCJCHOTD7DIZCCICHITC7CIETD7DIGTD7DI8SD7DIFHDIDG'
            'BIGHFGYRC7CIDHEHFGQTC7DI5GFHEGVGBIDGCTC7DH6SD7DHdDBHCH7CDHCHXGBIDGbCCHCH'),(
            'EHHOFMCIJNHLGHDOCM9MNHLFIHBNDMAJLJKH8OMHLFCGILHKKHBNDM8KMGLFAHILHKBLLIJGEFILGJ8IKIKH8QLHKF'
            'MHBMDL7MLHKFAOKHJFOGELDKGFFLEJ7SKHJF6QJHJG6OJIIGEJFLDI6KJGJEQGFKFJAFHIHI5MIHHGIFCKDIMFDKDI'
            '8GHIGHKFCKEI6UIGIF5SHHHGSGFIFHLM5DIEQEFIGH4OGIFHLO5BIEPCFIFGUGFIFHEDIGHEOEFIGGSEFIFHIU6BGG'
            'HJBJDGCEHGHFJR6BHERCFHGG4QEHFGUDFHFGHW78GFOIAHFGKJ9HFFGDGHFFNCEIEG4UGGGFSIGFHF6IHFGELQ7BHD'
            'VBFGFF2QEHDHDLFHDGTBFHFF5WHDGFJP7AGCKU9CHGFBHFGER9FGFFPMFFHFMJ8FGFLCBHDG')],['refrigerator',(
            'MN5OHMKL4NJLOO5NIKKN4MIKML5NHLIL7NHKOM7NGKJJ6LIJPQ4KHIMP5KJHRR6LGJQN7LGJHJ7LIJCMKFJIFE6JIG'
            'HH6HKHGTI6IIRP7KGIIN7JGIEC6JGHHF8IKGDOKDIHLJ7JGHPS7JGHTS6IHHRT5HHGGVI7IHGLCKFIKP6IHGFG6HIH'
            'TU5FIETQ9JHHIVG6HHBUF5GHBKJCIGETB5GINR7HHHCC8JFHDE8JFGDVB5GHJH8HHHQLAJFIAOEGIIAMGFJHGXH8IF'
            'EMIFGISNAJFH9IH8IGHDAIHGDA9IFH8NDHHHFI9GGIBA9IFGBWF6GHDXD6GHUMCJEGVT7GGGDKHEHGGRH8GGSW6DID'
            'CQHEGHSLAIFHBIH9HGFOHEGGIXF8HG8GGAHG9KGDHG6ODHEIVV8HFFOK9GFHVR8HFGBYE7GG'),(
            'NK20KMLM10KLJN21KLPJ21KLQH32KKIP31JKLK31JLNI32JJSG43JK8G0CMDGQ43JJNM42IJ7I1CMD8E1DMDKP33JI'
            '8K1DMC8M1DMC8C1CLC9I2DLETE54JINRHMGJFS54HI7O2CLCMO54II8A2CLDLSILGJIR46IG8Q3DLD883CKD9U39KE'
            'PPIKGIVD65HH6G3CKDJL74HH6K3DKD6E3CKD8S4CKD9W4AJEKUIJGH9O5GIG6M4DJDDT56GG7V4BJD6C4CJCHN75GG'
            '864CJDPL76HGEQ75FH7X5BJDKHIIGGQF78HH6Q5DJDIJHHGG6A5CID9Y5BIEIVGHHIBT67FGGKFHHHRJ86GHROHIFH'
            'VF86GHWB77HHEJHIFG7Z5CICXD77GGGIGHGH6S6CIDCR87FHPRFJEHDLGIFHMFHIFF845CID')]]]),20)
        e.give_quality = _choose(w,['file',0.29731,['open',['refrigerator',0.44455,['completely',0.46577,0.47902]],[
            'table',['release',0.51874,0.51548],0.53408]]])
        e.give_offset = _choose(w,['refrigerator',0.43024,['file',0.32136,['basket',0.03042,['designated',-0.07046,[
            'checkout',-0.02162,['completely',-0.04077,-0.04767]]]]]])
        d.effects.append(e)
    if d.ng>2:
        e=SimpleNamespace()
        e.level_fraction = _choose(w,['completely',0.58857,['checkout',0.32116,['basket',0.19461,0.09673]]])
        e.level_motion = _choose(w,['completely',0.45823,['checkout',0.11483,['refrigerator',0.04411,0.04448]]])
        e.spread = _choose(w,['checkout',0.8317,['then',['basket',0.56666,0.56699],0.5931]])
        e.rise = _choose(w,['completely',0.32234,['checkout',0.63078,['refrigerator',0.55283,0.4804]]])
        e.back = _choose(w,['refrigerator',-0.6935,['then',['basket',-0.11862,-0.10933],-0.04717]])
        e.released = _choose(w,['completely',0,1])
        e.move = _choose(w,['to',['basket',0.55697,['completely',0.65232,0.70534]],1.41888])
        e.cycle = _choose(w,['to',['completely',4.32,['basket',6.66,6.88]],13.09])
        e.relative = array(_choose(w,['basket',(0.45212,-0.09322,0.80597),['to',['checkout',(0.5758,-0.17628,
            0.73983),(0.54953,-0.20937,0.64356)],(0.53633,-0.07911,0.65472)]]))
        e.net = array(_choose(w,['open',['completely',(-0.6051,-0.22462,0.36334),(-0.4658,-1.33081,0.39576)],[
            'checkout',(-0.04097,0.69516,0.35662),(0.055,-0.53453,0.32694)]]))
        e.sweep = array(_choose(w,['completely',(-0.3762,-0.13741,0.05726),['checkout',(-0.04635,0.05522,0.04521),[
            'refrigerator',(-0.03409,-0.01936,0.05342),(0.01167,-0.02096,0.04775)]]]))
        e.base = array(_choose(w,['refrigerator',(-0.33239,-0.9915,-0.46054),['checkout',(0.17062,0.2044,1.24678),[
            'completely',(-0.01303,-0.02662,-0.90691),(0.1238,-0.55106,0.09719)]]]))
        e.exit = array(_choose(w,['place',['basket',(0.35966,-0.1086,1.13984,0.09719),['refrigerator',(0.5746,
            -0.19408,1.05763,-0.46054),(0.45023,-0.24647,1.09686,1.24678)]],(0.29131,-0.28056,1.0169,-0.90691)]))
        e.through = array(_choose(w,['refrigerator',(-0.28922,-1.00571,-0.48105),['place',['checkout',(0.11913,
            0.16651,0.6579),(0.16662,-0.59309,-0.0401)],(0.00219,-0.03261,-0.88572)]]))
        e.relative_next = array(_choose(w,['completely',(0.64519,-0.79085,-0.14177,-0.47072),['checkout',(-0.58717,
            -0.39848,-0.38026,-1.08053),['basket',(0.04295,0.48253,-0.33715,0.03809),(0.12048,-0.00118,-0.31237,
            0.03659)]]]))
        e.uncertainty = array(_choose(w,['basket',(0.06746,0.05383,0.06653),['to',['completely',(0.07304,0.1168,
            0.05318),(0.09796,0.11934,0.03992)],(0.18395,0.10726,0.02878)]]))
        e.travel=array((0,0,0,0,0,0,0,0))
        e.support = array(_choose(w,['cart',['checkout',(0.39929,0.18242,1.18234,0.51529,-0.79758,0.03692,0.95636,0,
            0.7,0.7,-1,-1.5,-1,-1.5,0.00301,0.84638,0.01975,-0.20235,-0.06478,-0.29181,-0.07583,0.14562,-0.36373,
            -1.02131,0.21315),(0.25037,0.12417,1.21341,0.8134,-0.39703,0.37221,0.96953,0,0.7,0.7,-1,-1.5,-1,-1.5,
            0.00401,0.8824,0.03026,-0.05188,-0.0289,-0.06663,-0.03958,-0.39875,-1.22368,-0.53176,0.71909)],[
            'completely',(0.48394,0.22103,0.67222,-0.22398,0.03733,0.95255,1.12101,0,0.7,0.7,-1,-1.5,-1,-1.5,
            -0.00161,1.11027,0.0171,-0.08569,-0.04308,-0.10779,-0.04924,0.01802,-0.02857,-0.05077,0.66895),(0.33524,
            0.13387,0.99776,0.30073,-0.00147,0.93457,1.48,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.00048,0.76969,0.04069,
            -0.90148,-0.06359,-0.93347,-0.06147,0.41764,-0.67675,-0.19728,0.60946)]]))
        e.spin = orient(_choose(w,['cart',['basket',(0.03203,-0.07296,0.04502,-0.15409,-0.78424,0.04512),(0.26132,
            -0.10126,1.04712,0.67252,-0.81164,1.03892)],['refrigerator',(-0.15007,0.16648,-0.3797,-0.90383,-0.55547,
            -0.79925),(-0.03363,-0.02739,-1.45128,-0.51584,-0.35456,-1.13353)]]))
        e.destination = colors(_choose(w,['completely',(-64,-32,108,32,1,-96,-64,54,32,0.759,-64,16,81,31.916,0.446,
            -48,-80,54,32,0.242),['checkout',(32,32,81,29.431,0.425,64,64,135,32,0.278,80,16,81,32,0.288,-16,48,54,
            30.072,0.272),['refrigerator',(16,-16,27,26.715,0.237,-32,0,0,27.84,0.143,0,0,0,0,0,0,0,0,0,0),(-16,32,
            54,28.293,0.374,-16,-16,54,26.715,0.125,16,-16,189,26.715,0.129,0,0,0,0,0)]]]))
        e.tint = colors(_choose(w,['from',['refrigerator',(96,80,81,32,1,144,64,81,32,1,80,128,108,32,1,48,96,162,
            32,0.784),(0,-64,162,31.68,1,112,0,81,32,1,64,0,135,31.68,1,160,0,54,32,1)],['basket',(-32,32,216,
            29.431,0.612,-32,32,27,29.431,0.602,-16,-16,243,26.715,0.587,32,0,243,27.84,0.102),(-48,-16,0,30.072,1,
            -64,-64,27,32,0.75,0,-32,27,27.84,0.682,-32,32,0,29.431,0.376)]]))
        e.active=hands(2)
        e.hand = orient(_choose(w,['place',['checkout',(-0.12485,1.99558,-0.3255,-1.52237,0.55533,0.12863),[
            'refrigerator',(0.43646,1.61984,-0.02518,-0.51314,0.31073,0.17843),(0.09288,1.60609,-0.25625,-0.31226,
            0.28255,0.52112)]],(-0.19733,0.9434,0.24906,0.04674,0.22557,-0.43027)]))
        e.pose = array(_choose(w,['checkout',(0.3574,-0.09128,0.06661,0.04736,0.46464,-0.33747,1.08227,0.16232,
            0.2434,-0.52974,-1.07904,-0.80153,0.42288,1.12107,-0.45612,0.29977,0.05914),['completely',(0.17952,
            0.00841,0.05953,-0.00949,0.27688,-0.24722,0.7913,-0.48978,-0.13548,-0.06164,-0.85356,-0.50821,-0.01652,
            0.90259,0.46426,-0.13807,-0.32733),['basket',(0.10357,-0.03294,0.04282,-0.09438,0.36438,-0.27358,
            1.20577,-0.00665,0.12538,-0.4066,-0.69888,-0.52666,0.12452,0.69103,0.22631,-0.03109,0.37148),(0.1418,
            -0.03657,0.06911,-0.27963,0.35848,-0.32527,1.233,-0.01126,0.15461,-0.01563,-0.94817,-0.49735,0.24003,
            0.73431,0.04533,0.02696,-0.151)]]]))
        e.grasp = array(_choose(w,['then',['completely',(-0.0003,0.00397,0.00059,-0.0019,-0.00023,-0.00031,-5e-05,
            -0.0242,0.15524,-0.69401,0.56474,1.43233,0.51394,1.43025),(0.00019,0.00556,0.00083,8e-05,1e-05,8e-05,
            1e-05,-0.00501,0.15456,-0.68307,0.85077,1.42281,0.57425,1.42131)],['checkout',(0.00034,0.00503,0.00075,
            0.00027,4e-05,0.00024,4e-05,0.00816,-0.05679,-0.6771,0.72136,1.16626,0.6704,1.03992),(0.00022,0.00522,
            0.0008,-0.00153,-0.00027,-0.0017,-0.00029,0.00146,0.06572,-0.65702,0.28407,1.14623,0.21732,1.15215)]]))
        e.take = _contrast(_choose(w,['basket',(
            'IP07NFIN16MHHR17MFUOBNBMHT17LFGV28LESOBMCMJL66LHWNCMCLUT2ALBOUMDKDJR37JFORMAKFNOL7JHGX2AKC'
            'VR46JFLJH8MFKNB4KILLG6KHRYC2BKTXC2BKGZ3CKBOWK9JFTM8KEJGP57IGQQKBJFPI7EMEMVKAKCIV47IFJT46HF'
            'UV4DJBFT57HGLHHBLERWF4DJXRD4DJPYE4CJKP95HHVYC4CJNMI6IGQSKCIDYNCKCJPG7FKFMQJ7HGMXJ7HFQK6BKD'
            'YUJGIFGb5DICQOFGHJMTKAHDJJ98JGQbCJCIRM7HHHZSJBIDNIFCLEIX5AHEcR5EICSbCJCIRI5DIDFR67FGWT5CIF'
            'WV9IEHObDJDIPE8FJFNKG9JEbP6GHFcT6BICPMCBLEEV68GFUbCJCHWP8CEJEX69HDQUJCHD'),['checkout',(
            'FJD0AMHJF0DMJJE0CLLJC0CMKPC0ALDJB1BMFONCMAIPB1BLMPF1CLNJB1CLGMKLIIOQH2FKQQB1BLPJB1CLBO2DKB'
            'QNCNBKAM2CLBIMEMDKSQA2BKBQ2DKCLMGMFIRJC2CKFTB3BKBJ64FJOM7LGHBS3CKCSMFLDJGQF3DJEHE3BJ9O3DJC'
            'JBB4BKPBD4BKBU4BJCL84CJCEQKEIDXPKEJCN9KCJCWRKDJBTJD4CJMTGKEIMRG4EH9Q4DICH9KBJC9K4CJCJWD4BJ'
            'VTKDICHVKAIDUPA4CIGHG5FHDUA5CJYNKEIDMEBKBIYLKDICEMJFIDCH95DILA59IEBW4CIBH7JDICQH85FHUVIGHF'
            'L65CICVJF5DIQU67GGE95BIDN7JDIC8I5BIDOH78GHHTF5EHURG6EHLWF5EHRA77GG9S5CHC'),['refrigerator',(
            'KOB0BMOH0BMBMO52GKPK1BMADJNAMCOM17LERMNDLCINI2GKDHMCLCRKMBLCROMFLDDLM9LDOSKJKHKK5KIJQQLGLF'
            'NF2ELDLUEMDLRIM9KELQ82EKJI3FKGJUBMCLHU8LFKLHI5HKNUHKGJEFKGKFFT7KGJBO3FKECQ5HJGDS6IIHAK3CKC'
            'JQA3CJAM4EKDENK7IEOO65GHKDFKEKGMH4EILM4AJGGEFKFJAI4AJDFKJ6GGQGH7HHQSIGIFFHKDIDKFH9GJMD8IGI'
            'NQC5DIIDEIDIIG5CIDBG78HFJWCJCHHR95DHJS87FHMJHEHGEPI9HEILHBIEHPA5CGLWDIDHPUGGFFAQ7FFETLIDGD'
            'FV9HEGBE89FFSQHEGDHWAHDFIbC8CHGbC8CH9O7EFDKbC8CHEbC8CHGCDDCIBS8FEETNHDFD'),(
            'LNOKMIKPOJNHNMMMKKIRMKLIPLHNGMHTMJLHKRMJKIMPNGLEQP43IJJTLJJJOQ62FLNKKJIKRKCLCMGVMGKFIPLIJH'
            'SN38LFLLLHJHNS2ALEMU47JGPJGIFLIVKDJGJNJIIFFTJIHGTL7HHJEWJGIFGXJAHGQTHIGG5N5DIC5P5DICKW97GI'
            'WKEGHI6R5DICTJCHDKGRIHFF5L5CID6T5DHCQN6CHGXIFEGIRIEFCJ6V6DHC4R6EHDSRGHFFIXG8EI6J6AHENIGDFI'
            'EYIDHD4T6EGDGZHCGG6X6EGCIaGEFH3O6EGDVMCGGHPVGHEF3M6EGDHcGFFF4V6EGD6H7AGE7N6DGCVIDEEI7P6DGC'
            'OOGDHE4J7BGEKYECIF6Z7EGD4X7EGD2Q7EFD7L7BGDFbGEFG6F7AGDFdFFFFPHGDEGCYGGFE')]]]),20)
        e.take_quality = _choose(w,['to',['checkout',0.65906,['basket',0.61677,0.6219]],0.57576])
        e.take_offset = _choose(w,['from',['refrigerator',0.56098,0.35995],['completely',-0.13987,0.13025]])
        e.give = _contrast(_choose(w,['refrigerator',(
            'KJC0CMIJC0CMGJC0CMMJC0CMEJC1CMOJC1CMCJC1CLQIC1CLAJC2CLMED2CLKED2DLSIC2CKIEC3DKOED2CK8JC3CK'
            'QEC3CKUIC3CJGEC3DJQKD3DJSEC4CJEEC4CK6JC4CJWIC4CJSKC4CIUFC5CI4JC5CICEB5DJ8EC5CIUKC5CI6EC5CI'
            'YIC5CIAEC6DIWEC6CIWKC5CH2JC6CHOHB6DI4EC6CHMHB7DIYEC7CH0JC7CHRGC7DHYKD7DGaID7DG2ED7DGWGC8DH'
            'KHB8DHUDC7DGKLC6DFEGCGDGILC6DFGLC7DFELC7CFaEC8DGMLD7DFAGCFDH7GCHDGCGBGDGCLC7CFYGC8DGIIC0CM'
            '5GCHDFALB7DFGIC1CLOLD7DEEIC1CLaKF9EF0EB8DF8LB7DF3GDGDFCIC2CLGGBFEFcFC9DF'),['checkout',(
            'IKOMLJHMNOJKJIOLLJFNLNJKLHMLJIEPLLIKMFKKIKEE36KGKKKKHICG46JHHOJKHIFC37JG4I2CKDJMJKHH3K3CLC'
            'CRJJHHOFIKHH3G3BKCBI66IIJOIJGJ4E3BKD4M3DKDGQJIHHNHIJHG4O4CJE4C3BJDGKIIGIKFJFHJ2E4BJCLMGJGI'
            '2M4CJD2I4CJCODIFJHGA58IHERIHHGEG68JF2O4CJDCPGIHHDI9BLGEK7BJIBTHIGG4A4BJD9K69HHDTHHHH4Q5CJE'
            '2C4CICNLFHHI2Q5CJD3S5CIDNO68GHKR67GGMDHDIHCKADKHMQ77GGOBIDIGMJHHGFIQGHGH2A5CICDM9CJH8M6AGH'
            'FI7AIH385CICPN78HHHIGEHIJT78GGPJFGIGQEHIFFI889IG1K6CIC3U6CIDQ9HEHG1G6BHD'),['completely',(
            'OLOGNHNNOGNGOJOFNFLQOGMGMLNGMHLONGMGLSOFMFNPNGMGPHMGLGKUMGKGNRLFKFPFLEKFKWLEKFMULEKFJSLFJF'
            'PNKGJGQJKFJFRFJGJGNHKDJFMJKDJGQDJFJFJYKEIFIUIGGGRHIGHGJQJEHESDIFIFIWIEHFMWIDHFIaIFHFRBHFHF'
            'QLIFGFLYICHEGaHFGGHYHEGETAGEGFKaHDGEGcFFFFIcGEFFEbEGDGPPGEFET8GDGDR9GDGEJEG9EFLNMGKHFYGCEF'
            'BbDGCFHCFAEFJOGDEDFBE9EENYFAFEEdEFEFLFFADEOTFDFDNFFBEEMaFBFEPBFDFDDAEAEEGWFEDET6FCFD9bDFDF'
            'HSFEDEHEEAEEODFDEEJGFBEEGUEEDER7FCFDDXFBEELcFCFEOWDCFEGeEDEELHFADECdDFDE'),(
            'DPGOENFODNCNBPHNFM9PILHK9RLIKGBRJKHIHOCLEL8TLGKDDNHLFK7RLGKEFQALCLIS4CKF8VKGJEBNHKFJHQ8KEK'
            'ATKGJEJOBIFK7PIIHH6TJHIFJQ6HIGMMHDKH6VIHHGOLIEIHHV5AJEMOGGJGDREJEIPCIFIFKMFEJG7XIGIE9NGIFH'
            'MKFEJGONHDJFNHGFJGOFHEJEQAIEHFOJFEIHGX7AIEFMGIFGMQFFIFKKFFIG4VEIDHLIFFHFMSFEIF5XFHFGIMFHFG'
            '5RHFGDEc97EGPHEDIGQ8HDHE7ZHFGDFZ7BHEQJDFHG4TFHEGAVHEGDJIGGFFCcB7CG2WDHCGLUFEHFHEHDHEKSADIF'
            '9XHEGDGT7BFEOPGEGF2UDHBGHHGEGENDEEHFGKGFFD5ZFGFFLGEEGFICGDGEJU9CHEAcC7CG')]]]),20)
        e.give_quality = _choose(w,['to',['basket',0.50019,['completely',0.46352,0.45375]],0.63945])
        e.give_offset = _choose(w,['completely',0.33611,['refrigerator',-0.00465,['basket',0.07883,0.14249]]])
        d.effects.append(e)
    if d.ng>3:
        e=SimpleNamespace()
        e.level_fraction=0.05968
        e.level_motion=0.02924
        e.spread=0.41794
        e.rise=0.25064
        e.back=-0.79867
        e.released=1
        e.move=1.66803
        e.cycle=19
        e.relative=array((0.50058,-0.00487,0.79531))
        e.net=array((-0.39852,-1.53252,0.30259))
        e.sweep=array((-0.00984,0.00059,0.04096))
        e.base=array((-0.28446,-1.57476,0.04469))
        e.exit=array((0.34874,-0.02957,1.11136,0.04469))
        e.through=array((-0.34095,-1.11738,1.06747))
        e.relative_next=array((0.1131,0.00377,-0.3245,-0.10675))
        e.uncertainty=array((0.16171,0.29203,0.04236))
        e.travel=array((0,0,0,0,0,0,0,0))
        e.support=array((0.30668,0.21593,0.97572,0.27306,0.44323,0.82934,0.04009,0,0.7,0.7,-1,-1.5,-1,-1.5,0.0029,-0.00056,-0.00031,0.00041,0.00043,-0.01049,0.02403,0.5438,-0.49341,0.06333,0.70255))
        e.spin=orient((-0.21808,-0.62212,0.18991,0.26052,-0.7807,-0.21716))
        e.destination=colors((-16,-32,0,28.293,0.249,-48,0,81,29.76,0.184,-16,32,0,28.293,0.128,0,0,0,0,0))
        e.tint=colors((-48,0,54,29.76,0.644,0,16,81,25.92,0.298,-16,0,243,25.92,0.28,0,0,0,0,0))
        e.active=hands(3)
        e.hand=orient((0.12599,0.22206,0.33564,-0.05369,0.21365,-0.26085))
        e.pose=array((-0.03749,0.02071,0.09035,-0.78036,0.4605,-0.26812,0.92303,-0.59515,-0.18381,0.39727,-0.91454,-0.49526,0.23716,0.91504,0.5194,-0.08918,-0.24111))
        e.grasp=array((0.00352,0.7006,0.69998,-0.99914,-1.49999,-0.99829,-1.50021,0.00343,-0.70104,-0.70007,0.99861,1.50001,0.99814,1.51283))
        e.take = _contrast((
            'GODOEMEOCNELIODMFKKNEMFKMOCMFKCOBMEKKPELFJOOBLFJGSB2DJMSB3EJAOBLEJMMEKFIKSC4EJISA4EIIMEKEI'
            'ESD4EJORA5EJGMDKEIHUB4FIEMBKDIFQDIEJQNCIFJ8OEJDIJUB4EHHQBIFJFUC5EIOMCIFICSC6DJLUD5FHDQDIEI'
            'CMBJEHAMBJEHQPAHEJOTC6FHQSC7FISPCGEJBQCHDJSNDGFI8MCIDHUMCGDIUPBGEIDUC7EH6NAHFG8QFFEHMQCEFI'
            'WOAFEHSSD9EIASD8EHKLFHEFNVE8EHHWB7EGSWD7EGQXD8FGBUB8FGSLEGFG4NDHDGVV99FFFWC8FGUKCHEGOXD8EG'
            'WT9AFFYOAFEGPVE9FG6PCGEGWQ9DFGURBAEH6LAHEFWMAEEHQLDGEGRUEAFGJWC8EG8SE9EG'),20)
        e.take_quality=0.42743
        e.take_offset=-0.00749
        e.give = _contrast((
            'KNC0CMINC0DMKLC0DMMNC0DMILC0DLMLC0CLGLC0DLGNC1DLOLC0CLONC1DLQLB1CLELC1DLENC1DLQNC2DKSLB2DK'
            'CLD2DKCNC2CKSNC3DKULB3DKAMD3DKHJC4DKWLB4DJJJC4DKUNB3DJFJC4DJAKD4DILJC5EJ8LD5DJYLC4DJDJC4DJ'
            'OJC5EJ8NB4DIWNC5CIQJA6EIAOC5DISJB6DIaLB6DHYNB5CH8JE6EH6NB6DHEPC5DGGPC5DHIPC6DG6LB6EH4MD7DH'
            'CPC6DGKPC6DGUJB7EHcLC7CHMPC6DGaNC7CGOPC6DFWJB8DG6JD7EG4KD7EG2LE8DGBIE8EGQPC7DF2ND8DGeLC8CG'
            'YJB8DG8PB8DF4OC8DFSPC8DFaJB9DF2JE9EF6PB8DFcNC8CF0LC9DFUPC8CE0NC9CF7HFBFD'),20)
        e.give_quality=0.34162
        e.give_offset=0.06175
        d.effects.append(e)
    if d.ng>4:
        e=SimpleNamespace()
        e.level_fraction=1
        e.level_motion=3.40846
        e.spread=0.36536
        e.rise=0.00598
        e.back=-0.03374
        e.released=0
        e.move=3.48662
        e.cycle=10.52
        e.relative=array((0.45593,-0.01841,0.84511))
        e.net=array((3.389,-0.35717,0.0048))
        e.sweep=array((3.36661,-0.21372,0.00068))
        e.base=array((3.52798,-0.25091,0.06975))
        e.exit=array((0.3289,-0.05609,0.84874,0.06975))
        e.through=array((3.70753,-0.37237,0.12787))
        e.relative_next=array((0.21652,0.26507,-0.259,-1.47633))
        e.uncertainty=array((0.61299,0.54533,0.00675))
        e.travel=array((0,0,0,0,0,0,0,0))
        e.support=array((0.32176,0.23165,0.84733,-0.00154,-0.95902,0.19172,0.42696,0,0.7,0.7,-1,-1.5,-1,-1.5,-0.0041,0.37601,0.00084,-0.05764,-0.0242,-0.04581,-0.00323,0.01262,0.12667,-0.2633,0.71351))
        e.spin=orient((-0.23502,-0.23198,0.10671,-0.00201,-0.34296,-0.0687))
        e.destination=colors((-64,-96,54,32,0.794,-80,-48,135,32,0.485,0,-32,54,27.84,0.453,-16,-80,0,32,0.441))
        e.tint=colors((-80,-32,135,32,0.567,16,-16,54,26.715,0.433,-16,16,0,26.715,0.156,-80,-80,135,32,0.131))
        e.active=hands(3)
        e.hand=orient((1.64339,0.17222,-0.22791,-1.29156,0.21297,0.2104))
        e.pose=array((-0.03065,0.05061,0.05105,-0.82651,0.46229,-0.52811,0.82156,0.76733,0.13297,-0.03305,-1.00687,-0.43661,0.47916,0.93348,-0.67762,0.1045,0.09711))
        e.grasp=array((0.00072,0.57523,0.69177,-0.84472,-1.43221,-0.70715,-1.45016,-0.00096,-0.2747,-0.69726,0.95416,1.44968,0.97454,1.47496))
        e.take = _contrast((
            'KLCOBMILCOCMMLBOCMGLCOCMELCNCMOLANDLCLCNCLLIC1BKJIC1CKNIC1BKHIC1CKALCMCKPIC2BKFIC2CJGEB3CK'
            'RIC2BKIEB3CKEEC3CKKEB3CLDIC2CJ8LCLCKQLALDKTIC3CJCEC3CKBIC3CJAEB4CJ6LCKCJVIC3CJ9IC3CIME95FJ'
            'HGC3CI8EC4CJSLBKDJJGC3CIFGC3CILGB4CIDGC4CHXIC4CI4LCJBI7IC4CIBGC4CH6EC5CI9GC5CHNGA4DHULBICI'
            'NC6DICZIC5CH5IC5CH2LCIBI4EC6CHPN8IFGNA6DIC7GC5CHOE7BHHNN9IFGLNAIDGJNBIDGHNBIDGQEAEDJSEBFCJ'
            'FNBIDGbIC6CHM86DHCWMBICH5GC6CG2EC6CHVEBGCIRN9HEF3ID6DGDNBIDG0LCHCHPC7EHD'),20)
        e.take_quality=0.66989
        e.take_offset=0.1014
        e.give = _contrast((
            'GJ0DNDHL0DNDGH0DNDHN1DNDGF1DMDHP2EMDGD2DMDGB2DLDHR3ELCFL3CKCG93CKCIJ4CKEIH4DJEFN4DJCHT4CJB'
            'G74CJCIF4DJDJZC4CILZC4CIHZC4BIDWC5CINZC5CIFP5DICFZC5CIPZC5CIBWB5CIOVCICJID5CICQVBICIRZC5CH'
            'G56CIDMVBIDIDZC5CHFWA6DH9WC5CHJR6EIDSVCICITZC6CHKVAGEIJP6EHDBZC6CHJT7EHDHV7AHF7WC6CHG36CHC'
            'VZC6CHIB6DGCEC7DHDUVCHCHDcCICHFcBIDHFR6CGBEA7DHD9ZC6CGEE7DHDBcCHCGE87DHD5WC7CGHcBHDGJN7DGD'
            'EG7EGDXZC7CGI97CGC7ZC7CGG17CGC9cCHCGE68CHCWVDGDGEI7DGCJcBHDGFU88FEHXA7DF'),20)
        e.give_quality=0.57996
        e.give_offset=0.17125
        d.effects.append(e)
    return d
# fmt: on
