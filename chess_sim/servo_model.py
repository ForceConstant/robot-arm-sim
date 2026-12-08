"""Opt-in hardware-error profile at the joint boundary (task #54).

The simulator's arm is rigid: a commanded joint angle *is* the achieved joint
angle, and forward kinematics / the camera see the command exactly.  The real
SO-101 does not behave that way.  This module gives the sim an **opt-in** model
of what happens between a commanded joint angle and the achieved one, so a sim
gate can be run against the failure mode the rig actually has.

Profiles
--------
``ideal`` (default)
    Zero error.  ``apply`` returns the command unchanged, does not quantise and
    does not draw a settle sample.  This is what the simulator has always been
    and what every stored baseline was measured with; selecting it must stay
    byte-identical (a test enforces it, ``tests/test_servo_model.py``).

``measured-rig``
    Measured constants where they exist, and population medians for the joints
    nobody has measured on our rig yet, clearly separated in ``provenance``.

``population-p95``
    The community (holdcheck, 518 SO-100/101 arms) median lost motion and
    settle scatter for all five arm joints: the "a typical arm of this model"
    profile, not our arm.

Boundary model (deterministic except the seeded settle draw)
------------------------------------------------------------
1. **Encoder quantisation** to ``DEG_PER_COUNT`` (4096 counts/rev =
   0.087890625 deg/count; the "0.088 deg" quoted in the reports).
2. **Deadband / no-motion band.**  A commanded delta whose magnitude is at or
   below ``deadband_deg`` produces no motion.  The rig's observed no-motion
   band is ~10 counts (0.88 deg) -- see ``provenance`` for the exact source and
   the gain caveat.
3. **Direction-dependent lost motion.**  Per joint, an asymmetric play
   operator.  Moving positive lands at ``command + play_positive``; moving
   negative at ``command + play_negative``.  If that landing is not past the
   current achieved angle the play has not been taken up and the joint does not
   move.  For the two measured joints the constants are the signed landing
   offsets from ``live/play_model.json`` (positive = lands above the requested
   angle, i.e. droop, not backlash).  For the unmeasured joints a symmetric
   lost-motion width ``L`` is used as a conventional play band, so
   ``play_positive = -L/2`` and ``play_negative = +L/2``.
4. **Settle scatter.**  Per-joint Gaussian draw with the holdcheck median sd,
   seeded by ``(seed, move_index)``.  Drawn once per move, applied to the
   joints that actually moved.
5. **Camera / extrinsics perturbation is NOT modelled here.**  It is a
   separate error source and must stay a separate, off-by-default knob.

This is a sim gate profile.  It is **not** a hardware prediction: board pose,
camera calibration, lighting, link compliance, gravity load and the rig's own
controller are all outside it (see ``reports/task54_hw_profile_20261208.md``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAY_MODEL_PATH = ROOT / "live" / "play_model.json"

#: The six SO-101 joints, in the order every sim action/state vector uses.
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")

#: STS3215 position resolution.  4096 counts per revolution.
COUNTS_PER_REV = 4096
DEG_PER_COUNT = 360.0 / COUNTS_PER_REV          # 0.087890625 deg

#: The rig's observed no-motion band: ~10 counts (robonine bench measurement,
#: n = 1 servo at P=16; #44 carries it forward as the rig's ~0.9 deg band and
#: `live/play_model.json` records the rig as P=32.  The band at P=32 is
#: unmeasured, so this is deliberately the conservative measured value).
DEADBAND_COUNTS = 10.0
DEADBAND_DEG = DEADBAND_COUNTS * DEG_PER_COUNT  # 0.87890625 deg

#: holdcheck (518 SO-100/101 arms) median settle sd, same joint order.
_SETTLE_SD_MEDIAN = {
    "shoulder_pan": 0.20,
    "shoulder_lift": 0.42,
    "elbow_flex": 0.42,
    "wrist_flex": 0.26,
    "wrist_roll": 0.13,
    "gripper": 0.0,
}

#: holdcheck median lost motion (total play width, deg), same joint order.
_LOST_MOTION_MEDIAN = {
    "shoulder_pan": 0.75,
    "shoulder_lift": 0.79,
    "elbow_flex": 2.59,
    "wrist_flex": 1.14,
    "wrist_roll": 0.73,
    "gripper": 0.0,
}


def _symmetric(play_width_deg: float) -> tuple[float, float]:
    """A symmetric play band as (positive, negative) landing offsets."""
    half = play_width_deg / 2.0
    return (-half, +half)


PROFILE_PROVENANCE = {
    "ideal": {
        "play_deg": "all zero (no play)",
        "settle_sd_deg": "all zero (no scatter)",
        "deadband_deg": "zero (no no-motion band)",
        "quantize": "off (continuous state)",
        "sources": ["definition of the rigid simulator"],
    },
    "measured-rig": {
        "play_deg": {
            "shoulder_lift": "live/play_model.json measured landing offsets "
                             "(+0.71 / -0.16 deg, 2026-12-01, P=32 take-up ON 3.5 deg)",
            "elbow_flex": "live/play_model.json measured landing offsets "
                          "(+1.715 / +0.22 deg, 2026-12-01, P=32 take-up ON 3.5 deg)",
            "shoulder_pan": "UNMEASURED on our rig: holdcheck median lost motion 0.75 deg",
            "wrist_flex": "UNMEASURED on our rig: holdcheck median lost motion 1.14 deg",
            "wrist_roll": "UNMEASURED on our rig: holdcheck median lost motion 0.73 deg",
            "gripper": "0 (jaw, not a positioning joint; never in take-up)",
        },
        "settle_sd_deg": "holdcheck median settle sd 0.20/0.42/0.42/0.26/0.13",
        "deadband_deg": "10 counts = 0.879 deg (robonine bench, n=1 at P=16; "
                        "#44 uses ~0.9 deg for this rig; P=32 band unmeasured)",
        "quantize": "4096 counts/rev",
        "sources": ["live/play_model.json", "reports/task44_so101_repeatability_20261208.md",
                    "reports/task36_repeatability_20261201.md"],
    },
    "population-p95": {
        "play_deg": "holdcheck median lost motion for all five arm joints "
                    "(0.75/0.79/2.59/1.14/0.73 deg), symmetric band",
        "settle_sd_deg": "holdcheck median settle sd 0.20/0.42/0.42/0.26/0.13",
        "deadband_deg": "10 counts = 0.879 deg (same as measured-rig)",
        "quantize": "4096 counts/rev",
        "sources": ["reports/task44_so101_repeatability_20261208.md"],
    },
}


def _measured_play() -> dict[str, tuple[float, float]]:
    """Measured landing offsets from ``live/play_model.json``.

    Only joints measured in BOTH directions carry a signed pair.  The file's
    other joints are absent (0.0 = unmeasured); they are filled from the
    population medians in :func:`_profile_play`.
    """
    try:
        data = json.loads(PLAY_MODEL_PATH.read_text())
    except FileNotFoundError:
        return {}
    out: dict[str, tuple[float, float]] = {}
    for name, row in (data.get("constants_deg") or {}).items():
        if name not in JOINTS:
            continue
        pos, neg = row.get("positive"), row.get("negative")
        if pos is None or neg is None:
            continue
        out[name] = (float(pos), float(neg))
    return out


def _profile_play(profile: str) -> dict[str, tuple[float, float]]:
    measured = _measured_play()
    if profile == "ideal":
        return {j: (0.0, 0.0) for j in JOINTS}
    if profile == "measured-rig":
        play: dict[str, tuple[float, float]] = {}
        for j in JOINTS:
            if j == "gripper":
                play[j] = (0.0, 0.0)
            elif j in measured:
                play[j] = measured[j]
            else:
                play[j] = _symmetric(_LOST_MOTION_MEDIAN[j])
        return play
    if profile == "population-p95":
        return {j: (0.0, 0.0) if j == "gripper"
                else _symmetric(_LOST_MOTION_MEDIAN[j]) for j in JOINTS}
    raise ValueError(f"unknown servo profile {profile!r}")


def _profile_settle(profile: str) -> dict[str, float]:
    if profile == "ideal":
        return {j: 0.0 for j in JOINTS}
    return dict(_SETTLE_SD_MEDIAN)


def _profile_deadband(profile: str) -> float:
    return 0.0 if profile == "ideal" else DEADBAND_DEG


def _profile_quantize(profile: str) -> bool:
    return profile != "ideal"


@dataclass
class ServoModel:
    """Stateful joint-boundary error model.

    One instance holds the achieved angle of every joint and the move counter
    that seeds the settle draw.  ``apply`` takes a commanded six-joint vector in
    degrees and returns the achieved vector in degrees.

    ``profile="ideal"`` is exactly inert: ``apply`` returns the command as-is
    (no copy arithmetic, no draw), so a caller can leave it attached and the
    rendered/FK state is unchanged.  ``is_inert`` is true for that profile.
    """

    profile: str = "ideal"
    seed: int = 0
    #: Optional overrides (tests, or a named experiment).  When any is given it
    #: replaces the profile value for that field.
    play_deg: dict[str, tuple[float, float]] | None = None
    settle_sd_deg: dict[str, float] | None = None
    deadband_deg: float | None = None
    quantize: bool | None = None

    achieved_deg: np.ndarray = field(default_factory=lambda: np.zeros(len(JOINTS)))
    move_index: int = 0
    #: History of the last move, for the receipt.  Not used by the arithmetic.
    last_receipt: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.profile not in PROFILE_PROVENANCE:
            raise ValueError(f"unknown servo profile {self.profile!r}")
        self._play = self.play_deg if self.play_deg is not None else _profile_play(self.profile)
        self._settle = (self.settle_sd_deg if self.settle_sd_deg is not None
                        else _profile_settle(self.profile))
        self._deadband = (float(self.deadband_deg) if self.deadband_deg is not None
                          else _profile_deadband(self.profile))
        self._quantize = (bool(self.quantize) if self.quantize is not None
                          else _profile_quantize(self.profile))
        self._move_rng_count = 0

    # -- properties ------------------------------------------------------
    @property
    def is_inert(self) -> bool:
        return (not self._quantize and self._deadband == 0.0
                and all(p == (0.0, 0.0) for p in self._play.values())
                and all(v == 0.0 for v in self._settle.values()))

    @property
    def profile_receipt(self) -> dict:
        return {
            "schema": "servo-profile-receipt/1",
            "profile": self.profile,
            "inert": self.is_inert,
            "deadband_deg": round(self._deadband, 6),
            "deg_per_count": DEG_PER_COUNT,
            "quantize": self._quantize,
            "play_deg": {j: [round(v[0], 6), round(v[1], 6)]
                         for j, v in self._play.items()},
            "settle_sd_deg": {j: round(v, 6) for j, v in self._settle.items()},
            "seed": self.seed,
            "provenance": PROFILE_PROVENANCE[self.profile],
        }

    #: Resolved constants (the dataclass fields above are the *overrides* and
    #: may be ``None``).  Tooling reads these.
    @property
    def play_offsets(self) -> dict[str, tuple[float, float]]:
        return dict(self._play)

    @property
    def settle_std(self) -> dict[str, float]:
        return dict(self._settle)

    @property
    def band_deg(self) -> float:
        return self._deadband

    # -- state -----------------------------------------------------------
    def reset(self, achieved_deg=None) -> None:
        """Place the joints at ``achieved_deg`` without drawing a settle sample."""
        if achieved_deg is None:
            self.achieved_deg = np.zeros(len(JOINTS))
        else:
            values = np.asarray(achieved_deg, dtype=float)
            if values.shape != (len(JOINTS),):
                raise ValueError(f"expected {len(JOINTS)} joint angles, got {values.shape}")
            # The encoder is on the joint, so even a placed pose is only known to
            # a count.  Ideal stays continuous (``_quantise`` is then identity).
            self.achieved_deg = np.array([self._quantise(v) for v in values])

    def _quantise(self, value: float) -> float:
        if not self._quantize:
            return float(value)
        return float(np.round(float(value) / DEG_PER_COUNT) * DEG_PER_COUNT)

    # -- the model -------------------------------------------------------
    def _land(self, achieved: float, command: float,
              play_up: float, play_down: float) -> float | None:
        """One joint, one move.  ``None`` means the joint did not move."""
        delta = command - achieved
        if abs(delta) <= self._deadband:
            return None
        if delta > 0.0:
            target = command + play_up
            if target <= achieved:
                return None          # play not taken up in this direction
        else:
            target = command + play_down
            if target >= achieved:
                return None
        return target

    def apply(self, command_deg) -> np.ndarray:
        """Command a six-joint vector (deg); return the achieved vector (deg)."""
        command = np.asarray(command_deg, dtype=float)
        if command.shape != (len(JOINTS),):
            raise ValueError(f"expected {len(JOINTS)} joint angles, got {command.shape}")

        if self.is_inert:
            # Exact identity: no arithmetic, no draw.  This is the invariant the
            # baseline and tests rely on.
            return command.copy()

        rng = np.random.default_rng([int(self.seed), int(self.move_index)])
        settle = rng.normal(0.0, 1.0, len(JOINTS))

        achieved = self.achieved_deg.copy()
        applied: list[dict] = []
        for index, joint in enumerate(JOINTS):
            play_up, play_down = self._play[joint]
            landed = self._land(achieved[index], command[index], play_up, play_down)
            if landed is None:
                continue
            landed = landed + settle[index] * float(self._settle[joint])
            achieved[index] = self._quantise(landed)
            applied.append({
                "joint": joint,
                "command_deg": round(float(command[index]), 6),
                "achieved_deg": round(float(achieved[index]), 6),
                "play_deg": [round(play_up, 6), round(play_down, 6)],
                "settle_deg": round(float(settle[index] * self._settle[joint]), 6),
            })

        self.achieved_deg = achieved
        self.move_index += 1
        self.last_receipt = {
            "schema": "servo-move-receipt/1",
            "profile": self.profile,
            "move_index": self.move_index - 1,
            "applied": applied,
            "none": [j for j in JOINTS if j not in {a["joint"] for a in applied}],
        }
        return achieved.copy()

    def apply_radians(self, command_rad) -> np.ndarray:
        """Radians wrapper used by the renderer seam.

        Inert profiles return the input array unchanged (no deg/rad round trip),
        so ``ideal`` stays byte-identical to the model-absent path.
        """
        command = np.asarray(command_rad, dtype=float)
        if self.is_inert:
            return command.copy()
        return np.radians(self.apply(np.degrees(command)))
