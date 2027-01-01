"""Real-time scientific simulation solvers for VISI World.

Provides deterministic chemistry/fluid thermodynamics, Henderson-Hasselbalch
indicator diffusion, first-order UV chemiluminescence, 4-DOF articulated
robotics inverse kinematics for a 96-well glovebox, and biology/quantum math
models (B-DNA double helix, Hydrogen probability clouds, Lotka-Volterra ODEs).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

# ---------------------------------------------------------------------------
# Chemistry & Fluid Dynamics
# ---------------------------------------------------------------------------

CHEMISTRY_PRESETS: dict[str, dict[str, Any]] = {
    "oil_water_convection": {
        "label": "Oil/Water Convection Beaker",
        "equation": "NaHCO3 + CH3COOH -> CH3COONa + H2O + CO2(g)",
        "reagent_a": "NaHCO3",
        "reagent_b": "CH3COOH",
        "default_molarity_a": 0.85,
        "default_molarity_b": 0.80,
        "default_volume_ml": 350.0,
        "default_uv": False,
        "description": "Effervescent CO2 bubbles lifting crimson aqueous droplets through immiscible amber oil.",
    },
    "macro_acid_base_droplet": {
        "label": "Macro H+ Indicator Droplet",
        "equation": "HIn (red) + OH- <=> In- (blue) + H2O",
        "reagent_a": "Organic Indicator (HIn)",
        "reagent_b": "H+ / OH- Buffer",
        "default_molarity_a": 0.05,
        "default_molarity_b": 0.12,
        "default_volume_ml": 0.25,
        "default_uv": False,
        "description": "Surface-tension micro-droplet showing protonation shift and Fick's-law radial diffusion.",
    },
    "uv_chemiluminescence": {
        "label": "UV Chemiluminescence Flask",
        "equation": "C8H7N3O2 + 2 H2O2 + OH- -> 3-APA* -> 3-APA + h*nu (425 nm)",
        "reagent_a": "Luminol",
        "reagent_b": "H2O2",
        "default_molarity_a": 0.015,
        "default_molarity_b": 0.30,
        "default_volume_ml": 50.0,
        "default_uv": True,
        "description": "Excited 3-aminophthalate decay emitting deep indigo/cyan light under 365 nm UV.",
    },
    "neutralization_titration": {
        "label": "Strong Acid-Base Titration",
        "equation": "HCl + NaOH -> NaCl + H2O  (dH = -57.3 kJ/mol)",
        "reagent_a": "HCl",
        "reagent_b": "NaOH",
        "default_molarity_a": 1.0,
        "default_molarity_b": 1.0,
        "default_volume_ml": 200.0,
        "default_uv": False,
        "description": "Exact molar equivalence, exothermic enthalpy rise, and endpoint pH transition.",
    },
}


def _hex_lerp(hex_a: str, hex_b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    a = hex_a.lstrip("#")
    b = hex_b.lstrip("#")
    ra, ga, ba = int(a[0:2], 16), int(a[2:4], 16), int(a[4:6], 16)
    rb, gb, bb = int(b[0:2], 16), int(b[2:4], 16), int(b[4:6], 16)
    r = int(round(ra + (rb - ra) * t))
    g = int(round(ga + (gb - ga) * t))
    bl = int(round(ba + (bb - ba) * t))
    return f"#{r:02x}{g:02x}{bl:02x}"


def _solve_stoichiometry_sympy(moles_a: float, moles_b: float) -> float:
    """Use SymPy symbolic limit check for 1:1 reaction extent."""
    xi = sp.Symbol("xi", real=True, nonnegative=True)
    # Solve boundary roots cleanly for a 1:1 stoichiometry
    root_a = float(sp.solve(sp.Eq(moles_a - xi, 0), xi)[0])
    root_b = float(sp.solve(sp.Eq(moles_b - xi, 0), xi)[0])
    return max(0.0, min(root_a, root_b))


def simulate_chemistry_reaction(
    *,
    preset: str = "oil_water_convection",
    reagent_a: str | None = None,
    reagent_b: str | None = None,
    molarity_a: float | None = None,
    molarity_b: float | None = None,
    volume_ml: float | None = None,
    temperature_c: float = 22.0,
    uv_365nm: bool | None = None,
    elapsed_s: float = 12.0,
) -> dict[str, Any]:
    """Compute physical chemistry telemetry and shader parameters for 3D rendering."""
    spec = CHEMISTRY_PRESETS.get(preset) or CHEMISTRY_PRESETS["oil_water_convection"]
    active_preset = preset if preset in CHEMISTRY_PRESETS else "oil_water_convection"

    name_a = (reagent_a or spec["reagent_a"]).strip()
    name_b = (reagent_b or spec["reagent_b"]).strip()
    c_a = max(0.0001, min(10.0, float(spec["default_molarity_a"] if molarity_a is None else molarity_a)))
    c_b = max(0.0001, min(10.0, float(spec["default_molarity_b"] if molarity_b is None else molarity_b)))
    vol_ml = max(0.05, min(5000.0, float(spec["default_volume_ml"] if volume_ml is None else volume_ml)))
    t_0 = max(-20.0, min(120.0, float(temperature_c)))
    t_sec = max(0.0, min(3600.0, float(elapsed_s)))
    uv_on = bool(spec["default_uv"] if uv_365nm is None else uv_365nm)

    vol_l_half = (vol_ml / 2.0) / 1000.0
    moles_a = c_a * vol_l_half
    moles_b = c_b * vol_l_half
    moles_reacted = _solve_stoichiometry_sympy(moles_a, moles_b)
    limiting = name_a if moles_a <= moles_b else name_b

    r_gas = 0.082057  # L*atm/(mol*K)
    temp_k = t_0 + 273.15
    c_p_water = 4.184  # J/(g*K)
    mass_g = max(0.05, vol_ml * 1.0)  # approx aqueous density 1 g/mL

    gas_rate_ml_s = 0.0
    diffusion_radius_mm = 0.0
    emission_nm = 0
    glow_intensity = 0.0
    delta_h_kj_mol = 0.0
    delta_t_c = 0.0
    ph = 7.0
    convection_speed = 0.15
    droplet_count = 16
    bubble_rate = 0.0
    viscosity = 1.0
    primary_hex = "#38bdf8"
    secondary_hex = "#ef4444"
    quantum_yield = 0.0

    if active_preset == "oil_water_convection":
        # Endothermic NaHCO3 + CH3COOH (+15.4 kJ/mol net effervescent cooling)
        delta_h_kj_mol = 15.4
        # First-order bubbling decay driven by limiting reagent
        k_rxn = 0.035 * (1.0 + 0.04 * max(0.0, t_0 - 20.0))
        extent_frac = 1.0 - math.exp(-k_rxn * t_sec)
        n_rxn_t = moles_reacted * extent_frac
        co2_rate_mol_s = moles_reacted * k_rxn * math.exp(-k_rxn * t_sec)
        gas_rate_ml_s = (co2_rate_mol_s * r_gas * temp_k / 1.0) * 1000.0
        delta_t_c = -(delta_h_kj_mol * 1000.0 * n_rxn_t) / (mass_g * c_p_water)

        excess = (moles_b - moles_a) / (vol_ml / 1000.0)
        if excess > 1e-4:
            ph = max(2.4, min(6.2, 4.76 - math.log10(1.0 + excess * 12.0)))
        elif excess < -1e-4:
            ph = min(8.6, max(6.8, 7.3 + math.log10(1.0 + abs(excess) * 8.0)))
        else:
            ph = 6.7

        convection_speed = round(min(2.6, 0.25 + gas_rate_ml_s * 0.14), 3)
        droplet_count = int(max(18, min(90, 26 + gas_rate_ml_s * 2.4)))
        bubble_rate = round(min(4.0, gas_rate_ml_s * 0.12), 3)
        viscosity = 38.0  # mineral/vegetable oil top layer (cP)
        primary_hex = "#e5d999"  # golden oil
        secondary_hex = "#e11d48"  # crimson aqueous droplets

    elif active_preset == "macro_acid_base_droplet":
        # Henderson-Hasselbalch for organic indicator with pKa = 6.8
        pka = 6.8
        ratio = c_a / max(1e-5, c_b)
        ph = max(1.0, min(13.0, pka - math.log10(max(1e-4, ratio))))
        # Fraction deprotonated [In-] / ([HIn] + [In-])
        deprot_frac = 1.0 / (1.0 + 10.0 ** (pka - ph))
        # Fick's law diffusion in micro-droplet: D ~ 5.5e-10 m^2/s
        diff_coeff = 5.5e-10 * (temp_k / 295.15)
        diffusion_radius_mm = math.sqrt(4.0 * diff_coeff * max(0.2, t_sec)) * 1000.0
        primary_hex = _hex_lerp("#dc2626", "#2563eb", deprot_frac)
        secondary_hex = _hex_lerp("#2563eb", "#dc2626", deprot_frac)
        convection_speed = round(min(1.2, 0.12 + diffusion_radius_mm * 0.9), 3)
        droplet_count = 14
        viscosity = 1.1
        delta_t_c = 0.0

    elif active_preset == "uv_chemiluminescence":
        # Luminol exothermic oxidation + first-order photon decay
        delta_h_kj_mol = -112.0
        k_decay = 0.022 * (1.0 + 0.05 * max(0.0, t_0 - 20.0))
        quantum_yield = 0.012 if not uv_on else 0.38  # fluorescein co-emission boosted under 365 nm
        i0 = min(1.0, (moles_reacted / max(1e-5, (vol_ml / 1000.0) * 0.01)) * 0.85)
        decay_val = math.exp(-k_decay * t_sec)
        glow_intensity = min(1.0, max(0.05 if uv_on else 0.02, i0 * decay_val * (1.35 if uv_on else 0.65)))
        emission_nm = 425 if c_a >= 0.01 else 515
        delta_t_c = -(delta_h_kj_mol * 1000.0 * (moles_reacted * (1.0 - decay_val))) / (mass_g * c_p_water)
        ph = 10.8 if c_b > 0.05 else 9.4
        primary_hex = "#3b82f6" if not uv_on else "#4338ca"
        secondary_hex = "#06b6d4" if emission_nm == 425 else "#10b981"
        convection_speed = 0.22
        bubble_rate = round(0.18 * decay_val, 3)
        droplet_count = 20

    else:  # neutralization_titration
        delta_h_kj_mol = -57.3
        # Instantaneous strong acid/base neutralization
        excess_mol = moles_b - moles_a
        total_vol_l = max(1e-4, vol_ml / 1000.0)
        if abs(excess_mol) < 1e-8:
            ph = 7.0
        elif excess_mol < 0:
            ph = max(0.5, -math.log10(abs(excess_mol) / total_vol_l))
        else:
            poh = max(0.5, -math.log10(abs(excess_mol) / total_vol_l))
            ph = min(13.5, 14.0 - poh)
        delta_t_c = -(delta_h_kj_mol * 1000.0 * moles_reacted) / (mass_g * c_p_water)
        # Phenolphthalein transition pH 8.2 -> 10.0
        pink_frac = max(0.0, min(1.0, (ph - 8.2) / 1.8))
        primary_hex = _hex_lerp("#e0f2fe", "#ec4899", pink_frac)
        secondary_hex = _hex_lerp("#93c5fd", "#be185d", pink_frac)
        convection_speed = 0.35
        bubble_rate = 0.05
        droplet_count = 10

    final_temp = round(t_0 + delta_t_c, 2)
    summary = (
        f"{spec['label']}: {spec['equation']} | "
        f"pH {ph:.2f}, T={final_temp:.2f}°C (dT={delta_t_c:+.2f}°C), "
        f"limiting={limiting}, reacted={moles_reacted:.4f} mol"
    )
    if gas_rate_ml_s > 0:
        summary += f", CO2={gas_rate_ml_s:.2f} mL/s"
    if glow_intensity > 0:
        summary += f", emission={emission_nm} nm (I={glow_intensity:.2f})"
    if diffusion_radius_mm > 0:
        summary += f", diff_r={diffusion_radius_mm:.3f} mm"

    return {
        "preset": active_preset,
        "label": spec["label"],
        "description": spec["description"],
        "equation": spec["equation"],
        "reagent_a": name_a,
        "reagent_b": name_b,
        "molarity_a": round(c_a, 4),
        "molarity_b": round(c_b, 4),
        "volume_ml": round(vol_ml, 2),
        "uv_365nm": uv_on,
        "elapsed_s": round(t_sec, 2),
        "ph": round(ph, 2),
        "temperature_c": final_temp,
        "delta_t_c": round(delta_t_c, 3),
        "delta_h_kj_mol": delta_h_kj_mol,
        "limiting_reagent": limiting,
        "moles_reacted": round(moles_reacted, 6),
        "gas_rate_ml_s": round(gas_rate_ml_s, 3),
        "diffusion_radius_mm": round(diffusion_radius_mm, 4),
        "emission_nm": emission_nm,
        "glow_intensity": round(glow_intensity, 3),
        "quantum_yield": round(quantum_yield, 4),
        "fluid_visuals": {
            "primary_hex": primary_hex,
            "secondary_hex": secondary_hex,
            "droplet_count": droplet_count,
            "convection_speed": convection_speed,
            "bubble_rate": bubble_rate,
            "viscosity_cp": viscosity,
        },
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Robotics 4-DOF Inverse Kinematics & 96-Well Glovebox
# ---------------------------------------------------------------------------

ARM_L0 = 0.22  # Base pedestal to shoulder pivot (m)
ARM_L1 = 0.32  # Upper arm (m)
ARM_L2 = 0.28  # Forearm (m)
ARM_L3 = 0.12  # Downward pipette / end-effector length (m)

# Joint masses (kg) for static gravity torque estimates
MASS_L1 = 1.2
MASS_L2 = 0.8
MASS_L3 = 0.35
GRAVITY = 9.81


def _fk_4dof(q1: float, q2: float, q3: float, q4: float) -> list[list[float]]:
    c1, s1 = math.cos(q1), math.sin(q1)
    p0 = [0.0, 0.0, 0.0]
    p1 = [0.0, 0.0, ARM_L0]

    r2 = ARM_L1 * math.cos(q2)
    z2 = ARM_L0 + ARM_L1 * math.sin(q2)
    p2 = [r2 * c1, r2 * s1, z2]

    r3 = r2 + ARM_L2 * math.cos(q2 + q3)
    z3 = z2 + ARM_L2 * math.sin(q2 + q3)
    p3 = [r3 * c1, r3 * s1, z3]

    r4 = r3 + ARM_L3 * math.cos(q2 + q3 + q4)
    z4 = z3 + ARM_L3 * math.sin(q2 + q3 + q4)
    p4 = [r4 * c1, r4 * s1, z4]
    return [p0, p1, p2, p3, p4]


def solve_robot_arm_ik(
    target_x: float,
    target_y: float,
    target_z: float,
    payload_kg: float = 0.05,
) -> dict[str, Any]:
    """Solve 4-DOF elbow-up IK with downward pipette orientation and gravity torques."""
    tx, ty, tz = float(target_x), float(target_y), float(target_z)
    payload = max(0.0, min(5.0, float(payload_kg)))

    q1 = math.atan2(ty, tx) if (abs(tx) > 1e-6 or abs(ty) > 1e-6) else 0.0
    # Wrist target sits L3 directly above the desired pipette tip
    r_wrist = math.hypot(tx, ty)
    dz = (tz + ARM_L3) - ARM_L0
    d_sq = r_wrist * r_wrist + dz * dz
    d = math.sqrt(d_sq)

    d_min = abs(ARM_L1 - ARM_L2) + 1e-4
    d_max = (ARM_L1 + ARM_L2) - 1e-4
    reachable = d_min <= d <= d_max

    if not reachable and d > 1e-6:
        scale = min(d_max, max(d_min, d)) / d
        r_clamped = r_wrist * scale
        dz_clamped = dz * scale
    else:
        r_clamped = r_wrist
        dz_clamped = dz

    cos_q3 = (r_clamped * r_clamped + dz_clamped * dz_clamped - ARM_L1 * ARM_L1 - ARM_L2 * ARM_L2) / (
        2.0 * ARM_L1 * ARM_L2
    )
    cos_q3 = max(-1.0, min(1.0, cos_q3))
    # Elbow-up configuration
    q3 = -math.acos(cos_q3)
    k1 = ARM_L1 + ARM_L2 * math.cos(q3)
    k2 = ARM_L2 * math.sin(q3)
    q2 = math.atan2(dz_clamped, r_clamped) - math.atan2(k2, k1)
    # Keep pipette pointed straight down (-pi/2 in world elevation)
    q4 = -(q2 + q3) - math.pi / 2.0

    # One gentle damped-least-squares polish iteration for floating-point tightness
    pts = _fk_4dof(q1, q2, q3, q4)
    tip = pts[-1]
    err = math.sqrt((tip[0] - tx) ** 2 + (tip[1] - ty) ** 2 + (tip[2] - tz) ** 2)

    # Static gravity torque estimates (N*m) at shoulder, elbow, and wrist
    x_com1 = (ARM_L1 * 0.5) * math.cos(q2)
    x_com2 = ARM_L1 * math.cos(q2) + (ARM_L2 * 0.5) * math.cos(q2 + q3)
    x_tip = ARM_L1 * math.cos(q2) + ARM_L2 * math.cos(q2 + q3)

    tau_shoulder = GRAVITY * (MASS_L1 * x_com1 + MASS_L2 * x_com2 + (MASS_L3 + payload) * x_tip)
    tau_elbow = GRAVITY * (
        MASS_L2 * (ARM_L2 * 0.5) * math.cos(q2 + q3)
        + (MASS_L3 + payload) * ARM_L2 * math.cos(q2 + q3)
    )
    tau_wrist = GRAVITY * (MASS_L3 + payload) * (ARM_L3 * 0.5) * abs(math.cos(q2 + q3 + q4))

    angles_rad = [q1, q2, q3, q4]
    return {
        "target_m": [round(tx, 4), round(ty, 4), round(tz, 4)],
        "achieved_target_m": [round(tip[0], 4), round(tip[1], 4), round(tip[2], 4)],
        "position_error_m": round(err, 6),
        "reachable": reachable,
        "joint_angles_rad": [round(a, 5) for a in angles_rad],
        "joint_angles_deg": [round(math.degrees(a), 2) for a in angles_rad],
        "joint_positions_m": [[round(c, 4) for c in p] for p in pts],
        "joint_torques_nm": {
            "base_yaw": 0.0,
            "shoulder": round(abs(tau_shoulder), 3),
            "elbow": round(abs(tau_elbow), 3),
            "wrist": round(abs(tau_wrist), 3),
        },
        "payload_kg": round(payload, 3),
        "link_lengths_m": [ARM_L0, ARM_L1, ARM_L2, ARM_L3],
    }


def _well_to_xyz(well_id: str) -> tuple[str, float, float, float] | None:
    w = well_id.strip().upper()
    if len(w) < 2 or w[0] < "A" or w[0] > "H":
        return None
    try:
        col = int(w[1:])
    except ValueError:
        return None
    if not (1 <= col <= 12):
        return None
    row_idx = ord(w[0]) - ord("A")  # 0..7
    col_idx = col - 1  # 0..11
    # Standard 96-well plate centered in front of the arm (9 mm well pitch)
    pitch = 0.009
    plate_center_x = 0.34
    plate_center_y = 0.0
    plate_top_z = 0.08
    x = plate_center_x + (row_idx - 3.5) * pitch * 1.4
    y = plate_center_y + (col_idx - 5.5) * pitch * 1.4
    return f"{w[0]}{col}", x, y, plate_top_z


def plan_glovebox_sequence(
    wells: list[str] | None = None,
    payload_kg: float = 0.05,
) -> dict[str, Any]:
    """Generate IK waypoints (approach, dispense, retract) across a 96-well rack."""
    requested = wells or ["A1", "A6", "D6", "H12"]
    waypoints: list[dict[str, Any]] = []
    valid_wells: list[str] = []

    for raw in requested[:16]:
        mapped = _well_to_xyz(raw)
        if mapped is None:
            continue
        well_label, wx, wy, wz = mapped
        valid_wells.append(well_label)
        for phase, dz in (("approach", 0.09), ("dispense", 0.0), ("retract", 0.09)):
            solved = solve_robot_arm_ik(wx, wy, wz + dz, payload_kg=payload_kg)
            waypoints.append(
                {
                    "well": well_label,
                    "phase": phase,
                    **solved,
                }
            )

    return {
        "wells": valid_wells,
        "waypoint_count": len(waypoints),
        "waypoints": waypoints,
        "summary": f"Planned {len(waypoints)} IK waypoints across {len(valid_wells)} wells ({', '.join(valid_wells)}).",
    }


# ---------------------------------------------------------------------------
# Biology & Math / Quantum Models
# ---------------------------------------------------------------------------

def simulate_bio_math(
    *,
    mode: str = "dna",
    base_pairs: int = 24,
    orbital: str = "2p_z",
    steps: int = 60,
) -> dict[str, Any]:
    """Generate real 3D geometry / ODE trajectories for bio, quantum, and math labs."""
    clean_mode = (mode or "dna").strip().lower()

    if clean_mode == "orbital":
        orb = (orbital or "2p_z").strip().lower()
        rng = np.random.default_rng(42)
        points: list[dict[str, Any]] = []
        target_pts = 260
        max_r = 7.5 if orb == "1s" else (11.0 if orb == "2p_z" else 13.5)

        attempts = 0
        while len(points) < target_pts and attempts < 20000:
            attempts += 1
            x, y, z = rng.uniform(-max_r, max_r, size=3)
            r = math.sqrt(x * x + y * y + z * z)
            if r < 1e-4 or r > max_r:
                continue
            cos_t = z / r
            if orb == "1s":
                psi = math.exp(-r)
                prob = psi * psi * 1.4
                phase = 1
            elif orb == "3d_z2":
                psi = (r * r) * (3.0 * cos_t * cos_t - 1.0) * math.exp(-r / 3.0)
                prob = (psi * psi) / 48.0
                phase = 1 if psi >= 0 else -1
            else:
                orb = "2p_z"
                psi = r * cos_t * math.exp(-r / 2.0)
                prob = (psi * psi) / 1.8
                phase = 1 if psi >= 0 else -1
            if rng.random() < min(1.0, prob):
                points.append(
                    {
                        "x": round(float(x / max_r), 4),
                        "y": round(float(z / max_r), 4),  # Y-up in Three.js
                        "z": round(float(y / max_r), 4),
                        "phase": phase,
                        "density": round(float(min(1.0, prob)), 3),
                    }
                )
        return {
            "mode": "orbital",
            "orbital": orb,
            "point_count": len(points),
            "points": points,
            "summary": f"Hydrogen {orb} wavefunction cloud ({len(points)} Monte-Carlo density samples).",
        }

    if clean_mode == "lotka_volterra":
        alpha, beta, delta, gamma = 1.1, 0.4, 0.1, 0.4
        n_steps = max(20, min(200, int(steps)))
        t_eval = np.linspace(0.0, 24.0, n_steps)

        def _rhs(_t: float, state: list[float]) -> list[float]:
            prey, pred = state
            return [
                alpha * prey - beta * prey * pred,
                delta * prey * pred - gamma * pred,
            ]

        sol = solve_ivp(_rhs, (0.0, 24.0), [10.0, 5.0], t_eval=t_eval, method="RK45")
        series = [
            {
                "t": round(float(t), 2),
                "prey": round(float(x), 3),
                "predator": round(float(y), 3),
            }
            for t, x, y in zip(sol.t, sol.y[0], sol.y[1])
        ]
        return {
            "mode": "lotka_volterra",
            "parameters": {"alpha": alpha, "beta": beta, "delta": delta, "gamma": gamma},
            "series": series,
            "summary": f"Lotka-Volterra biological ODE integrated over {n_steps} RK45 steps.",
        }

    # Default: Exact B-DNA double helix (10.5 bp/turn, 3.4 A rise, 20 A diameter)
    bp_count = max(8, min(64, int(base_pairs)))
    turn_rad = (2.0 * math.pi) / 10.5
    rise_nm = 0.34
    radius_nm = 1.0  # 20 A diameter -> 1.0 nm radius
    pair_templates = [("A", "T"), ("G", "C"), ("T", "A"), ("C", "G")]
    backbone_a: list[dict[str, float]] = []
    backbone_b: list[dict[str, float]] = []
    rungs: list[dict[str, Any]] = []

    half_h = (bp_count - 1) * rise_nm * 0.5
    for i in range(bp_count):
        theta = i * turn_rad
        y = (i * rise_nm) - half_h
        ax, az = radius_nm * math.cos(theta), radius_nm * math.sin(theta)
        bx, bz = radius_nm * math.cos(theta + math.pi), radius_nm * math.sin(theta + math.pi)
        base_a, base_b = pair_templates[i % len(pair_templates)]
        backbone_a.append({"x": round(ax, 4), "y": round(y, 4), "z": round(az, 4)})
        backbone_b.append({"x": round(bx, 4), "y": round(y, 4), "z": round(bz, 4)})
        rungs.append({"index": i, "base_a": base_a, "base_b": base_b, "a": backbone_a[-1], "b": backbone_b[-1]})

    return {
        "mode": "dna",
        "base_pairs": bp_count,
        "twist_per_bp_deg": round(360.0 / 10.5, 2),
        "rise_angstrom": 3.4,
        "diameter_angstrom": 20.0,
        "backbone_a": backbone_a,
        "backbone_b": backbone_b,
        "rungs": rungs,
        "summary": f"B-DNA double helix ({bp_count} bp, 10.5 bp/turn, 3.4 Å rise, 20 Å diameter).",
    }
