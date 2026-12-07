# EEE 6516 midterm assignment: complete one-click reproducibility script.
# Copyright (c) 2026 Sajid Muhaimin Choudhury. All rights reserved.
#
# Keep eee6516_helpers.py in the same folder; do not edit the helper file.
# Run Tasks 1-4 with one command: python assignment_skeleton.py
#
# The original skeleton functions are all retained:
# build_circuit, predictions, exact_check, sampled_run,
# error_against_shots, noise_study, and main.
#
# Task 3 and Task 4 functions from the separate scripts are integrated below.
# Qubit strings printed by eee6516_helpers are in textbook order:
# qubit 0 is the LEFTMOST bit.

from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # write figures to files
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, ClassicalRegister
from qiskit.quantum_info import Statevector, partial_trace

import eee6516_helpers as hp


# ---------------------------------------------------------------------
# 1. PERSONAL PARAMETERS (copied from the issued parameter table)
# ---------------------------------------------------------------------

STUDENT_ID = "0426062361"
FAMILY = "T"                            # T = teleportation
PARAMS = {
    "theta": 2 * np.pi / 5,
    "phi": 3 * np.pi / 4,
    "pair": "Phi-",
}
SHOTS = 4000
SEED = 83163
P_ERR = 0.02

# Keep the original Task 3 and Task 4 seed sequence.
INITIAL_SEED = SEED
TASK3_SEEDS = {
    "Z": INITIAL_SEED,
    "X": INITIAL_SEED + 1,
    "CHECK": INITIAL_SEED + 2,
    "N=100": INITIAL_SEED + 3,
    "N=1000": INITIAL_SEED + 4,
    "N=10000": INITIAL_SEED + 5,
}
TASK4_SEEDS = [
    INITIAL_SEED + 6,
    INITIAL_SEED + 7,
    INITIAL_SEED + 8,
    INITIAL_SEED + 9,
]
NOISE_RATES = [
    0.0,
    P_ERR / 2,
    P_ERR,
    2 * P_ERR,
]

# Analytic predictions for the assigned input state.
THETA = PARAMS["theta"]
PHI = PARAMS["phi"]
Z_PREDICTED = float(np.cos(THETA))
X_PREDICTED = float(np.sin(THETA) * np.cos(PHI))
Y_PREDICTED = float(np.sin(THETA) * np.sin(PHI))
P0_PREDICTED = float(np.cos(THETA / 2) ** 2)
P1_PREDICTED = float(np.sin(THETA / 2) ** 2)

# All generated figures and CSV files are saved beside this script.
OUTPUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------
# 2. TASK 2: MAIN TELEPORTATION CIRCUIT (original skeleton function)
# ---------------------------------------------------------------------

def build_circuit(measure=True):
    """Build the teleportation circuit for the assigned Phi- Bell pair."""

    theta = PARAMS["theta"]
    phi = PARAMS["phi"]

    if measure:
        qc = QuantumCircuit(3, 2)
    else:
        qc = QuantumCircuit(3)

    # Unknown input state: |psi> = Rz(phi) Ry(theta) |0>
    qc.ry(theta, 0)
    qc.rz(phi, 0)

    # Shared Bell pair |Phi-> = (|00> - |11>) / sqrt(2)
    qc.h(1)
    qc.cx(1, 2)
    qc.z(1)

    # Alice's Bell measurement gates
    qc.cx(0, 1)
    qc.h(0)

    if measure:
        # Mid-circuit measurement
        qc.measure(0, 0)  # m0
        qc.measure(1, 1)  # m1

        # Bob's conditional corrections for the Phi- resource:
        # Apply X if m1 = 1.
        with qc.if_test((qc.clbits[1], 1)):
            qc.x(2)

        # Apply Z if m0 = 0.
        with qc.if_test((qc.clbits[0], 0)):
            qc.z(2)

    else:
        # Deferred-measurement form of the same corrections.

        # Controlled X: control qubit 1.
        qc.cx(1, 2)

        # Negative-controlled Z: apply Z when qubit 0 = 0.
        qc.x(0)
        qc.cz(0, 2)
        qc.x(0)

    return qc


def save_task2_circuit_figures():
    """Save the dynamic and exact Task 2 circuits as PNG images."""

    circuits = [
        (
            "task2_dynamic_circuit.png",
            build_circuit(measure=True),
            "Task 2: Dynamic Teleportation Circuit",
        ),
        (
            "task2_exact_circuit.png",
            build_circuit(measure=False),
            "Task 2: Exact Circuit (Deferred Measurement)",
        ),
    ]

    saved_paths = []

    for filename, circuit, title in circuits:
        output_path = OUTPUT_DIR / filename

        try:
            figure = circuit.draw(
                output="mpl",
                fold=120,
                idle_wires=False,
            )
        except Exception as exc:
            if "pylatexenc" in str(exc).lower():
                raise RuntimeError(
                    "Circuit PNG drawing needs pylatexenc. Install it with: "
                    "python -m pip install pylatexenc"
                ) from exc
            raise

        figure.suptitle(title, fontsize=13, y=1.02)
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(figure)
        saved_paths.append(output_path)

    print("\n--- Task 2 circuit figures saved ---")
    for output_path in saved_paths:
        print(f"Figure: {output_path}")

    return saved_paths


# ---------------------------------------------------------------------
# 3. TASK 1: ANALYTIC / HAND PREDICTIONS (original skeleton function)
# ---------------------------------------------------------------------

def predictions():
    """Print the analytic predictions for the assigned teleportation state."""

    theta = PARAMS["theta"]
    phi = PARAMS["phi"]

    alpha = np.cos(theta / 2)
    beta = np.exp(1j * phi) * np.sin(theta / 2)

    print("\n" + "=" * 68)
    print("TASK 1: ANALYTIC PREDICTIONS")
    print("=" * 68)
    print(f"theta = {theta:.10f} rad")
    print(f"phi   = {phi:.10f} rad")
    print(f"Input state (global phase ignored):")
    print(f"|psi> = ({alpha:.8f})|0> + ({beta.real:.8f}{beta.imag:+.8f}j)|1>")

    print("\nComputational-basis probabilities:")
    print(f"P(0) = cos^2(theta/2) = {P0_PREDICTED:.8f}")
    print(f"P(1) = sin^2(theta/2) = {P1_PREDICTED:.8f}")

    print("\nExpected Bloch-vector components:")
    print(f"<X> = sin(theta) cos(phi) = {X_PREDICTED:.8f}")
    print(f"<Y> = sin(theta) sin(phi) = {Y_PREDICTED:.8f}")
    print(f"<Z> = cos(theta)         = {Z_PREDICTED:.8f}")

    print("\nTeleportation predictions:")
    print("Alice Bell outcomes:")
    for outcome in ("00", "01", "10", "11"):
        print(f"  P({outcome}) = 0.25000000")
    print("Bob's corrected state = the input state |psi>.")
    print("After Bob's inverse preparation, check-bit predictions:")
    print("  P(check = 0) = 1.00000000")
    print("  P(check = 1) = 0.00000000")

    return {
        "alpha": alpha,
        "beta": beta,
        "p0": P0_PREDICTED,
        "p1": P1_PREDICTED,
        "x": X_PREDICTED,
        "y": Y_PREDICTED,
        "z": Z_PREDICTED,
        "bell_probabilities": {
            "00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25
        },
        "check_p0": 1.0,
    }


# ---------------------------------------------------------------------
# 4. TASK 2: EXACT STATEVECTOR VERIFICATION (original skeleton function)
# ---------------------------------------------------------------------

def exact_check():
    """Verify Alice's Bell outcomes and Bob's reduced state using Statevector."""

    print("\n" + "=" * 68)
    print("TASK 2: EXACT STATEVECTOR VERIFICATION")
    print("=" * 68)

    # Use the deferred-measurement circuit: it contains no measurements.
    qc = build_circuit(measure=False)
    sv = Statevector.from_instruction(qc)

    # Convert the full statevector to textbook order (q0 leftmost).
    sv_textbook = sv.reverse_qargs()
    tensor = sv_textbook.data.reshape(2, 2, 2)

    # Sum over Bob's qubit to obtain Alice's four Bell-outcome probabilities.
    branch_probabilities = np.sum(np.abs(tensor) ** 2, axis=2)

    print("\n--- Alice's Bell measurement probabilities ---")
    for m0 in range(2):
        for m1 in range(2):
            print(
                f"Outcome {m0}{m1}: "
                f"{branch_probabilities[m0, m1]:.8f}"
            )

    # Trace out Alice's qubits 0 and 1; retain Bob's qubit 2.
    rho_bob = partial_trace(sv, [0, 1])

    theta = PARAMS["theta"]
    phi = PARAMS["phi"]

    # Statevector representative of Rz(phi) Ry(theta)|0>, up to global phase.
    psi = np.array([
        np.cos(theta / 2),
        np.exp(1j * phi) * np.sin(theta / 2),
    ])
    rho_expected = np.outer(psi, psi.conj())

    print("\n--- Bob's reduced density matrix ---")
    print(np.round(rho_bob.data, 8))

    print("\n--- Expected input-state density matrix ---")
    print(np.round(rho_expected, 8))

    bell_probabilities_match = np.allclose(
        branch_probabilities,
        np.full((2, 2), 0.25),
        atol=1e-10,
    )
    bob_state_matches = np.allclose(
        rho_bob.data,
        rho_expected,
        atol=1e-10,
    )
    success = bool(bell_probabilities_match and bob_state_matches)

    print("\n--- Exact verification ---")
    print("All four Bell outcomes have probability 0.25:",
          bell_probabilities_match)
    print("Bob's final state matches the input state:", bob_state_matches)
    print("Task 2 exact verification passed:", success)

    if not success:
        raise AssertionError(
            "Task 2 exact verification failed. Check build_circuit()."
        )

    return {
        "branch_probabilities": branch_probabilities,
        "rho_bob": rho_bob.data,
        "rho_expected": rho_expected,
        "success": success,
    }


# ---------------------------------------------------------------------
# 5. TASK 3: CIRCUIT BUILDER FOR Z, X AND CHECK-BIT MEASUREMENTS
#    (integrated from task3_all.py)
# ---------------------------------------------------------------------

def make_task3_circuit(mode):
    """Build the teleportation circuit with Bob's requested final measurement."""

    mode = mode.upper()
    if mode not in ("Z", "X", "CHECK"):
        raise ValueError("mode must be 'Z', 'X' or 'CHECK'.")

    qc = build_circuit(measure=True)

    # Add a third classical bit for Bob's measurement.
    bob = ClassicalRegister(1, f"bob_{mode.lower()}")
    qc.add_register(bob)

    if mode == "Z":
        # Direct Z-basis measurement.
        pass

    elif mode == "X":
        # H followed by Z measurement is an X-basis measurement.
        qc.h(2)

    elif mode == "CHECK":
        # Undo Bob's state preparation: first Rz(-phi), then Ry(-theta).
        qc.rz(-PARAMS["phi"], 2)
        qc.ry(-PARAMS["theta"], 2)

    qc.measure(2, bob[0])
    return qc


# ---------------------------------------------------------------------
# 6. TASK 3: COMMON FUNCTION FOR ALICE'S BELL OUTCOMES
#    (integrated from task3_all.py)
# ---------------------------------------------------------------------

def print_bell_results(counts, shots):
    """Print the four Bell-outcome counts, frequencies and standard errors."""

    bell_counts = hp.marginal(counts, [0, 1])

    print("\n--- Alice's Bell outcomes ---")
    for outcome in ("00", "01", "10", "11"):
        number = bell_counts.get(outcome, 0)
        frequency = number / shots
        se = hp.se_probability(0.25, shots)

        print(
            f"{outcome}: count={number}, "
            f"frequency={frequency:.5f}, "
            f"SE={se:.6f}"
        )

    return bell_counts


# ---------------------------------------------------------------------
# 7. TASK 3: RUN 1 - Z-BASIS MEASUREMENT
#    (integrated from task3_all.py / task3_run1.py)
# ---------------------------------------------------------------------

def run_z():
    """Run Bob's Z-basis measurement using the first Task 3 seed."""

    seed = TASK3_SEEDS["Z"]

    print("\n" + "=" * 60)
    print("RUN 1: Z-BASIS MEASUREMENT")
    print("=" * 60)

    qc = make_task3_circuit("Z")

    counts = hp.run_counts(qc, shots=SHOTS, seed=seed, p=0.0)

    print("\n--- Measurement counts (textbook order) ---")
    print(counts)
    print("Shots:", SHOTS)
    print("Seed:", seed)

    bell_counts = print_bell_results(counts, SHOTS)

    estimate, n = hp.expectation_from_counts(counts, [2])
    se = hp.se_expectation(Z_PREDICTED, n)
    zscore = hp.z_score(estimate, Z_PREDICTED, se)

    print("\n--- Bob's Z expectation ---")
    print(f"Predicted <Z>  = {Z_PREDICTED:.6f}")
    print(f"Sampled <Z>    = {estimate:.6f}")
    print(f"Standard error = {se:.6f}")
    print(f"Z-score        = {zscore:.4f}")

    return {
        "counts": counts,
        "bell_counts": bell_counts,
        "estimate": estimate,
        "standard_error": se,
        "z_score": zscore,
        "seed": seed,
    }


# ---------------------------------------------------------------------
# 8. TASK 3: RUN 2 - X-BASIS MEASUREMENT
#    (integrated from task3_all.py / task3_run2.py)
# ---------------------------------------------------------------------

def run_x():
    """Run Bob's X-basis measurement using the second Task 3 seed."""

    seed = TASK3_SEEDS["X"]

    print("\n" + "=" * 60)
    print("RUN 2: X-BASIS MEASUREMENT")
    print("=" * 60)

    qc = make_task3_circuit("X")

    counts = hp.run_counts(qc, shots=SHOTS, seed=seed, p=0.0)

    print("\n--- Measurement counts (textbook order) ---")
    print(counts)
    print("Shots:", SHOTS)
    print("Seed:", seed)

    bell_counts = print_bell_results(counts, SHOTS)

    estimate, n = hp.expectation_from_counts(counts, [2])
    se = hp.se_expectation(X_PREDICTED, n)
    zscore = hp.z_score(estimate, X_PREDICTED, se)

    print("\n--- Bob's X expectation ---")
    print(f"Predicted <X>  = {X_PREDICTED:.6f}")
    print(f"Sampled <X>    = {estimate:.6f}")
    print(f"Standard error = {se:.6f}")
    print(f"Z-score        = {zscore:.4f}")

    return {
        "counts": counts,
        "bell_counts": bell_counts,
        "estimate": estimate,
        "standard_error": se,
        "z_score": zscore,
        "seed": seed,
    }


# ---------------------------------------------------------------------
# 9. TASK 3: RUN 3 - CHECK-BIT MEASUREMENT
#    (integrated from task3_all.py / task3_run3.py)
# ---------------------------------------------------------------------

def run_check():
    """Run the check-bit measurement using the third Task 3 seed."""

    seed = TASK3_SEEDS["CHECK"]

    print("\n" + "=" * 60)
    print("RUN 3: CHECK-BIT MEASUREMENT")
    print("=" * 60)

    qc = make_task3_circuit("CHECK")

    counts = hp.run_counts(qc, shots=SHOTS, seed=seed, p=0.0)

    print("\n--- Measurement counts (textbook order) ---")
    print(counts)
    print("Shots:", SHOTS)
    print("Seed:", seed)

    bell_counts = print_bell_results(counts, SHOTS)

    check_counts = hp.marginal(counts, [2])
    n0 = check_counts.get("0", 0)
    n1 = check_counts.get("1", 0)
    fraction_zero = n0 / SHOTS
    se = hp.se_probability(1.0, SHOTS)

    print("\n--- Check-bit results ---")
    print("Outcome 0 count =", n0)
    print("Outcome 1 count =", n1)
    print(f"Fraction of 0   = {fraction_zero:.6f}")
    print("Predicted P(0)  = 1.000000")
    print(f"Standard error  = {se:.6f}")

    if n0 == SHOTS:
        print("SUCCESS: All check-bit outcomes are 0.")
    else:
        print("WARNING: Some check-bit outcomes are 1.")
        print("Investigate the circuit and simulation.")

    return {
        "counts": counts,
        "bell_counts": bell_counts,
        "check_counts": check_counts,
        "check_0": n0,
        "check_1": n1,
        "fraction_zero": fraction_zero,
        "standard_error": se,
        "seed": seed,
    }


# ---------------------------------------------------------------------
# 10. TASK 3: RUN THE THREE MEASUREMENTS
#     (original skeleton function)
# ---------------------------------------------------------------------

def sampled_run():
    """Run the Z, X and check-bit simulations at SHOTS using fixed seeds."""

    print("\n" + "=" * 68)
    print("TASK 3: SAMPLED TELEPORTATION RUNS")
    print("=" * 68)

    results = {
        "Z": run_z(),
        "X": run_x(),
        "CHECK": run_check(),
    }
    return results


# ---------------------------------------------------------------------
# 11. TASK 3: ERROR AGAINST NUMBER OF SHOTS
#     (integrated from task3_all.py)
# ---------------------------------------------------------------------

def error_against_N():
    """Run N=100, 1000, 10000 and save the sampling-error graph."""

    print("\n" + "=" * 60)
    print("ERROR AGAINST N: BOB'S Z EXPECTATION")
    print("=" * 60)

    N_values = [100, 1000, 10000]
    seeds = [
        TASK3_SEEDS["N=100"],
        TASK3_SEEDS["N=1000"],
        TASK3_SEEDS["N=10000"],
    ]

    errors = []
    standard_errors = []
    result_rows = []

    print(f"Predicted <Z> = {Z_PREDICTED:.8f}")

    for N, seed in zip(N_values, seeds):
        qc = make_task3_circuit("Z")
        counts = hp.run_counts(qc, shots=N, seed=seed, p=0.0)

        estimate, n = hp.expectation_from_counts(counts, [2])
        error = abs(estimate - Z_PREDICTED)
        se = hp.se_expectation(Z_PREDICTED, n)
        zscore = hp.z_score(estimate, Z_PREDICTED, se)

        errors.append(error)
        standard_errors.append(se)

        row = {
            "shots": N,
            "seed": seed,
            "predicted_z": Z_PREDICTED,
            "sampled_z": estimate,
            "absolute_error": error,
            "standard_error": se,
            "z_score": zscore,
        }
        result_rows.append(row)

        print(f"\nN = {N}")
        print(f"Seed = {seed}")
        print(f"Sampled <Z> = {estimate:.8f}")
        print(f"Absolute error = {error:.8f}")
        print(f"Standard error = {se:.8f}")
        print(f"Z-score = {zscore:.4f}")

    # A log-scale axis cannot display an exact zero error. Such points are
    # omitted from the absolute-error curve but remain printed above.
    plotted_errors = [
        error if error > 0 else np.nan
        for error in errors
    ]

    plt.figure(figsize=(8, 5))
    plt.loglog(
        N_values,
        plotted_errors,
        marker="o",
        linewidth=2,
        label="Absolute sampling error",
    )
    plt.loglog(
        N_values,
        standard_errors,
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Theoretical standard error",
    )

    plt.xlabel("Number of shots (N)")
    plt.ylabel("Absolute error in <Z>")
    plt.title("Sampling Error vs Number of Shots")
    plt.grid(True, which="both", linestyle=":")
    plt.legend()
    plt.tight_layout()

    graph_path = OUTPUT_DIR / "task3_error_vs_N.png"
    plt.savefig(graph_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nGraph saved: {graph_path}")
    if any(error == 0 for error in errors):
        print("Note: exact-zero error point(s) are omitted from the log-scale curve.")

    return result_rows


# ---------------------------------------------------------------------
# 12. TASK 3: ORIGINAL SKELETON FUNCTION NAME
# ---------------------------------------------------------------------

def error_against_shots():
    """Original skeleton entry point for the Task 3 error-vs-shots study."""

    return error_against_N()


# ---------------------------------------------------------------------
# 13. TASK 4: CHECK-BIT CIRCUIT
#     (function retained from task4_noise.py)
# ---------------------------------------------------------------------

def build_check_circuit():
    """
    Build the Task 3 check-bit circuit for Task 4.

    Classical bits:
        c0 = m0 (measurement of q0)
        c1 = m1 (measurement of q1)
        c2 = check bit (measurement of Bob's q2)
    """

    # This reuses the same circuit construction and corrections as Task 3.
    return make_task3_circuit("CHECK")


# ---------------------------------------------------------------------
# 14. TASK 4: NOISE STUDY
#     (original skeleton function; logic integrated from task4_noise.py)
# ---------------------------------------------------------------------

def noise_study():
    """Run the four required noise rates; save CSV and fidelity-vs-noise plot."""

    print("\n" + "=" * 68)
    print("TASK 4: NOISE STUDY")
    print("=" * 68)
    print(f"Student ID : {STUDENT_ID}")
    print("Family     : T - Teleportation with |Phi->")
    print(f"theta      : {THETA:.10f} rad")
    print(f"phi        : {PHI:.10f} rad")
    print(f"Shots/run  : {SHOTS}")
    print(f"Base p     : {P_ERR}")
    print("Task 4 seeds:", TASK4_SEEDS)

    if 2 * P_ERR > 1:
        raise ValueError("2*P_ERR must be <= 1 for the requested noise rates.")

    qc = build_check_circuit()


    rows = []
    print("\n--- Task 4 results ---")
    print("Fidelity = fraction of check outcomes equal to 0.")

    for run_number, (rate, seed) in enumerate(
        zip(NOISE_RATES, TASK4_SEEDS), start=1
    ):
        counts = hp.run_counts(qc, SHOTS, seed=seed, p=rate)

        # The helper returns textbook order q0 q1 q2.
        check_counts = hp.marginal(counts, [2])
        bell_counts = hp.marginal(counts, [0, 1])

        n0 = check_counts.get("0", 0)
        n1 = check_counts.get("1", 0)
        fidelity = n0 / SHOTS
        standard_error = hp.se_probability(fidelity, SHOTS)

        row = {
            "run": run_number,
            "error_rate": rate,
            "seed": seed,
            "shots": SHOTS,
            "check_0": n0,
            "check_1": n1,
            "fidelity": fidelity,
            "standard_error": standard_error,
        }
        rows.append(row)

        print(f"\nRun {run_number}")
        print(f"Error rate p = {rate:.5f}")
        print(f"Seed         = {seed}")
        print(f"Bell outcomes (m0m1): {bell_counts}")
        print(f"Check counts (0/1)  : {check_counts}")
        print(f"Check outcome 0     : {n0}/{SHOTS}")
        print(f"Estimated fidelity  : {fidelity:.6f}")
        print(f"Standard error      : {standard_error:.6f}")

    # Save numerical results as CSV.
    csv_path = OUTPUT_DIR / "task4_noise_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot fidelity against error rate with sampling standard errors.
    rates = [row["error_rate"] for row in rows]
    fidelities = [row["fidelity"] for row in rows]
    errors = [row["standard_error"] for row in rows]

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        rates,
        fidelities,
        yerr=errors,
        marker="o",
        capsize=5,
        linewidth=1.8,
        label="Sampled fidelity",
    )
    plt.xlabel("Gate error rate")
    plt.ylabel("Teleportation fidelity")
    plt.title("Task 4: Fidelity vs Gate Error Rate")
    plt.xticks(rates, [f"{rate:.3f}" for rate in rates])
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    graph_path = OUTPUT_DIR / "task4_fidelity_vs_noise.png"
    plt.savefig(graph_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n--- Saved files ---")
    print(f"Graph : {graph_path}")
    print(f"Table : {csv_path}")
    print("\nTask 4 simulation completed.")

    return rows


# ---------------------------------------------------------------------
# 15. OPTIONAL TASK-SPECIFIC ENTRY POINTS
#     The separate scripts had their own main() functions. They are
#     retained under unique names so the skeleton's main() stays intact.
# ---------------------------------------------------------------------

def task3_main():
    """Optional Task 3-only entry point."""

    print("=" * 60)
    print("EEE 6516 - TASK 3")
    print(f"Student ID: {STUDENT_ID}")
    print("Family: T - Teleportation")
    print("=" * 60)

    hp.print_environment(seed=INITIAL_SEED)
    print("\nParameters:")
    print("Theta =", THETA)
    print("Phi   =", PHI)
    print("Shots =", SHOTS)
    print("Error rate =", P_ERR)

    sampled_run()
    error_against_shots()

    print("\n" + "=" * 60)
    print("TASK 3 COMPLETED")
    print("=" * 60)


def task4_main():
    """Optional Task 4-only entry point."""

    hp.print_environment(seed=TASK4_SEEDS[0])
    return noise_study()


# ---------------------------------------------------------------------
# 16. MASTER ENTRY POINT (original skeleton main function)
# ---------------------------------------------------------------------

def main():
    """Run Tasks 1-4 in order and regenerate all report numbers and figures."""

    print("=" * 72)
    print("EEE 6516 MIDTERM - ONE-CLICK REPRODUCIBILITY RUN")
    print("=" * 72)

    hp.print_environment(seed=SEED)
    print(f"Matplotlib  {matplotlib.__version__}")

    print("\nStudent:", STUDENT_ID)
    print("Family:", FAMILY)
    print("Parameters:", PARAMS)
    print("Shots:", SHOTS)
    print("Base error rate:", P_ERR)

    # Save the two Task 2 circuit diagrams as PNG figures.
    save_task2_circuit_figures()

    print("\nTask 3 seeds:")
    for label, seed in TASK3_SEEDS.items():
        print(f"  {label}: {seed}")

    print("\nTask 4 seeds:")
    for index, seed in enumerate(TASK4_SEEDS, start=1):
        print(f"  Noise run {index}: {seed}")

    # Original skeleton functions are all called here.
    predictions()
    exact_check()
    sampled_run()
    error_against_shots()
    noise_study()

    print("\n" + "=" * 72)
    print("ALL TASKS COMPLETED")
    print("Generated files:")
    print("  task2_dynamic_circuit.png")
    print("  task2_exact_circuit.png")
    print("  task3_error_vs_N.png")
    print("  task4_fidelity_vs_noise.png")
    print("  task4_noise_results.csv")
    print("=" * 72)


if __name__ == "__main__":
    main()
