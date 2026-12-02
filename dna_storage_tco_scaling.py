"""
dna_storage_tco_scaling.py

Reproducible engineering and economic model evaluating electrochemically
synthesized DNA on CMOS silicon as a thermodynamically stable archival tier
for frontier AI foundational models.

Models:
  1. CMOS electrode array scaling and write-cost trajectory (2026-2040).
  2. 30-year 1 PB Total Cost of Ownership (TCO) and 10% WACC NPV (Ex-Labor
     and Fully Burdened) vs. Enterprise HDD and LTO-9/10 Tape.
  3. Parallel DNA rehydration recovery latency vs. sequential LTO tape
     for multi-terabyte foundational model checkpoints.

Author: Todd R. Nelson, Ph.D., M.B.A.
"""

import numpy as np


def compute_30yr_tco_cashflows(horizon_years: int = 30, wacc: float = 0.10, include_labor: bool = False):
    """
    Computes annual cash flows (Years 0..29) for a normalized 1 PB (1,000 TB)
    enterprise archive across Enterprise HDD, LTO-9/10 Tape, and CMOS DNA.
    Parameters synchronized to enterprise cold-floor benchmarks.
    """
    years = np.arange(horizon_years)
    cf_hdd = np.zeros(horizon_years)
    cf_lto = np.zeros(horizon_years)
    cf_dna = np.zeros(horizon_years)

    cf_hdd[0] = 45_000 + 137_000
    cf_lto[0] = 36_000 + 350_000
    cf_dna[0] = 450_000 + 3_000

    hdd_power_yr = 428_890 / 30.0
    lto_power_yr = 11_353 / 30.0
    hdd_maint_yr = 822_000 / 30.0
    lto_maint_yr = 525_000 / 30.0
    dna_maint_yr = 30_000 / 30.0
    dna_read_yr = 21_000 / 30.0

    labor_legacy_yr = 185_000.0 if include_labor else 0.0
    labor_dna_yr = 1_000.0 if include_labor else 0.0

    for y in range(horizon_years):
        cf_hdd[y] += hdd_power_yr + hdd_maint_yr + labor_legacy_yr
        cf_lto[y] += lto_power_yr + lto_maint_yr + labor_legacy_yr
        cf_dna[y] += dna_maint_yr + dna_read_yr + labor_dna_yr

        if y > 0 and y % 4 == 0 and y <= 28:
            cf_hdd[y] += (45_000 + 137_000 + 100_000)
        if y > 0 and y % 5 == 0 and y <= 25:
            cf_lto[y] += (350_000 + 60_000)

    discount_factors = (1.0 + wacc) ** (-years)
    npv_hdd = float(np.sum(cf_hdd * discount_factors))
    npv_lto = float(np.sum(cf_lto * discount_factors))
    npv_dna = float(np.sum(cf_dna * discount_factors))

    return {
        "years": years,
        "cum_hdd": np.cumsum(cf_hdd),
        "cum_lto": np.cumsum(cf_lto),
        "cum_dna": np.cumsum(cf_dna),
        "npv_hdd": npv_hdd,
        "npv_lto": npv_lto,
        "npv_dna": npv_dna,
    }


def compute_parallel_recovery_hours(payload_tb: np.ndarray, n_readers: int, reader_gb_per_hr: float = 16.0, prep_hours: float = 12.0):
    """
    Models end-to-end recovery time (hours) for addressable PCR extraction and
    parallel sequencing rehydration across n_readers.
    """
    seq_hours = (payload_tb * 1000.0) / (n_readers * reader_gb_per_hr)
    egress_hours = (payload_tb * 1000.0 * 8.0) / (100.0 * 3600.0)
    return prep_hours + seq_hours + egress_hours


def compute_lto_recovery_hours(payload_tb: np.ndarray, n_drives: int = 1, mb_per_sec: float = 400.0, mount_hours: float = 0.25):
    """
    Models sequential LTO-9/10 tape recovery time (hours) across n_drives.
    """
    read_hours = (payload_tb * 1e6) / (n_drives * mb_per_sec * 3600.0)
    return mount_hours + read_hours


if __name__ == "__main__":
    for label, inc_lab in [("EX-LABOR STRESS TEST (0% Labor)", False), ("BASE CASE (100% Labor)", True)]:
        out = compute_30yr_tco_cashflows(30, 0.10, inc_lab)
        sav_nom = (1.0 - out["cum_dna"][-1] / out["cum_lto"][-1]) * 100
        sav_npv = (1.0 - out["npv_dna"] / out["npv_lto"]) * 100
        print(f"=== {label} ===")
        print(f"  30-Yr Nominal: HDD=${out['cum_hdd'][-1]/1e6:.2f}M | LTO=${out['cum_lto'][-1]/1e6:.2f}M | DNA=${out['cum_dna'][-1]/1e6:.3f}M ({sav_nom:.1f}% vs LTO)")
        print(f"  10% WACC NPV:  HDD=${out['npv_hdd']/1e6:.2f}M | LTO=${out['npv_lto']/1e6:.2f}M | DNA=${out['npv_dna']/1e6:.3f}M ({sav_npv:.1f}% vs LTO)")
