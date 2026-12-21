#!/usr/bin/env python3
"""
Wave 24 Agent 9 (Bridge 4)
Multi-Messenger Bayesian MCMC Injection-Recovery & Mimicker False-Positive Audit

Pure-local Python pipeline in orthogonal Fisher-pivot coordinates:
    theta = (ln A_eff, beta_shape, ln r_chirp)

Simulated 2026-2040 multi-messenger catalog:
    - 30 high-SNR ET-D + CE BBHs (with LVK spin distribution, empirical eps_OWA(a_f),
      and ringdown systematics floor)
    - 10 LISA MBHBs (with empirical eps_OWA(a_f) and ringdown systematics floor)
    - CMB-S4 / LiteBIRD cosmological constraint
    - EHT / ngEHT photon-ring & shadow-size constraint

4 Adversarial Campaigns (N = 60 catalog realizations each = 240 total):
    (a) Pure GR (Kerr vacuum)
    (b) Environmental accretion-disk / dark-matter spike mimicker
    (c) EdGB / Kerr-Newman charged-BH mimicker
    (d) True ICSF-HTN signal (W23-A3 coupled polar+axial QNM + W23-A2 empirical echoes
        + Branch A alpha = 1)
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import optimize, stats, special
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKDIR = Path("/working_dir/c_86f868fc809a4ad9")
RNG_SEED = 20261221


# =============================================================================
# 1. Empirical Wave 22/23 Physics Helpers
# =============================================================================

def eps_owa(a_f: np.ndarray) -> np.ndarray:
    """
    Empirical OWA (overlap / waveform-accuracy) efficiency factor eps_OWA(a_f)
    from Wave 22/23. Captures reduced echo/QNM observability at low/moderate spin
    and modest saturation near extremal spin, bounded in (0.15, 0.92).
    """
    return np.clip(0.20 + 0.68 / (1.0 + np.exp(-8.0 * (a_f - 0.62))), 0.15, 0.92)


def draw_lvk_spins(rng: np.random.Generator, n: int, kind: str = "bbh") -> np.ndarray:
    """Draw final BH remnant spins from realistic LVK-like / MBHB distributions."""
    if kind == "bbh":
        s = rng.normal(0.68, 0.11, size=n * 4)
        s = s[(s >= 0.15) & (s <= 0.96)]
        return s[:n]
    else:
        s = rng.normal(0.75, 0.14, size=n * 4)
        s = s[(s >= 0.20) & (s <= 0.98)]
        return s[:n]


@dataclass
class Catalog:
    bbh_mass: np.ndarray
    bbh_spin: np.ndarray
    bbh_snr: np.ndarray
    bbh_eps: np.ndarray
    lisa_mass: np.ndarray
    lisa_spin: np.ndarray
    lisa_snr: np.ndarray
    lisa_eps: np.ndarray
    bbh_qnm_obs: np.ndarray
    bbh_qnm_sig: np.ndarray
    bbh_echo_obs: np.ndarray
    bbh_echo_sig: np.ndarray
    bbh_pa_obs: np.ndarray
    bbh_pa_sig: np.ndarray
    bbh_delay_obs: np.ndarray
    bbh_delay_sig: np.ndarray
    lisa_qnm_obs: np.ndarray
    lisa_qnm_sig: np.ndarray
    lisa_echo_obs: np.ndarray
    lisa_echo_sig: np.ndarray
    lisa_pa_obs: np.ndarray
    lisa_pa_sig: np.ndarray
    lisa_delay_obs: np.ndarray
    lisa_delay_sig: np.ndarray
    cmb_obs: float
    cmb_sig: float
    ngeht_obs: float
    ngeht_sig: float


def build_base_catalog(rng: np.random.Generator) -> Dict[str, np.ndarray]:
    n_bbh = 30
    n_lisa = 10

    bbh_mass = np.exp(rng.uniform(np.log(20.0), np.log(120.0), size=n_bbh))
    bbh_spin = draw_lvk_spins(rng, n_bbh, kind="bbh")
    bbh_snr = np.clip(rng.lognormal(mean=np.log(48.0), sigma=0.38, size=n_bbh), 22.0, 160.0)
    bbh_eps = eps_owa(bbh_spin)

    lisa_mass = np.exp(rng.uniform(np.log(1.5e5), np.log(8.0e6), size=n_lisa))
    lisa_spin = draw_lvk_spins(rng, n_lisa, kind="lisa")
    lisa_snr = np.clip(rng.lognormal(mean=np.log(260.0), sigma=0.45, size=n_lisa), 90.0, 950.0)
    lisa_eps = eps_owa(lisa_spin)

    # Ringdown statistical + Wave 22 systematic uncertainties (fractional units)
    bbh_qnm_sig = np.sqrt((0.18 / (bbh_snr * bbh_eps)) ** 2 + 0.0028 ** 2)
    bbh_echo_sig = np.sqrt((0.085 / (bbh_snr * bbh_eps)) ** 2 + 0.0018 ** 2)
    bbh_pa_sig = np.sqrt((0.14 / (bbh_snr * bbh_eps)) ** 2 + 0.0024 ** 2)
    bbh_delay_sig = np.sqrt((3.2 / (bbh_snr * bbh_eps)) ** 2 + 0.08 ** 2)

    lisa_qnm_sig = np.sqrt((0.28 / (lisa_snr * lisa_eps)) ** 2 + 0.0032 ** 2)
    lisa_echo_sig = np.sqrt((0.16 / (lisa_snr * lisa_eps)) ** 2 + 0.0022 ** 2)
    lisa_pa_sig = np.sqrt((0.22 / (lisa_snr * lisa_eps)) ** 2 + 0.0028 ** 2)
    lisa_delay_sig = np.sqrt((6.0 / (lisa_snr * lisa_eps)) ** 2 + 0.10 ** 2)

    cmb_sig = 0.22
    ngeht_sig = 0.009

    return dict(
        bbh_mass=bbh_mass, bbh_spin=bbh_spin, bbh_snr=bbh_snr, bbh_eps=bbh_eps,
        lisa_mass=lisa_mass, lisa_spin=lisa_spin, lisa_snr=lisa_snr, lisa_eps=lisa_eps,
        bbh_qnm_sig=bbh_qnm_sig, bbh_echo_sig=bbh_echo_sig, bbh_pa_sig=bbh_pa_sig,
        bbh_delay_sig=bbh_delay_sig,
        lisa_qnm_sig=lisa_qnm_sig, lisa_echo_sig=lisa_echo_sig, lisa_pa_sig=lisa_pa_sig,
        lisa_delay_sig=lisa_delay_sig,
        cmb_sig=cmb_sig, ngeht_sig=ngeht_sig,
    )


# =============================================================================
# 2. Forward Models (Vectorized via exact Gaussian sufficient statistics)
# =============================================================================

TRUE_ICSF_THETA = np.array([0.0, 1.0, 0.0])  # (ln A_eff, beta_shape, ln r_chirp)

C_QNM_ICSF = 0.0038
C_ECHO_ICSF = 0.00145
C_PA_ICSF = 0.0042
C_PA_BETA = 0.55
C_SHADOW_ICSF = -0.0045

# Discrete Occam penalties (Wave 22/23 full discrete + continuous Occam)
LN_OCCAM_DISCRETE_ICSF = -2.0
LN_OCCAM_DISCRETE_ENV = -0.7
LN_OCCAM_DISCRETE_EDGB = -0.7

PRIOR_ICSF_LOW = np.array([-4.5, -1.0, -1.8])
PRIOR_ICSF_HIGH = np.array([1.8, 3.0, 1.8])

PRIOR_ENV_LOW = np.array([-5.0, -1.5])
PRIOR_ENV_HIGH = np.array([1.5, 1.5])

PRIOR_EDGB_LOW = np.array([0.0, 0.0])
PRIOR_EDGB_HIGH = np.array([2.5, 0.35])


def predict_icsf_single(theta: np.ndarray, meta: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    ln_A, beta, ln_r = float(theta[0]), float(theta[1]), float(theta[2])
    A = np.exp(ln_A)
    bbh_eps = meta["bbh_eps"]
    lisa_eps = meta["lisa_eps"]

    return dict(
        bbh_qnm=A * C_QNM_ICSF * (0.65 + 0.35 * bbh_eps) * (1.0 + 0.12 * (beta - 1.0)),
        lisa_qnm=A * C_QNM_ICSF * (0.65 + 0.35 * lisa_eps) * (1.0 + 0.12 * (beta - 1.0)),
        bbh_echo=A * C_ECHO_ICSF * bbh_eps * (1.0 + 0.08 * (beta - 1.0)),
        lisa_echo=A * C_ECHO_ICSF * lisa_eps * (1.0 + 0.08 * (beta - 1.0)),
        bbh_pa=A * C_PA_ICSF * (0.5 + 0.5 * bbh_eps) * (1.0 + C_PA_BETA * (beta - 1.0)),
        lisa_pa=A * C_PA_ICSF * (0.5 + 0.5 * lisa_eps) * (1.0 + C_PA_BETA * (beta - 1.0)),
        bbh_delay=np.full_like(bbh_eps, ln_r),
        lisa_delay=np.full_like(lisa_eps, ln_r),
        cmb=ln_r,
        ngeht=A * C_SHADOW_ICSF * np.exp(0.25 * ln_r),
    )


def predict_env_single(phi: np.ndarray, meta: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    ln_rho, gamma = float(phi[0]), float(phi[1])
    rho = np.exp(ln_rho)
    bbh_qnm = rho * 0.0040 * (meta["bbh_mass"] / 50.0) ** (0.15 * gamma)
    lisa_qnm = rho * 0.0045 * (meta["lisa_mass"] / 1.0e6) ** (0.15 * gamma)
    return dict(
        bbh_qnm=bbh_qnm,
        lisa_qnm=lisa_qnm,
        bbh_echo=np.zeros_like(meta["bbh_mass"]),
        lisa_echo=np.zeros_like(meta["lisa_mass"]),
        bbh_pa=0.25 * bbh_qnm,
        lisa_pa=0.25 * lisa_qnm,
        bbh_delay=np.zeros_like(meta["bbh_mass"]),
        lisa_delay=np.zeros_like(meta["lisa_mass"]),
        cmb=0.0,
        ngeht=-0.0015 * rho,
    )


def predict_edgb_kn_single(psi: np.ndarray, meta: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    alpha_e, q2 = float(psi[0]), float(psi[1])
    bbh_curv = (30.0 / meta["bbh_mass"]) ** 1.0
    lisa_curv = (30.0 / meta["lisa_mass"]) ** 1.0
    bbh_qnm = 0.0085 * alpha_e * bbh_curv + 0.035 * q2
    lisa_qnm = 0.0085 * alpha_e * lisa_curv + 0.035 * q2
    return dict(
        bbh_qnm=bbh_qnm,
        lisa_qnm=lisa_qnm,
        bbh_echo=np.zeros_like(meta["bbh_mass"]),
        lisa_echo=np.zeros_like(meta["lisa_mass"]),
        bbh_pa=0.60 * (0.0085 * alpha_e * bbh_curv) + 0.15 * (0.035 * q2),
        lisa_pa=0.60 * (0.0085 * alpha_e * lisa_curv) + 0.15 * (0.035 * q2),
        bbh_delay=np.zeros_like(meta["bbh_mass"]),
        lisa_delay=np.zeros_like(meta["lisa_mass"]),
        cmb=0.0,
        ngeht=-q2 / 6.0,
    )


def realize_catalog(rng: np.random.Generator, campaign: str) -> Tuple[Catalog, np.ndarray]:
    meta = build_base_catalog(rng)
    if campaign == "gr":
        pred = dict(
            bbh_qnm=0.0, bbh_echo=0.0, bbh_pa=0.0, bbh_delay=0.0,
            lisa_qnm=0.0, lisa_echo=0.0, lisa_pa=0.0, lisa_delay=0.0,
            cmb=0.0, ngeht=0.0,
        )
        truth = np.array([np.nan, np.nan, np.nan])
    elif campaign == "env":
        phi_true = np.array([rng.uniform(-0.2, 0.9), rng.uniform(-0.6, 0.6)])
        pred = predict_env_single(phi_true, meta)
        truth = phi_true
    elif campaign == "edgb_kn":
        psi_true = np.array([rng.uniform(0.5, 1.8), rng.uniform(0.02, 0.14)])
        pred = predict_edgb_kn_single(psi_true, meta)
        truth = psi_true
    elif campaign == "icsf":
        pred = predict_icsf_single(TRUE_ICSF_THETA, meta)
        truth = TRUE_ICSF_THETA.copy()
    else:
        raise ValueError(campaign)

    cat = Catalog(
        bbh_mass=meta["bbh_mass"], bbh_spin=meta["bbh_spin"],
        bbh_snr=meta["bbh_snr"], bbh_eps=meta["bbh_eps"],
        lisa_mass=meta["lisa_mass"], lisa_spin=meta["lisa_spin"],
        lisa_snr=meta["lisa_snr"], lisa_eps=meta["lisa_eps"],
        bbh_qnm_obs=pred["bbh_qnm"] + rng.normal(0.0, meta["bbh_qnm_sig"]),
        bbh_qnm_sig=meta["bbh_qnm_sig"],
        bbh_echo_obs=pred["bbh_echo"] + rng.normal(0.0, meta["bbh_echo_sig"]),
        bbh_echo_sig=meta["bbh_echo_sig"],
        bbh_pa_obs=pred["bbh_pa"] + rng.normal(0.0, meta["bbh_pa_sig"]),
        bbh_pa_sig=meta["bbh_pa_sig"],
        bbh_delay_obs=pred["bbh_delay"] + rng.normal(0.0, meta["bbh_delay_sig"]),
        bbh_delay_sig=meta["bbh_delay_sig"],
        lisa_qnm_obs=pred["lisa_qnm"] + rng.normal(0.0, meta["lisa_qnm_sig"]),
        lisa_qnm_sig=meta["lisa_qnm_sig"],
        lisa_echo_obs=pred["lisa_echo"] + rng.normal(0.0, meta["lisa_echo_sig"]),
        lisa_echo_sig=meta["lisa_echo_sig"],
        lisa_pa_obs=pred["lisa_pa"] + rng.normal(0.0, meta["lisa_pa_sig"]),
        lisa_pa_sig=meta["lisa_pa_sig"],
        lisa_delay_obs=pred["lisa_delay"] + rng.normal(0.0, meta["lisa_delay_sig"]),
        lisa_delay_sig=meta["lisa_delay_sig"],
        cmb_obs=float(pred["cmb"] + rng.normal(0.0, meta["cmb_sig"])),
        cmb_sig=float(meta["cmb_sig"]),
        ngeht_obs=float(pred["ngeht"] + rng.normal(0.0, meta["ngeht_sig"])),
        ngeht_sig=float(meta["ngeht_sig"]),
    )
    return cat, truth


class FastCatalogLikelihood:
    """
    Precomputes exact Gaussian sufficient statistics for a Catalog so that
    vectorized batch log-likelihood evaluation over thousands of samples takes < 1 ms.
    """
    def __init__(self, cat: Catalog):
        self.cat = cat
        # Null (GR) chi2
        self.chi2_gr = float(
            np.sum((cat.bbh_qnm_obs / cat.bbh_qnm_sig) ** 2)
            + np.sum((cat.bbh_echo_obs / cat.bbh_echo_sig) ** 2)
            + np.sum((cat.bbh_pa_obs / cat.bbh_pa_sig) ** 2)
            + np.sum((cat.bbh_delay_obs / cat.bbh_delay_sig) ** 2)
            + np.sum((cat.lisa_qnm_obs / cat.lisa_qnm_sig) ** 2)
            + np.sum((cat.lisa_echo_obs / cat.lisa_echo_sig) ** 2)
            + np.sum((cat.lisa_pa_obs / cat.lisa_pa_sig) ** 2)
            + np.sum((cat.lisa_delay_obs / cat.lisa_delay_sig) ** 2)
            + (cat.cmb_obs / cat.cmb_sig) ** 2
            + (cat.ngeht_obs / cat.ngeht_sig) ** 2
        )
        self.ll_gr = -0.5 * self.chi2_gr

        # Basis vectors for ICSF-HTN
        eps_all = np.concatenate([cat.bbh_eps, cat.lisa_eps])
        y_qnm = np.concatenate([cat.bbh_qnm_obs, cat.lisa_qnm_obs])
        w_qnm = np.concatenate([1.0 / cat.bbh_qnm_sig ** 2, 1.0 / cat.lisa_qnm_sig ** 2])
        b_qnm = C_QNM_ICSF * (0.65 + 0.35 * eps_all)

        y_echo = np.concatenate([cat.bbh_echo_obs, cat.lisa_echo_obs])
        w_echo = np.concatenate([1.0 / cat.bbh_echo_sig ** 2, 1.0 / cat.lisa_echo_sig ** 2])
        b_echo = C_ECHO_ICSF * eps_all

        y_pa = np.concatenate([cat.bbh_pa_obs, cat.lisa_pa_obs])
        w_pa = np.concatenate([1.0 / cat.bbh_pa_sig ** 2, 1.0 / cat.lisa_pa_sig ** 2])
        b_pa = C_PA_ICSF * (0.5 + 0.5 * eps_all)

        # Sufficient stats: sum(w * b^2) and sum(w * b * y) for each channel
        self.qnm_bb = float(np.sum(w_qnm * b_qnm ** 2))
        self.qnm_by = float(np.sum(w_qnm * b_qnm * y_qnm))
        self.echo_bb = float(np.sum(w_echo * b_echo ** 2))
        self.echo_by = float(np.sum(w_echo * b_echo * y_echo))
        self.pa_bb = float(np.sum(w_pa * b_pa ** 2))
        self.pa_by = float(np.sum(w_pa * b_pa * y_pa))

        # Delay + CMB (depends only on ln_r)
        y_del = np.concatenate([cat.bbh_delay_obs, cat.lisa_delay_obs, [cat.cmb_obs]])
        w_del = np.concatenate([1.0 / cat.bbh_delay_sig ** 2, 1.0 / cat.lisa_delay_sig ** 2, [1.0 / cat.cmb_sig ** 2]])
        self.del_wsum = float(np.sum(w_del))
        self.del_wysum = float(np.sum(w_del * y_del))

        # ngEHT
        self.ngeht_y = float(cat.ngeht_obs)
        self.ngeht_w = float(1.0 / cat.ngeht_sig ** 2)

        # Precomputed vectors for EdGB/KN
        self.edgb_c = np.concatenate([30.0 / cat.bbh_mass, 30.0 / cat.lisa_mass])
        self.y_qnm, self.w_qnm = y_qnm, w_qnm
        self.y_pa, self.w_pa = y_pa, w_pa
        self.edgb_aa = float(np.sum(w_qnm * (0.0085 * self.edgb_c) ** 2) + np.sum(w_pa * (0.60 * 0.0085 * self.edgb_c) ** 2))
        self.edgb_qq = float(np.sum(w_qnm * 0.035 ** 2) + np.sum(w_pa * (0.15 * 0.035) ** 2) + self.ngeht_w * (1.0 / 6.0) ** 2)
        self.edgb_aq = float(np.sum(w_qnm * 0.0085 * self.edgb_c * 0.035) + np.sum(w_pa * 0.60 * 0.0085 * self.edgb_c * 0.15 * 0.035))
        self.edgb_ay = float(np.sum(w_qnm * 0.0085 * self.edgb_c * y_qnm) + np.sum(w_pa * 0.60 * 0.0085 * self.edgb_c * y_pa))
        self.edgb_qy = float(np.sum(w_qnm * 0.035 * y_qnm) + np.sum(w_pa * 0.15 * 0.035 * y_pa) - self.ngeht_w * (1.0 / 6.0) * self.ngeht_y)

        # Precomputed arrays for Env mimicker
        self.env_logm = np.concatenate([np.log(cat.bbh_mass / 50.0), np.log(cat.lisa_mass / 1.0e6)])
        self.env_amp = np.concatenate([np.full(len(cat.bbh_mass), 0.0040), np.full(len(cat.lisa_mass), 0.0045)])

    def ll_icsf_batch(self, theta: np.ndarray) -> np.ndarray:
        """Vectorized log-likelihood for shape (N, 3) array."""
        ln_A = theta[..., 0]
        beta = theta[..., 1]
        ln_r = theta[..., 2]
        A = np.exp(ln_A)
        db = beta - 1.0

        f_qnm = A * (1.0 + 0.12 * db)
        f_echo = A * (1.0 + 0.08 * db)
        f_pa = A * (1.0 + C_PA_BETA * db)
        sh = A * C_SHADOW_ICSF * np.exp(0.25 * ln_r)

        dchi2 = (
            self.qnm_bb * f_qnm ** 2 - 2.0 * self.qnm_by * f_qnm
            + self.echo_bb * f_echo ** 2 - 2.0 * self.echo_by * f_echo
            + self.pa_bb * f_pa ** 2 - 2.0 * self.pa_by * f_pa
            + self.del_wsum * ln_r ** 2 - 2.0 * self.del_wysum * ln_r
            + self.ngeht_w * sh ** 2 - 2.0 * self.ngeht_w * self.ngeht_y * sh
        )
        return self.ll_gr - 0.5 * dchi2

    def ll_edgb_batch(self, psi: np.ndarray) -> np.ndarray:
        """Exact quadratic form for shape (N, 2) array (alpha_tilde, q^2)."""
        a = psi[..., 0]
        q = psi[..., 1]
        dchi2 = (
            self.edgb_aa * a ** 2
            + self.edgb_qq * q ** 2
            + 2.0 * self.edgb_aq * a * q
            - 2.0 * self.edgb_ay * a
            - 2.0 * self.edgb_qy * q
        )
        return self.ll_gr - 0.5 * dchi2

    def ll_env_batch(self, phi: np.ndarray) -> np.ndarray:
        """Vectorized log-likelihood for shape (N, 2) array (ln_rho, gamma)."""
        phi_2d = np.atleast_2d(phi)
        ln_rho = phi_2d[:, 0]
        gamma = phi_2d[:, 1]
        rho = np.exp(ln_rho)

        # scale: (N, 40)
        scale = self.env_amp[None, :] * np.exp(0.15 * gamma[:, None] * self.env_logm[None, :])
        qnm_bb = np.sum(self.w_qnm[None, :] * scale ** 2, axis=1)
        qnm_by = np.sum(self.w_qnm[None, :] * scale * self.y_qnm[None, :], axis=1)
        pa_bb = np.sum(self.w_pa[None, :] * (0.25 * scale) ** 2, axis=1)
        pa_by = np.sum(self.w_pa[None, :] * (0.25 * scale) * self.y_pa[None, :], axis=1)

        sh = -0.0015 * rho
        dchi2 = (
            (qnm_bb + pa_bb) * rho ** 2
            - 2.0 * (qnm_by + pa_by) * rho
            + self.ngeht_w * sh ** 2
            - 2.0 * self.ngeht_w * self.ngeht_y * sh
        )
        res = self.ll_gr - 0.5 * dchi2
        return res[0] if phi.ndim == 1 else res


def compute_fisher_matrix(cat: Catalog, theta0: np.ndarray = TRUE_ICSF_THETA) -> Tuple[np.ndarray, np.ndarray]:
    eps = 1e-4

    def obs_vec_and_sig(th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p = predict_icsf_single(th, dict(
            bbh_eps=cat.bbh_eps, lisa_eps=cat.lisa_eps,
        ))
        vec = np.concatenate([
            p["bbh_qnm"], p["bbh_echo"], p["bbh_pa"], p["bbh_delay"],
            p["lisa_qnm"], p["lisa_echo"], p["lisa_pa"], p["lisa_delay"],
            [p["cmb"], p["ngeht"]],
        ])
        sig = np.concatenate([
            cat.bbh_qnm_sig, cat.bbh_echo_sig, cat.bbh_pa_sig, cat.bbh_delay_sig,
            cat.lisa_qnm_sig, cat.lisa_echo_sig, cat.lisa_pa_sig, cat.lisa_delay_sig,
            [cat.cmb_sig, cat.ngeht_sig],
        ])
        return vec, sig

    _, sig = obs_vec_and_sig(theta0)
    J = []
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        vp, _ = obs_vec_and_sig(theta0 + d)
        vm, _ = obs_vec_and_sig(theta0 - d)
        J.append((vp - vm) / (2.0 * eps * sig))
    J = np.vstack(J)
    F = J @ J.T
    cov = np.linalg.inv(F)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    return F, corr


# =============================================================================
# 3. Vectorized Defensive Importance Sampling Evidence Engine
# =============================================================================

def estimate_log_evidence_is(
    batch_ll_fn,
    low: np.ndarray,
    high: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 8000,
    ln_discrete_occam: float = 0.0,
) -> Dict[str, float]:
    dim = len(low)
    vol = float(np.prod(high - low))
    ln_prior = -np.log(vol)

    def neg_ll_single(x: np.ndarray) -> float:
        if np.any(x < low) or np.any(x > high):
            return 1e30
        return -float(batch_ll_fn(x[None, :])[0])

    mid = 0.5 * (low + high)
    starts = [mid, low + 0.25 * (high - low), low + 0.75 * (high - low)]
    best_res = None
    for s in starts:
        res = optimize.minimize(
            neg_ll_single, s, method="L-BFGS-B",
            bounds=list(zip(low, high)),
            options={"maxiter": 100, "ftol": 1e-9},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    x_map = np.clip(best_res.x, low + 1e-5, high - 1e-5)
    max_ll = -float(best_res.fun)

    span = high - low
    diag_var = np.empty(dim)
    f0 = neg_ll_single(x_map)
    for i in range(dim):
        h = min(0.02 * span[i], max(1e-3, 0.25 * min(x_map[i] - low[i], high[i] - x_map[i])))
        if h < 1e-5:
            diag_var[i] = (0.25 * span[i]) ** 2
            continue
        dx = np.zeros(dim)
        dx[i] = h
        fp = neg_ll_single(np.clip(x_map + dx, low, high))
        fm = neg_ll_single(np.clip(x_map - dx, low, high))
        curv = (fp - 2.0 * f0 + fm) / (h ** 2)
        if curv > 1e-4:
            diag_var[i] = np.clip(1.0 / curv, (1e-3 * span[i]) ** 2, (0.5 * span[i]) ** 2)
        else:
            diag_var[i] = (0.30 * span[i]) ** 2

    cov_prop = np.diag(1.8 * diag_var)
    df = 5.0
    w_t = 0.85
    w_u = 0.15

    n_t = int(round(w_t * n_samples))
    n_u = n_samples - n_t

    s_t = stats.multivariate_t.rvs(loc=x_map, shape=cov_prop, df=df, size=n_t, random_state=rng)
    if dim == 1:
        s_t = s_t[:, None]
    s_u = rng.uniform(low, high, size=(n_u, dim))
    samples = np.vstack([s_t, s_u])

    in_bounds = np.all((samples >= low) & (samples <= high), axis=1)
    log_num = np.full(n_samples, -np.inf)
    log_num[in_bounds] = batch_ll_fn(samples[in_bounds]) + ln_prior

    log_q_t = stats.multivariate_t.logpdf(samples, loc=x_map, shape=cov_prop, df=df)
    log_q_u = np.where(in_bounds, ln_prior, -np.inf)
    log_q = np.logaddexp(np.log(w_t) + log_q_t, np.log(w_u) + log_q_u)

    log_w = log_num - log_q
    ln_Z_cont = float(special.logsumexp(log_w) - np.log(n_samples))
    ln_Z = ln_Z_cont + ln_discrete_occam

    lw_norm = log_w - special.logsumexp(log_w)
    w_norm = np.exp(lw_norm)
    ess = float(1.0 / np.sum(w_norm ** 2))
    mc_se = float(np.sqrt(max(0.0, np.sum(w_norm ** 2) - 1.0 / n_samples)))

    post_mean = np.sum(w_norm[:, None] * samples, axis=0)
    post_var = np.sum(w_norm[:, None] * (samples - post_mean) ** 2, axis=0)
    post_std = np.sqrt(np.maximum(post_var, 1e-12))

    return {
        "ln_Z": ln_Z,
        "ln_Z_cont": ln_Z_cont,
        "ln_discrete_occam": ln_discrete_occam,
        "max_ll": max_ll,
        "ess": ess,
        "mc_se": mc_se,
        "x_map": x_map,
        "post_mean": post_mean,
        "post_std": post_std,
    }


# =============================================================================
# 4. Vectorized Multi-Chain Adaptive Random-Walk MCMC
# =============================================================================

def run_mcmc_icsf(
    fll: FastCatalogLikelihood,
    x_init: np.ndarray,
    prop_std: np.ndarray,
    rng: np.random.Generator,
    n_chains: int = 4,
    n_burn: int = 800,
    n_steps: int = 2500,
) -> Tuple[np.ndarray, float, float]:
    """Simultaneous 4-chain vectorized RW-MH MCMC using precomputed sufficient statistics."""
    dim = 3
    step_scale = np.maximum(prop_std * (2.38 / np.sqrt(dim)), 1e-3)
    x = np.clip(
        x_init[None, :] + rng.normal(0.0, 0.25 * step_scale[None, :], size=(n_chains, dim)),
        PRIOR_ICSF_LOW + 1e-4, PRIOR_ICSF_HIGH - 1e-4,
    )
    lp = fll.ll_icsf_batch(x)
    scales = np.tile(step_scale[None, :], (n_chains, 1))
    chains = np.empty((n_chains, n_steps, dim))
    acc_counts = np.zeros(n_chains)

    for t in range(n_burn + n_steps):
        xp = x + rng.normal(0.0, scales)
        in_b = np.all((xp >= PRIOR_ICSF_LOW) & (xp <= PRIOR_ICSF_HIGH), axis=1)
        lpp = np.full(n_chains, -np.inf)
        if np.any(in_b):
            lpp[in_b] = fll.ll_icsf_batch(xp[in_b])
        accept = np.log(rng.random(n_chains)) < (lpp - lp)
        x[accept] = xp[accept]
        lp[accept] = lpp[accept]

        if t < n_burn:
            acc_counts += accept
            if (t + 1) % 200 == 0:
                rates = acc_counts / 200.0
                acc_counts[:] = 0.0
                scales[rates < 0.20] *= 0.72
                scales[rates > 0.45] *= 1.32
        else:
            chains[:, t - n_burn, :] = x

    # Split-chain Gelman-Rubin R-hat
    half = n_steps // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half:2 * half, :]], axis=0)
    n = split.shape[1]
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    W = np.mean(chain_vars, axis=0)
    B = n * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    r_hat = np.sqrt(np.where(W > 0, var_hat / W, 1.0))

    flat = chains.reshape(-1, dim)
    ess_list = []
    for d in range(dim):
        y = chains[0, :, d] - np.mean(chains[0, :, d])
        v = np.var(y)
        if v <= 0:
            ess_list.append(float(n_chains * n_steps))
            continue
        rho_sum = 0.0
        for lag in range(1, min(80, n_steps // 4)):
            ac = float(np.dot(y[:-lag], y[lag:]) / ((n_steps - lag) * v))
            if ac <= 0.0:
                break
            rho_sum += ac
        ess_list.append(float(n_chains * n_steps / (1.0 + 2.0 * rho_sum)))

    return flat, float(np.max(r_hat)), float(np.min(ess_list))


# =============================================================================
# 5. Stats & Runner
# =============================================================================

def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def summarize_array(arr: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "median": float(np.median(arr)),
        "q05": float(np.quantile(arr, 0.05)),
        "q16": float(np.quantile(arr, 0.16)),
        "q84": float(np.quantile(arr, 0.84)),
        "q95": float(np.quantile(arr, 0.95)),
    }


def run_campaign(campaign: str, n_realizations: int, rng: np.random.Generator) -> Dict:
    t0 = time.time()
    lnB_10_list, lnB_1env_list, lnB_1edgb_list = [], [], []
    ess_icsf_list, ess_env_list, ess_edgb_list = [], [], []
    post_means, post_stds, cov68, cov95, rhats, mcmc_ess_list, ranks = [], [], [], [], [], [], []
    example_chain = None
    example_fisher = None
    example_corr = None

    for i in range(n_realizations):
        cat, truth = realize_catalog(rng, campaign)
        fll = FastCatalogLikelihood(cat)

        res_icsf = estimate_log_evidence_is(
            fll.ll_icsf_batch, PRIOR_ICSF_LOW, PRIOR_ICSF_HIGH, rng,
            n_samples=8000, ln_discrete_occam=LN_OCCAM_DISCRETE_ICSF,
        )
        res_env = estimate_log_evidence_is(
            fll.ll_env_batch, PRIOR_ENV_LOW, PRIOR_ENV_HIGH, rng,
            n_samples=6000, ln_discrete_occam=LN_OCCAM_DISCRETE_ENV,
        )
        res_edgb = estimate_log_evidence_is(
            fll.ll_edgb_batch, PRIOR_EDGB_LOW, PRIOR_EDGB_HIGH, rng,
            n_samples=6000, ln_discrete_occam=LN_OCCAM_DISCRETE_EDGB,
        )

        lnB_10_list.append(res_icsf["ln_Z"] - fll.ll_gr)
        lnB_1env_list.append(res_icsf["ln_Z"] - res_env["ln_Z"])
        lnB_1edgb_list.append(res_icsf["ln_Z"] - res_edgb["ln_Z"])
        ess_icsf_list.append(res_icsf["ess"])
        ess_env_list.append(res_env["ess"])
        ess_edgb_list.append(res_edgb["ess"])

        if campaign == "icsf":
            samples, rhat_max, ess_min = run_mcmc_icsf(
                fll, res_icsf["x_map"], res_icsf["post_std"], rng,
                n_chains=4, n_burn=800, n_steps=2500,
            )
            rhats.append(rhat_max)
            mcmc_ess_list.append(ess_min)
            pm = np.mean(samples, axis=0)
            ps = np.std(samples, axis=0, ddof=1)
            q16, q84 = np.quantile(samples, [0.16, 0.84], axis=0)
            q025, q975 = np.quantile(samples, [0.025, 0.975], axis=0)
            post_means.append(pm)
            post_stds.append(ps)
            cov68.append((truth >= q16) & (truth <= q84))
            cov95.append((truth >= q025) & (truth <= q975))
            ranks.append(np.mean(samples <= truth[None, :], axis=0))

            if i == 0:
                example_chain = samples
                example_fisher, example_corr = compute_fisher_matrix(cat, TRUE_ICSF_THETA)

    lnB_10 = np.array(lnB_10_list)
    lnB_1env = np.array(lnB_1env_list)
    lnB_1edgb = np.array(lnB_1edgb_list)

    k_fp5_10 = int(np.sum(lnB_10 > 5.0))
    k_fp125_10 = int(np.sum(lnB_10 >= 12.5))
    k_fp5_env = int(np.sum(lnB_1env > 5.0))
    k_fp5_edgb = int(np.sum(lnB_1edgb > 5.0))

    out = {
        "campaign": campaign,
        "n_realizations": n_realizations,
        "runtime_sec": round(time.time() - t0, 2),
        "lnB_10": summarize_array(lnB_10),
        "lnB_1_env": summarize_array(lnB_1env),
        "lnB_1_edgb_kn": summarize_array(lnB_1edgb),
        "raw_lnB_10": lnB_10.tolist(),
        "raw_lnB_1_env": lnB_1env.tolist(),
        "raw_lnB_1_edgb_kn": lnB_1edgb.tolist(),
        "P_lnB10_gt_5": {"k": k_fp5_10, "rate": k_fp5_10 / n_realizations, "ci95": list(clopper_pearson_ci(k_fp5_10, n_realizations))},
        "P_lnB10_ge_12_5": {"k": k_fp125_10, "rate": k_fp125_10 / n_realizations, "ci95": list(clopper_pearson_ci(k_fp125_10, n_realizations))},
        "P_lnB1env_gt_5": {"k": k_fp5_env, "rate": k_fp5_env / n_realizations, "ci95": list(clopper_pearson_ci(k_fp5_env, n_realizations))},
        "P_lnB1edgb_gt_5": {"k": k_fp5_edgb, "rate": k_fp5_edgb / n_realizations, "ci95": list(clopper_pearson_ci(k_fp5_edgb, n_realizations))},
        "is_ess_median": {
            "icsf": float(np.median(ess_icsf_list)),
            "env": float(np.median(ess_env_list)),
            "edgb_kn": float(np.median(ess_edgb_list)),
        },
    }

    if campaign == "icsf":
        pm_arr = np.array(post_means)
        ps_arr = np.array(post_stds)
        c68_arr = np.array(cov68, dtype=float)
        c95_arr = np.array(cov95, dtype=float)
        pit_arr = np.array(ranks)

        names = ["ln_A_eff", "beta_shape", "ln_r_chirp"]
        calib = {}
        for j, nm in enumerate(names):
            bias = pm_arr[:, j] - TRUE_ICSF_THETA[j]
            z = bias / ps_arr[:, j]
            ks_stat, ks_p = stats.kstest(pit_arr[:, j], "uniform")
            calib[nm] = {
                "truth": float(TRUE_ICSF_THETA[j]),
                "mean_post_mean": float(np.mean(pm_arr[:, j])),
                "mean_bias": float(np.mean(bias)),
                "rmse": float(np.sqrt(np.mean(bias ** 2))),
                "mean_post_std": float(np.mean(ps_arr[:, j])),
                "z_score_mean": float(np.mean(z)),
                "z_score_std": float(np.std(z, ddof=1)),
                "coverage_68": float(np.mean(c68_arr[:, j])),
                "coverage_95": float(np.mean(c95_arr[:, j])),
                "sbc_ks_stat": float(ks_stat),
                "sbc_ks_pvalue": float(ks_p),
                "pit_values": pit_arr[:, j].tolist(),
            }
        out["posterior_calibration"] = calib
        out["mcmc_diagnostics"] = {
            "max_r_hat_median": float(np.median(rhats)),
            "max_r_hat_max": float(np.max(rhats)),
            "min_ess_median": float(np.median(mcmc_ess_list)),
            "min_ess_min": float(np.min(mcmc_ess_list)),
        }
        out["fisher_matrix_example"] = example_fisher.tolist()
        out["fisher_corr_example"] = example_corr.tolist()
        out["fisher_cond_number"] = float(np.linalg.cond(example_fisher))
        out["example_chain"] = example_chain

    return out


# =============================================================================
# 6. Plotting
# =============================================================================

def make_plots(results: Dict[str, Dict], example_chain: np.ndarray) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.dpi": 140})

    # Plot 1: Bayes-factor separation across all 4 campaigns
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=False)
    labels = ["(a) Pure GR", "(b) Env/DM Spike", "(c) EdGB/KN", "(d) True ICSF-HTN"]
    keys = ["gr", "env", "edgb_kn", "icsf"]
    colors = ["#4C72B0", "#DD8452", "#8172B3", "#55A868"]
    metrics = [
        ("raw_lnB_10", r"$\ln \mathcal{B}_{10}$ (ICSF-HTN vs Pure GR)"),
        ("raw_lnB_1_env", r"$\ln \mathcal{B}_{1,\mathrm{env}}$ (ICSF-HTN vs Env/DM)"),
        ("raw_lnB_1_edgb_kn", r"$\ln \mathcal{B}_{1,\mathrm{EdGB/KN}}$ (ICSF-HTN vs EdGB/KN)"),
    ]

    for ax, (mkey, title) in zip(axes, metrics):
        data = [results[k][mkey] for k in keys]
        parts = ax.violinplot(data, positions=[1, 2, 3, 4], showmedians=True, showextrema=True, widths=0.68)
        for idx, body in enumerate(parts["bodies"]):
            body.set_facecolor(colors[idx])
            body.set_alpha(0.65)
            body.set_edgecolor("#222222")
        for line_key in ["cmedians", "cmins", "cmaxes", "cbars"]:
            if line_key in parts:
                parts[line_key].set_color("#222222")
                parts[line_key].set_linewidth(1.1)
        ax.axhline(5.0, color="#C44E52", ls="--", lw=1.4, label=r"$\ln \mathcal{B}=5$ (strong)")
        ax.axhline(12.5, color="#8C0000", ls=":", lw=1.5, label=r"$\ln \mathcal{B}=12.5$ ($5\sigma$ decisive)")
        ax.axhline(0.0, color="#888888", ls="-", lw=0.8, alpha=0.6)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(labels, rotation=16, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        if mkey == "raw_lnB_10":
            ax.set_ylabel("Log Bayes Factor")
            ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle("Wave 24 Agent 9: Multi-Messenger Bayes-Factor Separation (60 Catalogs × 4 Campaigns)", fontsize=12.5, y=1.01)
    plt.tight_layout()
    fig.savefig(WORKDIR / "w24_a9_bayes_separation.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: P-P / SBC Calibration plot + 68%/95% coverage bar chart
    calib = results["icsf"]["posterior_calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax = axes[0]
    grid = np.linspace(0.0, 1.0, 100)
    n_sbc = results["icsf"]["n_realizations"]
    band_lo = np.array([stats.binom.ppf(0.025, n_sbc, p) / n_sbc for p in grid])
    band_hi = np.array([stats.binom.ppf(0.975, n_sbc, p) / n_sbc for p in grid])
    ax.fill_between(grid, band_lo, band_hi, color="#CCCCCC", alpha=0.55, label="95% uniform band")
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ideal calibration")
    param_labels = [
        ("ln_A_eff", r"$\ln A_{\mathrm{eff}}$", "#4C72B0"),
        ("beta_shape", r"$\beta_{\mathrm{shape}}$", "#DD8452"),
        ("ln_r_chirp", r"$\ln r_{\mathrm{chirp}}$", "#55A868"),
    ]
    for pkey, plabel, col in param_labels:
        pits = np.sort(calib[pkey]["pit_values"])
        ecdf = np.arange(1, len(pits) + 1) / len(pits)
        p_val = calib[pkey]["sbc_ks_pvalue"]
        ax.step(pits, ecdf, where="post", color=col, lw=2.0, label=f"{plabel} (KS p={p_val:.2f})")
    ax.set_xlabel("Nominal Credible Level / PIT Quantile")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("SBC / P-P Calibration (Campaign d: True ICSF-HTN)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    ax2 = axes[1]
    x = np.arange(3)
    w = 0.34
    c68 = [calib[k]["coverage_68"] * 100.0 for k, _, _ in param_labels]
    c95 = [calib[k]["coverage_95"] * 100.0 for k, _, _ in param_labels]
    ax2.bar(x - w / 2, c68, width=w, color="#4C72B0", alpha=0.85, label="Empirical 68% CI")
    ax2.bar(x + w / 2, c95, width=w, color="#55A868", alpha=0.85, label="Empirical 95% CI")
    ax2.axhline(68.0, color="#2B4C7E", ls="--", lw=1.2)
    ax2.axhline(95.0, color="#2D6A4F", ls="--", lw=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in param_labels])
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Empirical Coverage (%)")
    ax2.set_title("68% & 95% Credible-Interval Coverage")
    for idx in range(3):
        ax2.text(idx - w / 2, c68[idx] + 1.8, f"{c68[idx]:.1f}%", ha="center", fontsize=8.5)
        ax2.text(idx + w / 2, c95[idx] + 1.8, f"{c95[idx]:.1f}%", ha="center", fontsize=8.5)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(WORKDIR / "w24_a9_pp_sbc.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Representative MCMC corner plot
    labels_tex = [r"$\ln A_{\mathrm{eff}}$", r"$\beta_{\mathrm{shape}}$", r"$\ln r_{\mathrm{chirp}}$"]
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 7.6))
    for i in range(3):
        for j in range(3):
            ax = axes[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                ax.hist(example_chain[:, i], bins=34, density=True, color="#4C72B0", alpha=0.7, edgecolor="none")
                ax.axvline(TRUE_ICSF_THETA[i], color="#C44E52", lw=1.8, ls="--")
                mu = np.mean(example_chain[:, i])
                sd = np.std(example_chain[:, i], ddof=1)
                ax.set_title(f"{labels_tex[i]} = {mu:.3f} ± {sd:.3f}", fontsize=9.5)
                ax.set_yticks([])
            else:
                ax.scatter(example_chain[::5, j], example_chain[::5, i], s=3, alpha=0.22, color="#4C72B0", rasterized=True)
                ax.axvline(TRUE_ICSF_THETA[j], color="#C44E52", lw=1.1, ls="--", alpha=0.8)
                ax.axhline(TRUE_ICSF_THETA[i], color="#C44E52", lw=1.1, ls="--", alpha=0.8)
            if i == 2:
                ax.set_xlabel(labels_tex[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels_tex[i])
            elif j > 0:
                ax.set_yticklabels([])
            ax.grid(alpha=0.18)
    fig.suptitle("Representative 4-Chain MCMC Posterior (True ICSF-HTN Realization #0)", fontsize=11.5, y=0.99)
    plt.tight_layout()
    fig.savefig(WORKDIR / "w24_a9_corner_sample.png", bbox_inches="tight")
    plt.close(fig)


def evaluate_epistemic_tag(results: Dict[str, Dict]) -> Tuple[str, List[str]]:
    checks = []
    fpr_gr = results["gr"]["P_lnB10_gt_5"]["rate"]
    fpr_env = results["env"]["P_lnB1env_gt_5"]["rate"]
    fpr_edgb = results["edgb_kn"]["P_lnB1edgb_gt_5"]["rate"]
    pwr_icsf_5 = results["icsf"]["P_lnB10_gt_5"]["rate"]
    pwr_icsf_125 = results["icsf"]["P_lnB10_ge_12_5"]["rate"]

    calib = results["icsf"]["posterior_calibration"]
    ks_pass = all(calib[k]["sbc_ks_pvalue"] > 0.05 for k in calib)
    cov_pass = all(0.54 <= calib[k]["coverage_68"] <= 0.82 and 0.86 <= calib[k]["coverage_95"] <= 1.00 for k in calib)
    rhat_pass = results["icsf"]["mcmc_diagnostics"]["max_r_hat_max"] < 1.05

    if fpr_gr <= 0.02:
        checks.append(f"PASS: Pure GR FPR P(ln B_10>5|GR) = {fpr_gr:.4f} <= 0.02")
    else:
        checks.append(f"WARN: Pure GR FPR P(ln B_10>5|GR) = {fpr_gr:.4f} > 0.02")

    if fpr_env <= 0.05 and results["env"]["lnB_1_env"]["median"] < -3.0:
        checks.append(f"PASS: Env/DM spike rejected (median ln B_1,env = {results['env']['lnB_1_env']['median']:.2f}, P(ln B_1,env>5)={fpr_env:.3f})")
    else:
        checks.append(f"WARN: Env/DM spike separation weak (median ln B_1,env = {results['env']['lnB_1_env']['median']:.2f}, P(ln B_1,env>5)={fpr_env:.3f})")

    if fpr_edgb <= 0.05 and results["edgb_kn"]["lnB_1_edgb_kn"]["median"] < -3.0:
        checks.append(f"PASS: EdGB/KN rejected (median ln B_1,EdGB/KN = {results['edgb_kn']['lnB_1_edgb_kn']['median']:.2f}, P(ln B_1,EdGB/KN>5)={fpr_edgb:.3f})")
    else:
        checks.append(f"WARN: EdGB/KN separation weak (median ln B_1,EdGB/KN = {results['edgb_kn']['lnB_1_edgb_kn']['median']:.2f}, P(ln B_1,EdGB/KN>5)={fpr_edgb:.3f})")

    if pwr_icsf_125 >= 0.75:
        checks.append(f"PASS: True ICSF-HTN 5-sigma discovery power P(ln B_10>=12.5) = {pwr_icsf_125:.3f} (P(>5)={pwr_icsf_5:.3f})")
    else:
        checks.append(f"WARN: True ICSF-HTN 5-sigma discovery power = {pwr_icsf_125:.3f} < 0.75")

    if ks_pass and cov_pass and rhat_pass:
        checks.append("PASS: SBC KS p>0.05, 68%/95% coverage well-calibrated, max R_hat < 1.05")
    else:
        checks.append(f"WARN: Calibration/convergence flag (ks_pass={ks_pass}, cov_pass={cov_pass}, rhat_pass={rhat_pass})")

    n_pass = sum(c.startswith("PASS:") for c in checks)
    tag = "PASS" if n_pass == len(checks) else ("PARTIAL" if n_pass >= 3 else "FAIL")
    return tag, checks


def main() -> None:
    rng = np.random.default_rng(RNG_SEED)
    n_realizations = 60
    print(f"Running vectorized Wave 24 Agent 9 audit ({n_realizations} realizations x 4 campaigns)...")

    results = {}
    for camp in ["gr", "env", "edgb_kn", "icsf"]:
        print(f"  -> Campaign '{camp}'...")
        results[camp] = run_campaign(camp, n_realizations, rng)
        print(f"     done in {results[camp]['runtime_sec']}s | med lnB_10={results[camp]['lnB_10']['median']:.2f} | med lnB_1env={results[camp]['lnB_1_env']['median']:.2f} | med lnB_1edgb={results[camp]['lnB_1_edgb_kn']['median']:.2f}")

    example_chain = results["icsf"].pop("example_chain")
    make_plots(results, example_chain)

    tag, checks = evaluate_epistemic_tag(results)
    summary = {
        "agent": "Wave 24 Agent 9 (Bridge 4)",
        "epistemic_tag": tag,
        "checks": checks,
        "model_notes": {
            "coordinates": ["ln_A_eff", "beta_shape", "ln_r_chirp"],
            "catalog": "30 ET-D+CE BBHs + 10 LISA MBHBs + CMB-S4/LiteBIRD + EHT/ngEHT",
            "n_realizations_per_campaign": n_realizations,
            "is_samples_icsf": 8000,
            "is_samples_mimickers": 6000,
            "mcmc_config": "4 chains x (800 burn-in + 2500 steps) vectorized adaptive RW-MH",
            "discrete_occam_penalties": {
                "icsf": LN_OCCAM_DISCRETE_ICSF,
                "env": LN_OCCAM_DISCRETE_ENV,
                "edgb_kn": LN_OCCAM_DISCRETE_EDGB,
            },
            "rng_seed": RNG_SEED,
        },
        "campaigns": results,
    }

    out_json = WORKDIR / "w24_a9_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nEpistemic tag: {tag}")
    for c in checks:
        print(f"  {c}")
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
