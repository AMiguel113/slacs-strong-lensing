import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy import constants as const
from astropy.io import fits
from astropy.cosmology import FlatLambdaCDM, Planck18
import astropy.constants as aconst

# Constantes físicas exactas (SI)
C_MS = const.c                               # m/s
C_KMS = const.c / 1e3                        # km/s
C_ANGSTROM_S = const.c * 1e10                # Angstrom/s
G_SI = const.G                               # m^3 / (kg s^2)
MPC_TO_M = aconst.pc.value * 1e6             # m / Mpc
KPC_TO_M = aconst.pc.value * 1e3             # m / kpc
MSUN_KG = aconst.M_sun.value                 # kg
ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)


def comoving_distance_flrw(z: float, H0: float, Om0: float) -> float:
    """Distancia comóvil chi(z) en Mpc para un universo FLRW plano (Omega_k = 0)."""
    Ode0 = 1.0 - Om0
    integrand = lambda zp: 1.0 / np.sqrt(Om0 * (1.0 + zp) ** 3 + Ode0)
    val, _ = quad(integrand, 0.0, z, epsabs=1e-12, epsrel=1e-12)
    return (C_KMS / H0) * val


def flrw_distances(z_l: float, z_s: float, H0: float, Om0: float) -> dict:
    """Calcula D_l, D_s, D_ls y D_L(z_l) en Mpc desde primeros principios."""
    chi_l = comoving_distance_flrw(z_l, H0, Om0)
    chi_s = comoving_distance_flrw(z_s, H0, Om0)

    D_l = chi_l / (1.0 + z_l)
    D_s = chi_s / (1.0 + z_s)
    D_ls = (chi_s - chi_l) / (1.0 + z_s)
    D_L_l = (1.0 + z_l) * chi_l

    return {
        "chi_l_Mpc": chi_l,
        "chi_s_Mpc": chi_s,
        "D_l_Mpc": D_l,
        "D_s_Mpc": D_s,
        "D_ls_Mpc": D_ls,
        "D_L_lens_Mpc": D_L_l,
    }


def lensing_mass_quantities(theta_E_arcsec: float, D_l_Mpc: float, D_s_Mpc: float, D_ls_Mpc: float) -> dict:
    """Calcula R_E (kpc), Sigma_crit (Msun/kpc^2) y M_tot(<theta_E) (Msun)."""
    theta_rad = theta_E_arcsec * ARCSEC_TO_RAD
    D_l_m = D_l_Mpc * MPC_TO_M
    D_s_m = D_s_Mpc * MPC_TO_M
    D_ls_m = D_ls_Mpc * MPC_TO_M

    R_E_m = D_l_m * theta_rad
    R_E_kpc = R_E_m / KPC_TO_M

    sigma_crit_kg_m2 = (C_MS**2 / (4.0 * np.pi * G_SI)) * (D_s_m / (D_l_m * D_ls_m))
    sigma_crit_msun_kpc2 = sigma_crit_kg_m2 * (KPC_TO_M**2) / MSUN_KG

    M_tot_from_sigma_kg = np.pi * (R_E_m**2) * sigma_crit_kg_m2
    M_tot_direct_kg = (C_MS**2 / (4.0 * G_SI)) * (D_l_m * D_s_m / D_ls_m) * (theta_rad**2)
    assert np.isclose(M_tot_from_sigma_kg, M_tot_direct_kg, rtol=1e-12), "Inconsistencia en M_tot."

    return {
        "R_E_kpc": float(R_E_kpc),
        "sigma_crit_kg_m2": float(sigma_crit_kg_m2),
        "sigma_crit_msun_kpc2": float(sigma_crit_msun_kpc2),
        "M_tot_Msun": float(M_tot_direct_kg / MSUN_KG),
    }


def extract_theta_E_uncertainty(best_fit: dict) -> tuple[float, float, str]:
    """Obtiene theta_E y su incertidumbre 1-sigma desde MCMC (o fallback si no existe)."""
    theta_E_best = float(best_fit["theta_E_arcsec"])
    mcmc = best_fit.get("mcmc_summary", {})

    if "theta_E_lens0" in mcmc:
        m = mcmc["theta_E_lens0"]
        err_sym = 0.5 * (float(m["err_plus"]) + float(m["err_minus"]))
        return float(m["median"]), err_sym, "MCMC (mediana y 1-sigma)"

    for key, val in mcmc.items():
        if "theta_E" in key and isinstance(val, dict) and "std" in val:
            return float(val.get("median", theta_E_best)), float(val["std"]), f"MCMC ({key})"

    if best_fit.get("theta_E_err_arcsec") is not None:
        return theta_E_best, float(best_fit["theta_E_err_arcsec"]), "MCMC (std)"

    return theta_E_best, 0.0, "PSO puntual (sin barra de error MCMC)"


def main():
    # 1. Cargar insumos de Etapas 3 y 4
    with open("data/processed/best_fit_params.json", "r", encoding="utf-8") as f:
        best_fit = json.load(f)
    with open("data/processed/calibration_params.json", "r", encoding="utf-8") as f:
        calib = json.load(f)

    ref_path = Path("data/processed/reference_values.json")
    ref_data = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else {}

    with fits.open("data/processed/lens_light_model.fits") as hdul:
        lens_light_unconv = hdul["UNCONVOLVED"].data.astype(np.float64)
        lens_light_conv = hdul["CONVOLVED"].data.astype(np.float64)

    # Redshifts de SDSS J1627-0053 (Bolton et al., 2008)
    z_l = float(ref_data.get("redshifts", {}).get("z_lens", 0.2076))
    z_s = float(ref_data.get("redshifts", {}).get("z_source", 0.5241))

    theta_E, theta_E_err, theta_src_label = extract_theta_E_uncertainty(best_fit)
    theta_E_pso = float(best_fit["theta_E_arcsec"])

    # 2. Cosmología FLRW propia vs Astropy (fiducial Planck18)
    H0_fid = float(Planck18.H0.value)
    Om0_fid = float(Planck18.Om0)
    Ode0_fid = 1.0 - Om0_fid

    dists = flrw_distances(z_l, z_s, H0_fid, Om0_fid)
    cosmo_flat_exact = FlatLambdaCDM(H0=H0_fid, Om0=Om0_fid)

    D_l_flat = cosmo_flat_exact.angular_diameter_distance(z_l).value
    D_s_flat = cosmo_flat_exact.angular_diameter_distance(z_s).value
    D_ls_flat = cosmo_flat_exact.angular_diameter_distance_z1z2(z_l, z_s).value
    D_L_flat = cosmo_flat_exact.luminosity_distance(z_l).value

    # Verificación exacta contra FlatLambdaCDM (sin radiación)
    assert np.isclose(dists["D_l_Mpc"], D_l_flat, rtol=1e-9)
    assert np.isclose(dists["D_s_Mpc"], D_s_flat, rtol=1e-9)
    assert np.isclose(dists["D_ls_Mpc"], D_ls_flat, rtol=1e-9)
    assert np.isclose(dists["D_L_lens_Mpc"], D_L_flat, rtol=1e-9)

    # Verificación contra Planck18 completo (con radiación y neutrinos: < 0.1%)
    D_l_p18 = Planck18.angular_diameter_distance(z_l).value
    D_s_p18 = Planck18.angular_diameter_distance(z_s).value
    D_ls_p18 = Planck18.angular_diameter_distance_z1z2(z_l, z_s).value
    D_L_p18 = Planck18.luminosity_distance(z_l).value

    for name, val_own, val_p18 in [
        ("D_l", dists["D_l_Mpc"], D_l_p18),
        ("D_s", dists["D_s_Mpc"], D_s_p18),
        ("D_ls", dists["D_ls_Mpc"], D_ls_p18),
        ("D_L(z_l)", dists["D_L_lens_Mpc"], D_L_p18),
    ]:
        rel_diff = abs(val_own - val_p18) / val_p18
        assert rel_diff < 1e-3, f"Diferencia > 0.1% en {name}: {100*rel_diff:.4f}%"

    naive_diff = dists["D_s_Mpc"] - dists["D_l_Mpc"]
    naive_err_pct = 100.0 * (naive_diff - dists["D_ls_Mpc"]) / dists["D_ls_Mpc"]

    print("================ 1. COSMOLOGÍA FLRW (PLANCK 2018) ================")
    print(f"Parámetros fiduciales: H0 = {H0_fid:.2f} km/s/Mpc, Om0 = {Om0_fid:.5f}, Ode0 = {Ode0_fid:.5f}")
    print(f"Redshifts: z_l = {z_l:.4f}, z_s = {z_s:.4f}")
    print(f"Distancia comóvil: chi(z_l) = {dists['chi_l_Mpc']:.2f} Mpc | chi(z_s) = {dists['chi_s_Mpc']:.2f} Mpc")
    print(f"D_l      = {dists['D_l_Mpc']:.2f} Mpc  (Astropy Planck18: {D_l_p18:.2f} Mpc)")
    print(f"D_s      = {dists['D_s_Mpc']:.2f} Mpc  (Astropy Planck18: {D_s_p18:.2f} Mpc)")
    print(f"D_ls     = {dists['D_ls_Mpc']:.2f} Mpc  (Astropy Planck18: {D_ls_p18:.2f} Mpc)")
    print(f"D_L(z_l) = {dists['D_L_lens_Mpc']:.2f} Mpc  (Astropy Planck18: {D_L_p18:.2f} Mpc)")
    print(f"Resta ingenua (D_s - D_l) = {naive_diff:.2f} Mpc -> error de {naive_err_pct:+.2f}% respecto a D_ls real.")

    # 3. Masa gravitacional total dentro de theta_E
    mass_q = lensing_mass_quantities(theta_E, dists["D_l_Mpc"], dists["D_s_Mpc"], dists["D_ls_Mpc"])
    R_E_kpc = mass_q["R_E_kpc"]
    R_E_err_kpc = R_E_kpc * (theta_E_err / theta_E) if theta_E_err > 0 else 0.0
    M_tot = mass_q["M_tot_Msun"]
    M_tot_err = M_tot * (2.0 * theta_E_err / theta_E) if theta_E_err > 0 else 0.0

    print("\n================ 2. MASA GRAVITACIONAL TOTAL (< theta_E) ================")
    print(f"theta_E usado ({theta_src_label}) = {theta_E:.4f} +/- {theta_E_err:.4f}'' (PSO: {theta_E_pso:.4f}'')")
    print(f"Radio físico de Einstein: R_E = {R_E_kpc:.3f} +/- {R_E_err_kpc:.3f} kpc")
    print(f"Densidad crítica: Sigma_crit = {mass_q['sigma_crit_msun_kpc2']:.3e} M_sun / kpc^2 "
          f"({mass_q['sigma_crit_kg_m2']:.3e} kg/m^2)")
    print(f"Masa total proyectada: M_tot(<theta_E) = ({M_tot/1e11:.3f} +/- {M_tot_err/1e11:.3f}) x 10^11 M_sun "
          f"[log10 = {np.log10(M_tot):.3f}]")

    # 4. Fotometría de la galaxia lente dentro de r <= theta_E y masa estelar M_*
    delta_pix = float(calib["pixel_scale_arcsec"])
    photflam = float(calib["photflam"])
    photplam = float(calib["photplam_A"])

    num_pix = lens_light_unconv.shape[0]
    ra_at_xy_0 = 0.5 * (num_pix - 1) * delta_pix
    dec_at_xy_0 = -0.5 * (num_pix - 1) * delta_pix
    ix, iy = np.meshgrid(np.arange(num_pix), np.arange(num_pix))
    ra_grid = ra_at_xy_0 - ix * delta_pix
    dec_grid = dec_at_xy_0 + iy * delta_pix

    # Apertura centrada en el potencial de masa SIE para coincidir exactamente con M_tot(<theta_E)
    sie = best_fit["kwargs_lens"][0]
    r_arcsec = np.hypot(ra_grid - float(sie["center_x"]), dec_grid - float(sie["center_y"]))
    aperture = r_arcsec <= theta_E

    counts_unconv = float(np.sum(lens_light_unconv[aperture]))
    counts_conv = float(np.sum(lens_light_conv[aperture]))
    counts_total_box = float(np.sum(lens_light_unconv))
    aperture_frac = counts_unconv / counts_total_box

    # Conversión de tasa de conteo (e-/s) a magnitud AB y luminosidad solar
    F_lambda = counts_unconv * photflam                        # erg s^-1 cm^-2 A^-1
    F_nu = F_lambda * (photplam**2) / C_ANGSTROM_S             # erg s^-1 cm^-2 Hz^-1
    m_AB = -2.5 * np.log10(F_nu) - 48.60

    dist_mod = 5.0 * np.log10(dists["D_L_lens_Mpc"]) + 25.0
    K_corr_F814W = 0.20                                        # Corrección-K típica elíptica a z ~ 0.21 en F814W
    M_sun_F814W_AB = 4.52                                      # Willmer (2018), ApJS 236, 47 (Tabla 3)

    M_AB_abs = m_AB - dist_mod - K_corr_F814W
    L_F814W_Lsun = 10.0 ** (-0.4 * (M_AB_abs - M_sun_F814W_AB))

    # Relaciones Masa-Luminosidad típicas en banda I para poblaciones viejas (elípticas SLACS)
    upsilon_chabrier = 2.0
    upsilon_salpeter = 3.5

    M_star_chab = upsilon_chabrier * L_F814W_Lsun
    M_star_salp = upsilon_salpeter * L_F814W_Lsun
    f_DM_chab = 1.0 - (M_star_chab / M_tot)
    f_DM_salp = 1.0 - (M_star_salp / M_tot)

    # Incertidumbre propagada de f_DM debido únicamente a Delta(theta_E)
    f_DM_chab_err = (M_star_chab / M_tot) * (M_tot_err / M_tot) if M_tot_err > 0 else 0.0
    f_DM_salp_err = (M_star_salp / M_tot) * (M_tot_err / M_tot) if M_tot_err > 0 else 0.0

    print("\n================ 3. FOTOMETRÍA, MASA ESTELAR Y f_DM (< theta_E) ================")
    print(f"Flujo lente (<theta_E): sin conv. = {counts_unconv:.2f} e-/s | conv. = {counts_conv:.2f} e-/s "
          f"(dif: {100*(counts_conv-counts_unconv)/counts_unconv:+.2f}%)")
    print(f"Fracción de luz en recorte contenida en r <= theta_E: {100*aperture_frac:.1f}%")
    print(f"F_lambda = {F_lambda:.4e} erg/(s cm^2 A) | F_nu = {F_nu:.4e} erg/(s cm^2 Hz)")
    print(f"m_AB(<theta_E) = {m_AB:.3f} mag | Módulo distancia mu = {dist_mod:.3f} mag | K(z_l) = {K_corr_F814W:.2f} mag")
    print(f"M_AB(<theta_E) = {M_AB_abs:.3f} mag | L_F814W(<theta_E) = {L_F814W_Lsun/1e10:.3f} x 10^10 L_sun")
    print(f"IMF Chabrier (Upsilon_* = {upsilon_chabrier:.1f} M_sun/L_sun): "
          f"M_* = {M_star_chab/1e11:.3f} x 10^11 M_sun -> f_DM = {100*f_DM_chab:.1f} +/- {100*f_DM_chab_err:.1f}%")
    print(f"IMF Salpeter (Upsilon_* = {upsilon_salpeter:.1f} M_sun/L_sun): "
          f"M_* = {M_star_salp/1e11:.3f} x 10^11 M_sun -> f_DM = {100*f_DM_salp:.1f} +/- {100*f_DM_salp_err:.1f}%")

    # Comparación automática contra reference_values.json si el usuario ya llenó Auger (2009)
    auger_ref = ref_data.get("auger_2009", {})
    if isinstance(auger_ref.get("log10_Mstar_chabrier"), (int, float)):
        print(f"Ref. Auger+2009 (total): log10(M*_Chab) = {auger_ref['log10_Mstar_chabrier']:.2f}, "
              f"log10(M*_Salp) = {auger_ref.get('log10_Mstar_salpeter')}")

    # 5. Guardar resultados completos en JSON para las tablas de LaTeX
    payload = {
        "target": "SDSS J1627-0053",
        "redshifts": {"z_l": z_l, "z_s": z_s},
        "cosmology_fiducial": {"name": "Planck18", "H0": H0_fid, "Om0": Om0_fid, "Ode0": Ode0_fid},
        "distances_Mpc": {
            **dists,
            "naive_Ds_minus_Dl_Mpc": float(naive_diff),
            "naive_error_pct": float(naive_err_pct),
        },
        "lensing": {
            "theta_E_arcsec": float(theta_E),
            "theta_E_err_arcsec": float(theta_E_err),
            "theta_E_source": theta_src_label,
            "R_E_kpc": float(R_E_kpc),
            "R_E_err_kpc": float(R_E_err_kpc),
            "sigma_crit_msun_kpc2": mass_q["sigma_crit_msun_kpc2"],
            "M_tot_Msun": float(M_tot),
            "M_tot_err_Msun": float(M_tot_err),
            "log10_M_tot": float(np.log10(M_tot)),
        },
        "photometry_and_stellar_mass": {
            "counts_unconv_e_s": counts_unconv,
            "counts_conv_e_s": counts_conv,
            "F_lambda_cgs": float(F_lambda),
            "F_nu_cgs": float(F_nu),
            "m_AB_aperture": float(m_AB),
            "distance_modulus": float(dist_mod),
            "K_correction_F814W": K_corr_F814W,
            "M_sun_F814W_AB": M_sun_F814W_AB,
            "M_AB_abs_aperture": float(M_AB_abs),
            "L_F814W_Lsun": float(L_F814W_Lsun),
            "chabrier": {
                "upsilon_I": upsilon_chabrier,
                "M_star_Msun": float(M_star_chab),
                "f_DM": float(f_DM_chab),
                "f_DM_err_stat": float(f_DM_chab_err),
            },
            "salpeter": {
                "upsilon_I": upsilon_salpeter,
                "M_star_Msun": float(M_star_salp),
                "f_DM": float(f_DM_salp),
                "f_DM_err_stat": float(f_DM_salp_err),
            },
        },
    }
    out_json = Path("data/processed/cosmology_mass_results.json")
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 6. Figura 2: Sensibilidad cosmológica (Panel A) y dependencia con la IMF (Panel B)
    H0_grid = np.linspace(65.0, 75.0, 120)
    Om_values = [0.25, Om0_fid, 0.40]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    labels = [r"$\Omega_m = 0.25$", rf"$\Omega_m = {Om0_fid:.3f}$ (Planck 18)", r"$\Omega_m = 0.40$"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: M_tot vs H0 y Omega_m
    ax0 = axes[0]
    for Om, col, lab in zip(Om_values, colors, labels):
        m_curve = []
        for h0 in H0_grid:
            d_tmp = flrw_distances(z_l, z_s, h0, Om)
            q_tmp = lensing_mass_quantities(theta_E, d_tmp["D_l_Mpc"], d_tmp["D_s_Mpc"], d_tmp["D_ls_Mpc"])
            m_curve.append(q_tmp["M_tot_Msun"] / 1e11)
        m_curve = np.array(m_curve)
        lw = 2.2 if np.isclose(Om, Om0_fid) else 1.5
        ls = "-" if np.isclose(Om, Om0_fid) else "--"
        ax0.plot(H0_grid, m_curve, color=col, lw=lw, ls=ls, label=lab)

        if np.isclose(Om, Om0_fid) and theta_E_err > 0:
            rel_m_err = 2.0 * theta_E_err / theta_E
            ax0.fill_between(
                H0_grid,
                m_curve * (1.0 - rel_m_err),
                m_curve * (1.0 + rel_m_err),
                color=col,
                alpha=0.18,
                label=r"Incertidumbre $1\sigma$ de $\theta_E$",
            )

    ax0.axvline(67.66, color="black", ls=":", lw=1.3, label=r"Planck 2018 ($H_0 = 67.66$)")
    ax0.axvline(73.04, color="purple", ls="-.", lw=1.3, label=r"SH0ES ($H_0 = 73.04$)")
    ax0.plot(H0_fid, M_tot / 1e11, "o", color="#d62728", markersize=6, zorder=5)

    ax0.set_xlabel(r"$H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$", fontsize=11)
    ax0.set_ylabel(r"$M_{\mathrm{tot}}(<\theta_E)\ [10^{11}\,M_\odot]$", fontsize=11)
    ax0.set_title("A. Sensibilidad cosmológica en universo FLRW plano", fontsize=11)
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8.5, loc="upper right")

    # Panel B: Fracción de materia oscura vs relación Masa-Luminosidad Upsilon_*
    ax1 = axes[1]
    ups_grid = np.linspace(1.0, 4.5, 150)
    fdm_curve = 100.0 * (1.0 - (ups_grid * L_F814W_Lsun) / M_tot)
    ax1.plot(ups_grid, fdm_curve, color="navy", lw=2.2, label=r"$f_{\mathrm{DM}} = 1 - \Upsilon_* L / M_{\mathrm{tot}}$")

    if theta_E_err > 0:
        fdm_lo = 100.0 * (1.0 - (ups_grid * L_F814W_Lsun) / (M_tot - M_tot_err))
        fdm_hi = 100.0 * (1.0 - (ups_grid * L_F814W_Lsun) / (M_tot + M_tot_err))
        ax1.fill_between(ups_grid, fdm_lo, fdm_hi, color="navy", alpha=0.18, label=r"Banda $1\sigma$ de $\theta_E$")

    ax1.axvline(upsilon_chabrier, color="teal", ls="--", lw=1.4, label=rf"IMF Chabrier ($\Upsilon_*={upsilon_chabrier:.1f}$): $f_{{\rm DM}}={100*f_DM_chab:.1f}\%$")
    ax1.axvline(upsilon_salpeter, color="darkorange", ls="-.", lw=1.4, label=rf"IMF Salpeter ($\Upsilon_*={upsilon_salpeter:.1f}$): $f_{{\rm DM}}={100*f_DM_salp:.1f}\%$")
    ax1.axhline(0.0, color="gray", ls=":", lw=1.0)

    ax1.plot(upsilon_chabrier, 100.0 * f_DM_chab, "o", color="teal", markersize=6, zorder=5)
    ax1.plot(upsilon_salpeter, 100.0 * f_DM_salp, "s", color="darkorange", markersize=6, zorder=5)

    ax1.set_xlabel(r"Relación masa-luminosidad estelar $\Upsilon_{*,I}\ [M_\odot / L_\odot]$", fontsize=11)
    ax1.set_ylabel(r"Fracción de materia oscura $f_{\mathrm{DM}}(<\theta_E)\ [\%]$", fontsize=11)
    ax1.set_title(r"B. Evidencia de materia oscura frente a la IMF", fontsize=11)
    ax1.set_xlim(1.0, 4.5)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="lower left")

    fig.suptitle("Análisis Cosmológico y Contenido de Materia Oscura — SDSS J1627-0053", fontsize=12.5, y=1.01)
    plt.tight_layout()
    fig.savefig("figures/fig2_cosmology_sensitivity.pdf", bbox_inches="tight")
    fig.savefig("figures/fig2_cosmology_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nResultados guardados en {out_json} y figuras en figures/fig2_cosmology_sensitivity.{{pdf,png}}.")


if __name__ == "__main__":
    main()
