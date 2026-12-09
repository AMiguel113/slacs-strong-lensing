import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import simple_norm

from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.ImSim.image_linear_solve import ImageLinearFit
from lenstronomy.Workflow.fitting_sequence import FittingSequence
from lenstronomy.Util import param_util


def build_kwargs_params(double_sersic: bool = False) -> dict:
    """Define valores iniciales, dispersiones y cotas físicas para PSO/MCMC."""
    # --- 1. Masa de la lente: SIE + SHEAR ---
    fixed_lens = [{}, {"ra_0": 0.0, "dec_0": 0.0}]
    lens_init = [
        {"theta_E": 1.20, "e1": 0.0, "e2": 0.0, "center_x": 0.0, "center_y": 0.0},
        {"gamma1": 0.0, "gamma2": 0.0},
    ]
    lens_sigma = [
        {"theta_E": 0.15, "e1": 0.15, "e2": 0.15, "center_x": 0.05, "center_y": 0.05},
        {"gamma1": 0.05, "gamma2": 0.05},
    ]
    lens_lower = [
        {"theta_E": 0.50, "e1": -0.50, "e2": -0.50, "center_x": -0.12, "center_y": -0.12},
        {"gamma1": -0.25, "gamma2": -0.25},
    ]
    lens_upper = [
        {"theta_E": 2.00, "e1": 0.50, "e2": 0.50, "center_x": 0.12, "center_y": 0.12},
        {"gamma1": 0.25, "gamma2": 0.25},
    ]

    # --- 2. Luz de la galaxia lente: 1 o 2 Sérsic elípticos ---
    if not double_sersic:
        fixed_lens_light = [{}]
        lens_light_init = [
            {"R_sersic": 1.5, "n_sersic": 4.0, "e1": 0.0, "e2": 0.0, "center_x": 0.0, "center_y": 0.0}
        ]
        lens_light_sigma = [
            {"R_sersic": 0.5, "n_sersic": 0.8, "e1": 0.15, "e2": 0.15, "center_x": 0.05, "center_y": 0.05}
        ]
        lens_light_lower = [
            {"R_sersic": 0.1, "n_sersic": 0.5, "e1": -0.5, "e2": -0.5, "center_x": -0.35, "center_y": -0.35}
        ]
        lens_light_upper = [
            {"R_sersic": 8.0, "n_sersic": 7.0, "e1": 0.5, "e2": 0.5, "center_x": 0.35, "center_y": 0.35}
        ]
    else:
        fixed_lens_light = [{}, {}]
        lens_light_init = [
            {"R_sersic": 0.4, "n_sersic": 2.5, "e1": 0.0, "e2": 0.0, "center_x": 0.0, "center_y": 0.0},
            {"R_sersic": 2.2, "n_sersic": 4.0, "e1": 0.0, "e2": 0.0, "center_x": 0.0, "center_y": 0.0},
        ]
        lens_light_sigma = [
            {"R_sersic": 0.2, "n_sersic": 0.8, "e1": 0.15, "e2": 0.15, "center_x": 0.05, "center_y": 0.05},
            {"R_sersic": 0.6, "n_sersic": 0.8, "e1": 0.15, "e2": 0.15, "center_x": 0.05, "center_y": 0.05},
        ]
        lens_light_lower = [
            {"R_sersic": 0.05, "n_sersic": 0.5, "e1": -0.5, "e2": -0.5, "center_x": -0.35, "center_y": -0.35},
            {"R_sersic": 0.50, "n_sersic": 0.5, "e1": -0.5, "e2": -0.5, "center_x": -0.35, "center_y": -0.35},
        ]
        lens_light_upper = [
            {"R_sersic": 2.0, "n_sersic": 6.0, "e1": 0.5, "e2": 0.5, "center_x": 0.35, "center_y": 0.35},
            {"R_sersic": 10.0, "n_sersic": 7.0, "e1": 0.5, "e2": 0.5, "center_x": 0.35, "center_y": 0.35},
        ]

    # --- 3. Luz de la galaxia fuente: Sérsic elíptico ---
    fixed_source = [{}]
    source_init = [
        {"R_sersic": 0.20, "n_sersic": 1.5, "e1": 0.0, "e2": 0.0, "center_x": 0.0, "center_y": 0.0}
    ]
    source_sigma = [
        {"R_sersic": 0.10, "n_sersic": 0.5, "e1": 0.20, "e2": 0.20, "center_x": 0.15, "center_y": 0.15}
    ]
    source_lower = [
        {"R_sersic": 0.02, "n_sersic": 0.3, "e1": -0.6, "e2": -0.6, "center_x": -0.8, "center_y": -0.8}
    ]
    source_upper = [
        {"R_sersic": 1.50, "n_sersic": 5.0, "e1": 0.6, "e2": 0.6, "center_x": 0.8, "center_y": 0.8}
    ]

    return {
        "lens_model": [lens_init, lens_sigma, fixed_lens, lens_lower, lens_upper],
        "source_model": [source_init, source_sigma, fixed_source, source_lower, source_upper],
        "lens_light_model": [
            lens_light_init,
            lens_light_sigma,
            fixed_lens_light,
            lens_light_lower,
            lens_light_upper,
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Etapa 4: Modelado de lente en lenstronomy.")
    parser.add_argument(
        "--double-sersic",
        action="store_true",
        help="Usa dos perfiles Sérsic concéntricos para la luz de la galaxia lente.",
    )
    parser.add_argument(
        "--run-mcmc",
        action="store_true",
        help="Ejecuta MCMC (emcee) tras el PSO para estimar incertidumbres 1-sigma.",
    )
    parser.add_argument("--n-particles", type=int, default=100, help="Partículas PSO (default: 100).")
    parser.add_argument("--n-iterations", type=int, default=150, help="Iteraciones PSO (default: 150).")
    args = parser.parse_args()

    # 1. Cargar insumos calibrados de la Etapa 3
    data_img = fits.getdata("data/processed/cutout_j1627_clean.fits").astype(np.float64)
    psf_kernel = fits.getdata("data/processed/psf_j1627.fits").astype(np.float64)
    mask = fits.getdata("data/processed/mask_j1627.fits").astype(np.float64)

    with open("data/processed/calibration_params.json", "r", encoding="utf-8") as f:
        calib = json.load(f)

    delta_pix = float(calib["pixel_scale_arcsec"])
    background_rms = float(calib["background_rms_e_s"])
    exptime = float(calib["exptime_s"])
    num_pix = data_img.shape[0]

    # Sistema de coordenadas angulares centrado en (0'', 0''), Norte arriba, Este a la izquierda
    transform_pix2angle = np.array([[-delta_pix, 0.0], [0.0, delta_pix]])
    ra_at_xy_0 = 0.5 * (num_pix - 1) * delta_pix
    dec_at_xy_0 = -0.5 * (num_pix - 1) * delta_pix

    kwargs_data = {
        "image_data": data_img,
        "background_rms": background_rms,
        "exposure_time": exptime,
        "ra_at_xy_0": ra_at_xy_0,
        "dec_at_xy_0": dec_at_xy_0,
        "transform_pix2angle": transform_pix2angle,
    }
    kwargs_psf = {
        "psf_type": "PIXEL",
        "kernel_point_source": psf_kernel,
    }
    kwargs_numerics = {
        "supersampling_factor": 2,
        "supersampling_convolution": False,
    }

    lens_light_list = ["SERSIC_ELLIPSE", "SERSIC_ELLIPSE"] if args.double_sersic else ["SERSIC_ELLIPSE"]
    kwargs_model = {
        "lens_model_list": ["SIE", "SHEAR"],
        "lens_light_model_list": lens_light_list,
        "source_light_model_list": ["SERSIC_ELLIPSE"],
    }

    kwargs_constraints = {"linear_solver": True}
    if args.double_sersic:
        kwargs_constraints["joint_lens_light_with_lens_light"] = [
            [0, 1, ["center_x", "center_y"]]
        ]

    kwargs_likelihood = {
        "check_bounds": True,
        "image_likelihood_mask_list": [mask],
    }

    multi_band_list = [[kwargs_data, kwargs_psf, kwargs_numerics]]
    kwargs_data_joint = {
        "multi_band_list": multi_band_list,
        "multi_band_type": "single-band",
    }
    kwargs_params = build_kwargs_params(double_sersic=args.double_sersic)

    # 2. Secuencia de ajuste: PSO (+ MCMC opcional)
    fitting_kwargs_list = [
        [
            "PSO",
            {
                "sigma_scale": 1.0,
                "n_particles": args.n_particles,
                "n_iterations": args.n_iterations,
            },
        ]
    ]
    if args.run_mcmc:
        fitting_kwargs_list.append(
            [
                "MCMC",
                {
                    "n_burn": 100,
                    "n_run": 250,
                    "n_walkers": 48,
                    "sigma_scale": 0.1,
                },
            ]
        )

    print(f"Iniciando ajuste en lenstronomy (double_sersic={args.double_sersic}, mcmc={args.run_mcmc})...")
    fitting_seq = FittingSequence(
        kwargs_data_joint,
        kwargs_model,
        kwargs_constraints,
        kwargs_likelihood,
        kwargs_params,
    )
    chain_list = fitting_seq.fit_sequence(fitting_kwargs_list)
    kwargs_result = fitting_seq.best_fit(bijective=False)

    # 3. Resolver amplitudes lineales y reconstruir componentes del modelo
    data_class = ImageData(**kwargs_data)
    psf_class = PSF(**kwargs_psf)
    lens_model_class = LensModel(kwargs_model["lens_model_list"])
    source_model_class = LightModel(kwargs_model["source_light_model_list"])
    lens_light_model_class = LightModel(kwargs_model["lens_light_model_list"])

    image_linear_fit = ImageLinearFit(
        data_class=data_class,
        psf_class=psf_class,
        lens_model_class=lens_model_class,
        source_model_class=source_model_class,
        lens_light_model_class=lens_light_model_class,
        kwargs_numerics=kwargs_numerics,
        likelihood_mask=mask,
    )

    kwargs_lens = kwargs_result["kwargs_lens"]
    kwargs_source = kwargs_result["kwargs_source"]
    kwargs_lens_light = kwargs_result["kwargs_lens_light"]

    model_2d, _, _, param_lin = image_linear_fit.image_linear_solve(
        kwargs_lens=kwargs_lens,
        kwargs_source=kwargs_source,
        kwargs_lens_light=kwargs_lens_light,
        inv_bool=False,
    )

    # Poblar explícitamente las amplitudes lineales y verificar consistencia numérica
    idx_lin = 0
    for comp in kwargs_source:
        comp["amp"] = float(param_lin[idx_lin])
        idx_lin += 1
    for comp in kwargs_lens_light:
        comp["amp"] = float(param_lin[idx_lin])
        idx_lin += 1

    model_check = image_linear_fit.image(kwargs_lens, kwargs_source, kwargs_lens_light)
    valid = mask > 0
    assert np.allclose(model_2d[valid], model_check[valid], rtol=1e-4, atol=1e-5), "Discrepancia en amplitudes lineales."
    model_2d = model_check

    # Separar luz pura de la lente (convolucionada y sin convolucionar) para la Etapa 5
    lens_light_conv = image_linear_fit.image(
        kwargs_lens, kwargs_source, kwargs_lens_light,
        source_add=False, lens_light_add=True, unconvolved=False,
    )
    lens_light_unconv = image_linear_fit.image(
        kwargs_lens, kwargs_source, kwargs_lens_light,
        source_add=False, lens_light_add=True, unconvolved=True,
    )

    # 4. Métricas de bondad de ajuste y parámetros físicos
    sigma_2d = np.sqrt(data_class.C_D)
    norm_residuals = (data_img - model_2d) / sigma_2d
    valid = mask > 0

    n_nonlinear = fitting_seq.param_class.num_param()[0]
    n_total_params = int(n_nonlinear + len(param_lin))
    dof = int(np.sum(valid)) - n_total_params
    chi2_val = float(np.sum(norm_residuals[valid] ** 2))
    chi2_red = chi2_val / dof

    sie = kwargs_lens[0]
    shear = kwargs_lens[1]
    phi_rad, q_mass = param_util.ellipticity2phi_q(sie["e1"], sie["e2"])
    phi_deg = float(np.degrees(phi_rad))
    gamma_ext = float(np.hypot(shear["gamma1"], shear["gamma2"]))
    theta_E = float(sie["theta_E"])

    # Extraer incertidumbre MCMC si se ejecutó
    mcmc_summary = {}
    if args.run_mcmc:
        _, samples_mcmc, param_mcmc, _ = chain_list[-1]
        for pname in ["theta_E_lens0", "e1_lens0", "e2_lens0", "gamma1_lens1", "gamma2_lens1"]:
            if pname in param_mcmc:
                col = samples_mcmc[:, param_mcmc.index(pname)]
                p16, p50, p84 = np.percentile(col, [16, 50, 84])
                mcmc_summary[pname] = {
                    "median": float(p50),
                    "err_minus": float(p50 - p16),
                    "err_plus": float(p84 - p50),
                    "std": float(np.std(col)),
                }

    theta_E_ref = 1.21
    rel_err_pct = 100.0 * (theta_E - theta_E_ref) / theta_E_ref

    print("\n================ RESULTADOS DEL AJUSTE (SDSS J1627-0053) ================")
    print(f"Modelo luz lente: {'2 x SERSIC_ELLIPSE' if args.double_sersic else '1 x SERSIC_ELLIPSE'}")
    print(f"Píxeles válidos: {int(np.sum(valid))} | Parámetros: {n_total_params} | dof: {dof}")
    print(f"chi2 = {chi2_val:.2f} | chi2 reducido = {chi2_red:.3f}")
    print(f"theta_E = {theta_E:.4f}'' (Ref. Bolton+2008: {theta_E_ref:.2f}'', dif: {rel_err_pct:+.2f}%)")
    if "theta_E_lens0" in mcmc_summary:
        m = mcmc_summary["theta_E_lens0"]
        print(f"theta_E (MCMC) = {m['median']:.4f} +{m['err_plus']:.4f} / -{m['err_minus']:.4f}''")
    print(f"Relación de ejes masa (q_SIE) = {q_mass:.3f} | Ángulo phi = {phi_deg:.1f} deg")
    print(f"Centro masa SIE = ({sie['center_x']:+.4f}'', {sie['center_y']:+.4f}'')")
    print(f"Shear externo |gamma| = {gamma_ext:.4f} (g1={shear['gamma1']:+.4f}, g2={shear['gamma2']:+.4f})")
    print(f"Luz lente [0]: R_eff = {kwargs_lens_light[0]['R_sersic']:.3f}'', n = {kwargs_lens_light[0]['n_sersic']:.2f}")
    print(f"Fuente:        R_eff = {kwargs_source[0]['R_sersic']:.3f}'', n = {kwargs_source[0]['n_sersic']:.2f}")

    # 5. Guardar parámetros y modelos de luz de la lente
    results_payload = {
        "double_sersic": args.double_sersic,
        "run_mcmc": args.run_mcmc,
        "chi2": chi2_val,
        "dof": dof,
        "chi2_reduced": chi2_red,
        "theta_E_arcsec": theta_E,
        "theta_E_err_arcsec": mcmc_summary.get("theta_E_lens0", {}).get("std", None),
        "q_mass": float(q_mass),
        "phi_mass_deg": phi_deg,
        "gamma_ext": gamma_ext,
        "kwargs_lens": kwargs_lens,
        "kwargs_lens_light": kwargs_lens_light,
        "kwargs_source": kwargs_source,
        "mcmc_summary": mcmc_summary,
    }
    with open("data/processed/best_fit_params.json", "w", encoding="utf-8") as f:
        json.dump(
            results_payload,
            f,
            indent=2,
            default=lambda x: float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else x.tolist(),
        )

    hdul_out = fits.HDUList(
        [
            fits.PrimaryHDU(data=lens_light_unconv),
            fits.ImageHDU(data=lens_light_conv, name="CONVOLVED"),
            fits.ImageHDU(data=model_2d, name="TOTAL_MODEL"),
            fits.ImageHDU(data=norm_residuals, name="NORM_RESID"),
        ]
    )
    hdul_out[0].header["EXTNAME"] = "UNCONVOLVED"
    hdul_out[0].header["PIXSCALE"] = (delta_pix, "Pixel scale (arcsec/px)")
    hdul_out[0].header["THETA_E"] = (theta_E, "Best-fit Einstein radius (arcsec)")
    hdul_out.writeto("data/processed/lens_light_model.fits", overwrite=True)

    # 6. Figura 1 (Panel de 4 cuadros: Datos, Modelo+Críticas, Residuales, Fuente+Cáusticas)
    lens_ext = LensModelExtensions(lens_model_class)
    ra_crit_list, dec_crit_list, ra_caustic_list, dec_caustic_list = (
        lens_ext.critical_curve_caustics(kwargs_lens, compute_window=3.6, grid_scale=0.02)
    )

    # Reconstruir brillo superficial de la fuente en plano beta (2'' x 2'')
    half_src = 0.9
    src_grid = np.linspace(-half_src, half_src, 200)
    # RA decrece de izquierda a derecha (Este izquierda)
    ra_s, dec_s = np.meshgrid(src_grid[::-1], src_grid)
    source_img = source_model_class.surface_brightness(ra_s, dec_s, kwargs_source)

    half_fov = 0.5 * num_pix * delta_pix
    extent_img = [half_fov, -half_fov, -half_fov, half_fov]
    extent_src = [half_src, -half_src, -half_src, half_src]

    norm_img = simple_norm(np.maximum(data_img, 0.0), stretch="asinh", percent=99.5)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))

    # Panel A: Datos observados HST
    im0 = axes[0, 0].imshow(data_img, origin="lower", cmap="inferno", norm=norm_img, extent=extent_img)
    axes[0, 0].set_title("A. Datos HST ACS/WFC (F814W)")
    axes[0, 0].set_xlabel(r"$\Delta \alpha$ ['']")
    axes[0, 0].set_ylabel(r"$\Delta \delta$ ['']")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04, label=r"e$^-$/s")

    # Panel B: Modelo reconstruido + curvas críticas
    im1 = axes[0, 1].imshow(model_2d, origin="lower", cmap="inferno", norm=norm_img, extent=extent_img)
    for rc, dc in zip(ra_crit_list, dec_crit_list):
        axes[0, 1].plot(rc, dc, color="cyan", lw=1.1, alpha=0.9)
    axes[0, 1].set_title(rf"B. Modelo SIE+Shear+Sérsic ($\theta_E = {theta_E:.3f}''$)")
    axes[0, 1].set_xlabel(r"$\Delta \alpha$ ['']")
    axes[0, 1].set_ylabel(r"$\Delta \delta$ ['']")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04, label=r"e$^-$/s")

    # Panel C: Residuales normalizados (enmascarando píxeles de CR con NaN para limpieza visual)
    resid_vis = np.where(valid, norm_residuals, np.nan)
    cmap_res = plt.cm.RdBu_r.copy()
    cmap_res.set_bad(color="0.75")
    im2 = axes[1, 0].imshow(resid_vis, origin="lower", cmap=cmap_res, vmin=-5, vmax=5, extent=extent_img)
    axes[1, 0].set_title(rf"C. Residuales normalizados ($\chi^2_\nu = {chi2_red:.2f}$)")
    axes[1, 0].set_xlabel(r"$\Delta \alpha$ ['']")
    axes[1, 0].set_ylabel(r"$\Delta \delta$ ['']")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04, label=r"$(I_{\rm obs} - I_{\rm mod})/\sigma$")

    # Panel D: Galaxia fuente reconstruida + cáusticas
    norm_src = simple_norm(np.maximum(source_img, 0.0), stretch="asinh", percent=99.8)
    im3 = axes[1, 1].imshow(source_img, origin="lower", cmap="magma", norm=norm_src, extent=extent_src)
    for rca, dca in zip(ra_caustic_list, dec_caustic_list):
        axes[1, 1].plot(rca, dca, color="lime", lw=1.1, alpha=0.9)
    axes[1, 1].set_xlim(half_src, -half_src)
    axes[1, 1].set_ylim(-half_src, half_src)
    axes[1, 1].set_title("D. Fuente reconstruida y cáusticas (plano $\\vec{\\beta}$)")
    axes[1, 1].set_xlabel(r"$\beta_x$ ['']")
    axes[1, 1].set_ylabel(r"$\beta_y$ ['']")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04, label="Brillo relativo")

    fig.suptitle("Modelado de Lente Gravitacional Fuerte — SDSS J1627-0053", fontsize=13, y=0.99)
    plt.tight_layout()
    fig.savefig("figures/fig1_lens_model.pdf", bbox_inches="tight")
    fig.savefig("figures/fig1_lens_model.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nGráficas guardadas en figures/fig1_lens_model.{pdf,png} y resultados en data/processed/.")


if __name__ == "__main__":
    main()
