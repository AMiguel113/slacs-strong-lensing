import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import (
    maximum_filter,
    median_filter,
    shift,
    center_of_mass,
    binary_dilation,
)
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from astropy.visualization import simple_norm


def measure_sky(sci_data: np.ndarray, x_lens: float, y_lens: float) -> tuple[float, float]:
    """Mide mediana y sigma_bkg en un anillo cuadrado amplio alrededor de la lente."""
    ny, nx = sci_data.shape
    half_outer = 250
    half_inner = 60

    x0, x1 = max(0, int(x_lens) - half_outer), min(nx, int(x_lens) + half_outer)
    y0, y1 = max(0, int(y_lens) - half_outer), min(ny, int(y_lens) + half_outer)

    patch = sci_data[y0:y1, x0:x1].copy()
    yy, xx = np.ogrid[y0:y1, x0:x1]
    outside_lens = (np.abs(xx - x_lens) > half_inner) | (np.abs(yy - y_lens) > half_inner)
    valid = outside_lens & np.isfinite(patch) & (patch != 0.0)

    _, sky_median, sky_std = sigma_clipped_stats(patch[valid], sigma=3.0, maxiters=5)
    return float(sky_median), float(sky_std)


def find_star_candidates(
    sci_data: np.ndarray,
    x_lens: float,
    y_lens: float,
    sky_median: float,
    sky_std: float,
    psf_size: int = 31,
) -> list[dict]:
    """Detecta y clasifica estrellas aisladas y no saturadas en el campo HST."""
    half = psf_size // 2
    margin = half + 15
    ny, nx = sci_data.shape

    # Máximos locales en ventanas de 15x15 píxeles
    local_max = (sci_data == maximum_filter(sci_data, size=15)) & np.isfinite(sci_data)
    peaks_y, peaks_x = np.where(local_max & (sci_data > sky_median + 40.0 * sky_std))

    # Ordenar por flujo pico descendente y limitar búsqueda a los 600 picos principales
    peak_vals = sci_data[peaks_y, peaks_x]
    order = np.argsort(peak_vals)[::-1][:600]

    yy_s, xx_s = np.mgrid[0:psf_size, 0:psf_size]
    rr_s = np.hypot(xx_s - half, yy_s - half)
    border_mask = rr_s >= (half - 3)
    annulus_mask = (rr_s >= 6.0) & (rr_s <= (half - 1))

    candidates = []
    for idx in order:
        y, x = int(peaks_y[idx]), int(peaks_x[idx])

        # Evitar bordes de imagen y la propia galaxia lente
        if x < margin or x >= nx - margin or y < margin or y >= ny - margin:
            continue
        dist_lens = float(np.hypot(x - x_lens, y - y_lens))
        if dist_lens < 100.0:
            continue

        stamp = sci_data[y - half : y + half + 1, x - half : x + half + 1]
        if not np.all(np.isfinite(stamp)) or np.any(stamp == 0.0):
            continue

        _, loc_med, _ = sigma_clipped_stats(stamp[border_mask], sigma=3.0, maxiters=5)
        s_sub = stamp - loc_med
        peak_sub = float(s_sub[half, half])

        # Descartar fuentes muy débiles o saturadas (meseta plana o pico extremo)
        if peak_sub < 50.0 * sky_std or peak_sub > 180.0:
            continue
        if np.sum(s_sub > 0.92 * peak_sub) >= 4:
            continue

        # Aislamiento: sin vecinos ni rayos cósmicos brillantes en el anillo exterior
        if np.max(s_sub[annulus_mask]) > 0.08 * peak_sub:
            continue

        # Segundo momento en núcleo de 9x9 para distinguir estrellas de rayos cósmicos/galaxias
        c0, c1 = half - 4, half + 5
        core = s_sub[c0:c1, c0:c1]
        w = np.where(core > 0.05 * peak_sub, core, 0.0)
        w_sum = np.sum(w)
        if w_sum <= 0:
            continue

        yc_arr, xc_arr = np.mgrid[0:9, 0:9]
        xc = np.sum(w * xc_arr) / w_sum
        yc = np.sum(w * yc_arr) / w_sum
        mxx = np.sum(w * (xc_arr - xc) ** 2) / w_sum
        myy = np.sum(w * (yc_arr - yc) ** 2) / w_sum
        mxy = np.sum(w * (xc_arr - xc) * (yc_arr - yc)) / w_sum

        sigma_eff = np.sqrt(0.5 * (mxx + myy))
        fwhm_px = 2.35482 * sigma_eff
        ellip = np.hypot(mxx - myy, 2.0 * mxy) / (mxx + myy + 1e-12)

        # Rango físico esperado para estrellas HST ACS/WFC F814W
        if not (1.6 <= fwhm_px <= 3.2) or ellip > 0.25:
            continue

        # Puntaje: priorizar buena S/N, circularidad, FWHM ~ 2.1 px y cercanía a la lente
        score = (
            np.log10(peak_sub / sky_std)
            - 2.0 * abs(fwhm_px - 2.1)
            - 4.0 * ellip
            - 0.0005 * dist_lens
        )
        candidates.append(
            {
                "x": x,
                "y": y,
                "peak": peak_sub,
                "snr": peak_sub / sky_std,
                "fwhm_px": float(fwhm_px),
                "ellip": float(ellip),
                "dist_lens_px": dist_lens,
                "score": float(score),
                "stamp_raw": s_sub,
            }
        )

    candidates.sort(key=lambda d: d["score"], reverse=True)
    return candidates


def extract_centered_psf(sci_data: np.ndarray, x: int, y: int, psf_size: int = 31) -> np.ndarray:
    """Extrae recorte impar, resta cielo local, recentra a nivel sub-píxel y normaliza."""
    pad = 2
    ext_size = psf_size + 2 * pad
    ext_half = ext_size // 2

    stamp_ext = sci_data[y - ext_half : y + ext_half + 1, x - ext_half : x + ext_half + 1].copy()

    # Sustracción de cielo local en los bordes de la ventana extendida
    yy, xx = np.mgrid[0:ext_size, 0:ext_size]
    rr = np.hypot(xx - ext_half, yy - ext_half)
    _, loc_med, _ = sigma_clipped_stats(stamp_ext[rr >= ext_half - 3], sigma=3.0, maxiters=5)
    stamp_ext -= loc_med

    # Centroide fino sobre la región central 7x7 por encima del 10% del pico
    c_half = 3
    core = stamp_ext[
        ext_half - c_half : ext_half + c_half + 1,
        ext_half - c_half : ext_half + c_half + 1,
    ]
    core_w = np.maximum(core - 0.1 * np.max(core), 0.0)
    dy_c, dx_c = center_of_mass(core_w)
    shift_y = c_half - dy_c
    shift_x = c_half - dx_c

    # Desplazamiento sub-píxel con interpolación spline cúbica
    shifted = shift(stamp_ext, shift=(shift_y, shift_x), order=3, mode="constant", cval=0.0)
    psf = shifted[pad:-pad, pad:-pad]

    # Eliminar fluctuaciones negativas en las esquinas y normalizar a suma unitaria
    psf = np.maximum(psf, 0.0)
    psf /= np.sum(psf)
    return psf


def build_cosmic_ray_mask(
    cutout_clean: np.ndarray,
    sky_std: float,
    safe_radius_px: float = 29.0,
    core_radius_px: float = 10.0,
) -> np.ndarray:
    """Construye máscara para lenstronomy (1=incluir, 0=enmascarar) aislando rayos cósmicos interiores y periféricos."""
    ny, nx = cutout_clean.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0)

    # Mediana 7x7: conserva el anillo suave y las alas, pero borra impactos puntuales de rayos cósmicos
    smooth = median_filter(cutout_clean, size=7)
    spikes = cutout_clean - smooth
    _, _, spike_rms = sigma_clipped_stats(spikes[rr > safe_radius_px], sigma=3.0, maxiters=5)
    base_rms = max(sky_std, float(spike_rms))

    # Umbral más estricto sobre la región del anillo (10 < r <= 29 px) y estándar afuera (r > 29 px)
    inner_cr = (rr > core_radius_px) & (rr <= safe_radius_px) & (spikes > 12.0 * base_rms)
    outer_cr = (rr > safe_radius_px) & (spikes > 6.0 * base_rms)

    outliers = inner_cr | outer_cr
    outliers_dilated = binary_dilation(outliers, iterations=1) & (rr > core_radius_px)

    mask = np.ones((ny, nx), dtype=np.int16)
    mask[outliers_dilated] = 0
    return mask


def main():
    parser = argparse.ArgumentParser(description="Etapa 3: Calibración de ruido, PSF y máscara.")
    parser.add_argument(
        "--star-idx",
        type=int,
        default=0,
        help="Índice de la estrella candidata a usar como PSF (default: 0).",
    )
    parser.add_argument(
        "--psf-size",
        type=int,
        default=31,
        help="Tamaño impar del recorte de la PSF en píxeles (default: 31).",
    )
    args = parser.parse_args()

    cutout_path = Path("data/processed/cutout_j1627.fits")
    raw_files = sorted(Path("data/raw").glob("*_dr[cz].fits"))
    if not cutout_path.exists() or not raw_files:
        raise FileNotFoundError("Faltan cutout_j1627.fits o el archivo *_drc.fits en data/raw/.")

    with fits.open(cutout_path) as hdul_cut:
        cutout_data = hdul_cut[0].data.astype(np.float64)
        cutout_hdr = hdul_cut[0].header.copy()
        wcs_cut = WCS(cutout_hdr)

    ny_c, nx_c = cutout_data.shape
    coord_center = wcs_cut.pixel_to_world((nx_c - 1) / 2.0, (ny_c - 1) / 2.0)

    with fits.open(raw_files[0]) as hdul_raw:
        sci_data = hdul_raw["SCI"].data.astype(np.float64)
        wcs_full = WCS(hdul_raw["SCI"].header)

    x_lens, y_lens = wcs_full.world_to_pixel(coord_center)
    x_lens, y_lens = float(x_lens), float(y_lens)

    # 1. Ruido de fondo y sustracción de cielo
    sky_median, sky_std = measure_sky(sci_data, x_lens, y_lens)

    # Verificación local en las esquinas del propio cutout (r > 32 px)
    yy_c, xx_c = np.mgrid[0:ny_c, 0:nx_c]
    rr_c = np.hypot(xx_c - (nx_c - 1) / 2.0, yy_c - (ny_c - 1) / 2.0)
    _, loc_cut_med, loc_cut_std = sigma_clipped_stats(cutout_data[rr_c > 32.0], sigma=3.0, maxiters=5)

    cutout_clean = cutout_data - sky_median

    print("--- Calibración de Fondo (Sigma-Clipping 3 sigma) ---")
    print(f"Campo cercano (500x500): mediana = {sky_median:.6f}, sigma_bkg = {sky_std:.6f} e-/s")
    print(f"Esquinas del cutout:     mediana = {loc_cut_med:.6f}, sigma_bkg = {loc_cut_std:.6f} e-/s")

    # 2. Búsqueda de estrellas candidatas para PSF
    candidates = find_star_candidates(
        sci_data, x_lens, y_lens, sky_median, sky_std, psf_size=args.psf_size
    )
    if not candidates:
        raise RuntimeError("No se encontraron estrellas candidatas con los filtros actuales.")

    print(f"\n--- Top Estrellas Candidatas para PSF (total halladas: {len(candidates)}) ---")
    top_n = min(6, len(candidates))
    for i in range(top_n):
        c = candidates[i]
        print(
            f"[{i}] (x={c['x']:4d}, y={c['y']:4d}) | pico={c['peak']:6.2f} e-/s | "
            f"S/N={c['snr']:6.1f} | FWHM={c['fwhm_px']:.2f} px | "
            f"e={c['ellip']:.3f} | dist_lente={c['dist_lens_px']:.0f} px"
        )

    # Galería diagnóstica de candidatas
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    axes = axes.ravel()
    for i in range(6):
        ax = axes[i]
        if i < top_n:
            c = candidates[i]
            img = np.maximum(c["stamp_raw"], 1e-5)
            norm = simple_norm(img, stretch="log", percent=99.9)
            ax.imshow(img, origin="lower", cmap="magma", norm=norm)
            mark = " <-- SELECCIONADA" if i == args.star_idx else ""
            ax.set_title(
                f"ID [{i}]{mark}\nFWHM={c['fwhm_px']:.2f} px | pico={c['peak']:.1f} | d={c['dist_lens_px']:.0f} px",
                fontsize=9,
            )
        else:
            ax.axis("off")
    fig.suptitle("Candidatas a Estrella PSF — HST ACS/WFC F814W (escala log)", fontsize=12)
    plt.tight_layout()
    fig.savefig("figures/diag_02_psf_candidates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Extracción, recentrado sub-píxel y normalización de la PSF elegida
    chosen = candidates[args.star_idx]
    psf = extract_centered_psf(sci_data, chosen["x"], chosen["y"], psf_size=args.psf_size)

    # Verificar centrado final y normalización
    psf_cy, psf_cx = center_of_mass(psf)
    expected_c = (args.psf_size - 1) / 2.0
    print(f"\n--- PSF Seleccionada (ID [{args.star_idx}]) ---")
    print(f"Suma total normalizada: {np.sum(psf):.10f}")
    print(f"Centroide final: ({psf_cx:.3f}, {psf_cy:.3f}) [esperado: ({expected_c:.1f}, {expected_c:.1f})]")

    # 4. Máscara de rayos cósmicos periféricos
    mask = build_cosmic_ray_mask(cutout_clean, sky_std, safe_radius_px=29.0)
    n_masked = int(np.sum(mask == 0))
    print(f"\n--- Máscara de Rayos Cósmicos Periféricos (r > 29 px) ---")
    print(f"Píxeles enmascarados: {n_masked} / {mask.size} ({100.0 * n_masked / mask.size:.2f}%)")

    # 5. Guardar productos calibrados
    cutout_hdr["SKYMED"] = (sky_median, "Subtracted sky median (e-/s)")
    cutout_hdr["SKYSTD"] = (sky_std, "Background RMS sigma_bkg (e-/s)")
    fits.PrimaryHDU(data=cutout_clean, header=cutout_hdr).writeto(
        "data/processed/cutout_j1627_clean.fits", overwrite=True
    )

    psf_hdu = fits.PrimaryHDU(data=psf)
    psf_hdu.header["STAR_X"] = (chosen["x"], "Star X pixel in full _drc image")
    psf_hdu.header["STAR_Y"] = (chosen["y"], "Star Y pixel in full _drc image")
    psf_hdu.header["FWHM_PX"] = (chosen["fwhm_px"], "Estimated FWHM (px)")
    psf_hdu.header["PIXSCALE"] = (cutout_hdr["PIXSCALE"], "Pixel scale (arcsec/px)")
    psf_hdu.writeto("data/processed/psf_j1627.fits", overwrite=True)

    fits.PrimaryHDU(data=mask).writeto("data/processed/mask_j1627.fits", overwrite=True)

    calib_summary = {
        "sky_median_e_s": sky_median,
        "background_rms_e_s": sky_std,
        "cutout_corner_rms_e_s": float(loc_cut_std),
        "exptime_s": float(cutout_hdr["EXPTIME"]),
        "pixel_scale_arcsec": float(cutout_hdr["PIXSCALE"]),
        "photflam": float(cutout_hdr["PHOTFLAM"]),
        "photplam_A": float(cutout_hdr["PHOTPLAM"]),
        "psf_star_id": args.star_idx,
        "psf_size_px": args.psf_size,
        "psf_star_xy": [chosen["x"], chosen["y"]],
        "psf_fwhm_px": chosen["fwhm_px"],
        "psf_ellipticity": chosen["ellip"],
        "masked_pixels": n_masked,
    }
    with open("data/processed/calibration_params.json", "w", encoding="utf-8") as f:
        json.dump(calib_summary, f, indent=2)

    # 6. Figura resumen de calibración (Cutout + Máscara | PSF 2D log | Perfil radial PSF)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # Panel 1: Cutout limpio con píxeles enmascarados marcados en cian
    norm_c = simple_norm(cutout_clean, stretch="asinh", percent=99.5)
    axes[0].imshow(cutout_clean, origin="lower", cmap="inferno", norm=norm_c)
    masked_y, masked_x = np.where(mask == 0)
    axes[0].scatter(masked_x, masked_y, s=8, facecolors="none", edgecolors="cyan", linewidths=0.8, label="Enmascarado (CR)")
    theta = np.linspace(0, 2 * np.pi, 200)
    axes[0].plot(
        (nx_c - 1) / 2.0 + 29.0 * np.cos(theta),
        (ny_c - 1) / 2.0 + 29.0 * np.sin(theta),
        "--",
        color="lime",
        lw=0.9,
        label="Zona protegida (r=1.45'')",
    )
    axes[0].set_title("Cutout limpio + Máscara CR")
    axes[0].set_xlabel("x [px]")
    axes[0].set_ylabel("y [px]")
    axes[0].legend(loc="upper right", fontsize=8)

    # Panel 2: PSF normalizada en escala log
    psf_vis = np.maximum(psf, 1e-6)
    norm_p = simple_norm(psf_vis, stretch="log", percent=99.95)
    im_p = axes[1].imshow(psf_vis, origin="lower", cmap="magma", norm=norm_p)
    axes[1].plot(expected_c, expected_c, "+", color="cyan", markersize=8)
    axes[1].set_title(f"PSF Empírica ({args.psf_size}x{args.psf_size} px, ID [{args.star_idx}])")
    axes[1].set_xlabel("x [px]")
    axes[1].set_ylabel("y [px]")
    plt.colorbar(im_p, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Perfil radial 1D de la PSF (verifica decaimiento suave y ausencia de saturación)
    yy_p, xx_p = np.mgrid[0:args.psf_size, 0:args.psf_size]
    rr_p = np.hypot(xx_p - expected_c, yy_p - expected_c)
    axes[2].semilogy(rr_p.ravel(), psf.ravel() + 1e-7, ".", color="navy", alpha=0.5, markersize=3)
    axes[2].set_xlim(0, expected_c)
    axes[2].set_ylim(1e-6, 0.5)
    axes[2].set_xlabel("Radio desde el centroide [px]")
    axes[2].set_ylabel("Fracción de flujo normalizado")
    axes[2].set_title(f"Perfil Radial PSF (FWHM={chosen['fwhm_px']:.2f} px)")
    axes[2].grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    fig.savefig("figures/diag_03_calibration_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nArchivos guardados en data/processed/ y gráficas en figures/.")


if __name__ == "__main__":
    main()
