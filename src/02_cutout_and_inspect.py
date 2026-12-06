from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, center_of_mass
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
from astropy.visualization import simple_norm


def main():
    fits_files = sorted(Path("data/raw").glob("*_dr[cz].fits"))
    if not fits_files:
        raise FileNotFoundError("No hay archivos *_drc.fits o *_drz.fits en data/raw/")

    fits_path = fits_files[0]
    print(f"Abriendo archivo: {fits_path}\n")

    coord_nominal = SkyCoord("16h27m46.5s -00d53m57s", frame="icrs")

    with fits.open(fits_path) as hdul:
        primary_hdr = hdul[0].header
        sci_hdr = hdul["SCI"].header
        sci_data = hdul["SCI"].data.astype(np.float64)

        wcs = WCS(sci_hdr)
        pixel_scales_arcsec = proj_plane_pixel_scales(wcs) * 3600.0

        exptime = primary_hdr.get("EXPTIME", sci_hdr.get("EXPTIME"))
        photflam = sci_hdr.get("PHOTFLAM")
        photplam = sci_hdr.get("PHOTPLAM")
        bunit = sci_hdr.get("BUNIT", "DESCONOCIDO")

        # 1. Recorte inicial amplio (120x120) para localizar el núcleo real de la galaxia
        coarse = Cutout2D(sci_data, position=coord_nominal, size=(120, 120), wcs=wcs)

        # Suavizado gaussiano para ignorar rayos cósmicos de 1-2 píxeles y hallar la galaxia
        smoothed = gaussian_filter(coarse.data, sigma=2.0)
        y_peak, x_peak = np.unravel_index(np.argmax(smoothed), smoothed.shape)

        # Refinamiento por centro de masa en una subventana de 11x11 alrededor del pico
        r = 5
        sub = coarse.data[y_peak - r : y_peak + r + 1, x_peak - r : x_peak + r + 1]
        sub_pos = np.maximum(sub - np.min(sub), 0.0)
        dy, dx = center_of_mass(sub_pos)
        x_coarse_ref = (x_peak - r) + dx
        y_coarse_ref = (y_peak - r) + dy

        # Convertir posición refinada a coordenadas originales del FITS y a SkyCoord
        x_orig, y_orig = coarse.to_original_position((x_coarse_ref, y_coarse_ref))
        coord_galaxy = wcs.pixel_to_world(x_orig, y_orig)

        print("--- Metadatos y Centrado ---")
        print(f"Unidades (BUNIT): {bunit} | EXPTIME: {exptime} s")
        print(f"Escala de píxel: {pixel_scales_arcsec[0]:.5f}'' / px")
        print(f"PHOTFLAM: {photflam:.6e} | PHOTPLAM: {photplam:.2f} A")
        print(f"Centroide óptico real: {coord_galaxy.to_string('hmsdms')} (px: {x_orig:.2f}, {y_orig:.2f})")

        # 2. Recorte final de 80x80 centrado en el núcleo real de la galaxia
        cutout = Cutout2D(sci_data, position=(x_orig, y_orig), size=(80, 80), wcs=wcs)

        out_hdu = fits.PrimaryHDU(data=cutout.data, header=cutout.wcs.to_header())
        out_hdu.header["EXPTIME"] = (exptime, "Total exposure time (s)")
        out_hdu.header["PHOTFLAM"] = (photflam, "Inverse sensitivity (erg/cm2/A/electron)")
        out_hdu.header["PHOTPLAM"] = (photplam, "Pivot wavelength (Angstroms)")
        out_hdu.header["BUNIT"] = (bunit, "Brightness units")
        out_hdu.header["PIXSCALE"] = (float(np.mean(pixel_scales_arcsec)), "Pixel scale (arcsec/px)")

        out_path = Path("data/processed/cutout_j1627.fits")
        out_hdu.writeto(out_path, overwrite=True)
        print(f"\nRecorte 80x80 centrado guardado en: {out_path}")

    # Gráfica diagnóstica con círculo de referencia de theta_E = 1.21''
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection=cutout.wcs)
    norm = simple_norm(cutout.data, stretch="asinh", percent=99.5)
    im = ax.imshow(cutout.data, origin="lower", cmap="inferno", norm=norm)

    # Centroide en el recorte final
    xc, yc = cutout.to_cutout_position((x_orig, y_orig))
    ax.plot(xc, yc, "+", color="cyan", markersize=10, label="Centroide galaxia")

    # Círculo guía de radio theta_E = 1.21'' (~24.2 px)
    r_e_px = 1.21 / float(np.mean(pixel_scales_arcsec))
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(xc + r_e_px * np.cos(theta), yc + r_e_px * np.sin(theta), "--", color="cyan", lw=1.0, alpha=0.8, label=r"Ref. $\theta_E = 1.21''$")

    ax.set_xlabel("Ascensión Recta (J2000)")
    ax.set_ylabel("Declinación (J2000)")
    ax.set_title("SDSS J1627-0053 — Centrado en núcleo (80x80 px)")
    ax.legend(loc="upper right")
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(f"Flujo ({bunit})")

    fig_path = Path("figures/diag_01_cutout.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfica diagnóstica guardada en: {fig_path}")


if __name__ == "__main__":
    main()
