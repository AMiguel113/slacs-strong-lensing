from pathlib import Path
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations


def main():
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Coordenadas ICRS de SDSS J1627-0053 (Bolton et al., 2008)
    coord = SkyCoord("16h27m46.5s -00d53m57s", frame="icrs")
    print(f"Buscando observaciones HST/ACS F814W alrededor de {coord.to_string('hmsdms')}...")

    obs_table = Observations.query_region(coord, radius=0.02 * u.deg)

    mask = (
        (obs_table["obs_collection"] == "HST")
        & (obs_table["instrument_name"] == "ACS/WFC")
        & (obs_table["filters"] == "F814W")
    )
    hst_obs = obs_table[mask]

    if len(hst_obs) == 0:
        raise RuntimeError("No se encontraron observaciones HST ACS/WFC F814W en esa región.")

    print(f"Observaciones encontradas: {len(hst_obs)}")
    print(hst_obs["obs_id", "target_name", "t_exptime", "proposal_id"])

    products = Observations.get_product_list(hst_obs)

    # Preferir DRC (Drizzled + CTE-corrected); respaldo DRZ si no existe DRC
    drc_mask = (products["productSubGroupDescription"] == "DRC") & (
        products["productType"] == "SCIENCE"
    )
    selected = products[drc_mask]

    if len(selected) == 0:
        print("No se hallaron productos DRC, buscando DRZ...")
        drz_mask = (products["productSubGroupDescription"] == "DRZ") & (
            products["productType"] == "SCIENCE"
        )
        selected = products[drz_mask]

    if len(selected) == 0:
        raise RuntimeError("No se encontraron archivos científicos DRC ni DRZ.")

    print("\nArchivos seleccionados para descarga:")
    print(selected["obs_id", "productFilename", "size"])

    manifest = Observations.download_products(
        selected,
        download_dir=str(raw_dir),
        flat=True,
    )
    print("\nDescarga completada:")
    print(manifest["Local Path", "Status"])


if __name__ == "__main__":
    main()
