# Declaración de Uso de Inteligencia Artificial

## 1. Herramientas utilizadas
- **Modelo:** Gemini

## 2. Rol y alcance del apoyo
- Estructuración metodológica del proyecto por etapas.
- Revisión de sintaxis y buenas prácticas para `astropy`, `astroquery`, `lenstronomy` y LaTeX.
- Depuración de errores de entorno y flujo de trabajo.

## 3. Trabajo y verificación realizados por el autor
- Configuración del entorno aislado en Mamba, repositorio y control de versiones.
- Descarga, inspección y calibración observacional de imágenes FITS del HST (MAST).
- Selección de estrella PSF, diagnóstico de residuales y validación de resultados frente a Bolton et al. (2008) y Auger et al. (2009).
- Derivaciones teóricas FLRW, validación numérica de distancias cosmológicas y redacción final.

## 4. Bitácora cronológica de consultas
- **Etapa 0:** Diseño de arquitectura del repositorio, entorno reproducible en Mamba y estructura de bitácora de IA.
- **Etapa 2:** Implementación de `src/01_download_data.py` y `src/02_cutout_and_inspect.py` para consulta en MAST (`HST ACS/WFC F814W`), auditoría de encabezados WCS/fotométricos (`EXPTIME`, `PHOTFLAM`, `PHOTPLAM`), refinamiento astrométrico del centroide óptico mediante suavizado gaussiano + centro de masa y generación del recorte científico `80x80` px (`4.0'' x 4.0''`) con verificación visual del anillo de Einstein.
- **Etapa 3:** Implementación y refinamiento de `src/03_calibration.py` para medición de fondo y ruido (`sigma_bkg`) mediante sigma-clipping (3 sigma), sustracción de cielo del recorte, selección empírica de estrella PSF no saturada (`ID [0]`, FWHM = 2.69 px) con recentrado sub-píxel (spline cúbico) y normalización unitaria (`31x31` px), y construcción de máscara binaria de rayos cósmicos periféricos (`r > 1.45''`) mediante filtro paso-alto (mediana 9x9) para preservar las alas de la galaxia lente.
