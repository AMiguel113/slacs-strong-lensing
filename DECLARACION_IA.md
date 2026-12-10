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
- **Etapa 4:** Implementación y depuración de `src/04_lens_modeling.py` (`SIE + SHEAR`, doble `SERSIC_ELLIPSE` concéntrico para luz de la lente y `SERSIC_ELLIPSE` para la fuente) con inversión lineal, PSO (200 iteraciones) y muestreo MCMC (`emcee`, 48 caminantes) en `lenstronomy`, además del refinamiento de la máscara paso-alto en `src/03_calibration.py` para rayos cósmicos interiores. Resultado verificado: theta_E = 1.217'' (+0.58% respecto a Bolton et al., 2008) y chi2 reducido = 0.73.
- **Etapa 5:** Implementación de `src/05_cosmology_and_mass.py` con integrador numérico FLRW propio (`scipy.integrate.quad`) validado frente a `astropy.cosmology.Planck18`, cálculo de distancias angulares ($D_l, D_s, D_{ls}$), $R_E$, $\Sigma_{\text{crit}}$ y masa proyectada $M_{\text{tot}}(<\theta_E) \approx 2.31 \times 10^{11}\,M_\odot$, fotometría AB de apertura ($r \le \theta_E$) en `F814W` arrojando $f_{\text{DM}} = 55.9\%$ (IMF Chabrier, $\Upsilon_* = 2.0$) y $f_{\text{DM}} = 22.8\%$ (IMF Salpeter, $\Upsilon_* = 3.5$), y generación de `figures/fig2_cosmology_sensitivity.{pdf,png}`.
- **Etapa 6 (Cierre completo):** Refactorización de `report/main.tex`, `report/referencias.bib` y secciones 3--5; redacción en estándar de artículo observacional de `00_resumen.tex`, `01_introduccion.tex`, `02_motivacion.tex`, `06_conclusiones.tex` y `07_apendices.tex` (Apéndice A de reproducibilidad con enlace a GitHub y Apéndice B de declaración de uso de IA); corrección de advertencias tipográficas y compilación 100% limpia de `report/main.pdf`.
- **Etapa 6 (Cierre y pulido editorial):** Consolidación de `report/` (10 referencias verificadas en `referencias.bib` con estilo en español `plainnat-es.bst`, punto decimal unificado, eliminación de `suptitle` recortado en Figura 2, aclaraciones de alcance local MCMC y orden de magnitud de extinción galáctica) y compilación limpia de `report/main.pdf`.
- **Etapa 6 (Cierre final):** Consolidación de `report/`, renombrado del documento principal a `report/reporte_sdss_j1627.tex`, bibliografía en español (`plainnat-es.bst`), punto decimal unificado y compilación limpia de `report/reporte_sdss_j1627.pdf`.
