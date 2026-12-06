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
