# Fusión de Sentinel-1 y Sentinel-2 con U-Net para la clasificación de coberturas en la Orinoquía colombiana

Este repositorio contiene el código, la configuración y los resultados del trabajo *Integración de imágenes ópticas y de radar para la clasificación de coberturas en la Orinoquía colombiana (2022) mediante redes neuronales con arquitectura U-Net*.

El trabajo replica y adapta el repositorio [Chavoshh/sar-optical-fusion-dfc2020](https://github.com/Chavoshh/sar-optical-fusion-dfc2020) (Almassian, 2026; licencia MIT), desarrollado sobre el *IEEE GRSS Data Fusion Contest 2020* (DFC2020), a datos propios de la Orinoquía: mosaicos de mediana de Sentinel-1 y Sentinel-2 de 2022 y una referencia construida con MapBiomas Colombia (Colección 3.0) y la UPRA.

## Zonas de estudio

En cada zona los modelos se entrenan en un municipio y se evalúan en otro que no vieron durante el entrenamiento.

| Zona | Entrenamiento y validación | Prueba | Configuraciones |
|---|---|---|---|
| Meta | Puerto Gaitán | San Martín | 4 |
| Casanare | Tauramena | Maní | 9 |

## Configuraciones evaluadas

Todas usan una U-Net con codificador ResNet-18 preentrenado en ImageNet.

| Configuración | Entrada | Meta | Casanare |
|---|---|:---:|:---:|
| `s1_only` | Sentinel-1 (VV, VH) | ✓ | ✓ |
| `s2_only` | Sentinel-2 (10 bandas) | ✓ | ✓ |
| `early_fusion` | S1 + S2 concatenados en la entrada | ✓ | ✓ |
| `late_fusion` | Dos codificadores; fusión en las 5 escalas | ✓ | ✓ |
| `intermediate_fusion` | Dos codificadores hasta 1/8 de la resolución; etapas profundas compartidas | | ✓ |
| `*_ndmi` | Versiones de las configuraciones con S2 que agregan el NDMI como banda adicional | | ✓ |

## Estructura del repositorio

```
├── configs/          Configuración de Hydra (datos, modelos, entrenamiento)
├── src/sar_optical_fusion/
│   ├── data/         Dataset, división de parches y parámetros de la zona activa
│   ├── models/       U-Net, doble codificador y fusión intermedia
│   ├── training/     Ciclo de entrenamiento y función de pérdida
│   └── evaluation/   Métricas
├── scripts/          Entrenamiento, evaluación, pesos de clase y figuras
├── notebooks/        Flujo completo, del preprocesamiento a la evaluación
├── experimentos/
│   ├── Meta/         Resultados de Puerto Gaitán → San Martín
│   └── Casanare/     Resultados de Tauramena → Maní
├── requirements.txt
└── LICENSE
```

Cada carpeta de `experimentos/` contiene:

- `data/`: parámetros de normalización (`dataset_stats.json`), pesos de clase (`class_weights.json`) y división entrenamiento/validación (`splits.json`) de la zona.
- `checkpoints/`: por modelo, el historial de entrenamiento (`history.json`), las métricas de prueba (`test_metrics.json`) y la matriz de confusión (`test_confusion_matrix.npy`). Los pesos entrenados (`best.pt`) no se incluyen por su tamaño (170–315 MB cada uno).
- `outputs/`: tablas de métricas, figuras y registros de entrenamiento.

## Cuadernos

| Cuaderno | Contenido | Dónde se ejecutó |
|---|---|---|
| `01_data_preprocessing` | Construcción de la referencia, alineación, parcelamiento en ventanas de 256 × 256 y cálculo del NDMI | Google Colab |
| `02_data_exploration` | Verificación de los parches, estadísticas de normalización y distribución de clases | Google Colab |
| `03_modelado` | División de parches, pesos de clase, estadísticas del NDMI y entrenamiento | Local (GPU) |
| `04_evaluacion` | Evaluación en el municipio de prueba, matrices de confusión y mapas | Local (GPU) |

Los cuadernos se ejecutaron una vez por zona. Las salidas guardadas corresponden a Casanare.

## Qué se adaptó del repositorio original

Los cambios están marcados en el código con el comentario `ADAPTADO`. Los principales son:

- **Datos y clases**: `dataset.py` lee 10 bandas de Sentinel-2 y 8 clases de referencia (MapBiomas Colombia + UPRA), con el NDMI opcional como banda adicional.
- **Fusión intermedia**: nuevo modelo `models/intermediate_fusion_unet.py` y su reconocimiento en `loop.py`, `train.py`, `evaluate.py` y `plot_prediction_grids.py`.
- **NDMI**: nuevas configuraciones `*_ndmi` en `configs/` y lectura del índice en el dataset y en los scripts.
- **Scripts**: rutas configurables para el municipio de prueba (`--test-data-root`) y etiquetas en español.

## Datos

Las imágenes y los parches no se incluyen por su tamaño. Se construyeron así:

- **Sentinel-1**: colección `COPERNICUS/S1_GRD` de Google Earth Engine, modo IW, polarizaciones VV y VH, órbita descendente, mediana entre el 1 de diciembre de 2021 y el 31 de diciembre de 2022.
- **Sentinel-2**: colección `COPERNICUS/S2_SR_HARMONIZED`, bandas B2–B8A, B11 y B12, nubosidad ≤ 30 % y máscara QA60, mediana de 2022.
- **Referencia**: MapBiomas Colombia, Colección 3.0 (2022), complementada con el monitoreo de cultivos 2022 de la UPRA y reclasificada a 8 clases.

Todas las capas se alinearon a 10 m (EPSG:32618) y se dividieron en parches de 256 × 256 píxeles. El código espera esta estructura, igual a la del DFC2020:

```
data/raw/
├── ROIs0000_validation/    municipio de entrenamiento
│   ├── s1_validation/
│   ├── s2_validation/
│   ├── dfc_validation/
│   └── ndmi_validation/    solo para las configuraciones con NDMI
└── ROIs0000_test/          municipio de prueba
    ├── s1_0/
    ├── s2_0/
    ├── dfc_0/
    └── ndmi_0/
```
## Resultados en los municipios de prueba (%)

| Configuración | San Martín OA | San Martín mIoU | San Martín mCA | Maní OA | Maní mIoU | Maní mCA |
|---|---:|---:|---:|---:|---:|---:|
| Solo Sentinel-1 | 65,00 | 35,09 | 60,45 | 50,59 | 34,90 | 56,77 |
| Solo Sentinel-2 | 73,95 | 41,65 | 63,77 | 68,79 | 38,99 | 59,84 |
| Solo Sentinel-2 + NDMI | — | — | — | 70,37 | 43,27 | 64,32 |
| Fusión temprana | **74,97** | **45,53** | **64,63** | 70,24 | 45,51 | 63,69 |
| Fusión temprana + NDMI | — | — | — | 69,89 | 46,72 | 69,64 |
| Fusión intermedia | — | — | — | 69,78 | 46,85 | **70,88** |
| Fusión intermedia + NDMI | — | — | — | 70,31 | 47,15 | 70,12 |
| Fusión tardía | 72,83 | 43,32 | 63,34 | 69,94 | **48,23** | 70,30 |
| Fusión tardía + NDMI | — | — | — | 70,23 | 41,04 | 57,81 |

OA: exactitud global; mIoU: intersección sobre la unión media; mCA: exactitud media por clase. La mayor OA en Maní fue la de solo Sentinel-2 + NDMI (70,37
