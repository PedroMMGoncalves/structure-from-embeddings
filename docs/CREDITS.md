# Credits and data sources

## Software

### Soil@Int

AlphaEarth ingestion, the buffered spatial-CV design and part of the provenance
pattern are adapted from **Soil@Int**:

> Pedro Gonçalves. *Soil@Int: multi-tier remote sensing for soil organic carbon
> retrieval and soil health metrics.* LNEG, 2026. Apache-2.0.
> https://github.com/PedroMMGoncalves/soil-int

No credential file from Soil@Int is included.

### mpm-toolbox

The redaction and serialisation of manifest arguments in
`src/structure_from_embeddings/base/manifest.py` are adapted from **mpm-toolbox**:

> LNEG / Pedro Gonçalves. *mpm-toolbox: hierarchical tessellation, per-cell
> variables and mineral prospectivity modelling.* 2026. Apache-2.0.
> https://github.com/PedroMMGoncalves/mpm-toolbox

They come from its run-log design (run id, argument serialisation, warning
capture, timing, status and failure fields), with redaction of sensitive
argument names added; the run log itself was removed in 0.3.0.

### lidar-terrain-arcgis-tools

The **Tool 01, Download DGT Data** client is ported from:

> Pedro Gonçalves. *lidar-terrain-arcgis-tools: ArcGIS Pro toolbox for
> LiDAR-derived topographic factors.* v1.0.0, 2026-06-15.
> GPL-3.0-or-later. DOI: 10.5281/zenodo.20694266.
> https://github.com/PedroMMGoncalves/lidar-terrain-arcgis-tools

The toolbox is GPL-3.0-or-later, and this Python port is distributed under the
same licence as part of structure-from-embeddings. The ported code is in
`src/structure_from_embeddings/catalog/dgt.py` and `src/structure_from_embeddings/catalog/dgt_client.py`.
No credential file is ported. Runtime credentials are resolved by
`structure_from_embeddings.base.settings`: environment first, then project-local
`config/local/credentials.toml`, then user `credentials.toml`; see
`docs/CONFIGURATION.md`.

### TESSERA

The optional TESSERA embedding reader (`structure_from_embeddings.data.embeddings`)
uses the `geotessera` package:

> Feng et al. (2025), see References. https://github.com/ucam-eo/geotessera (MIT)

## Data

The licences below are those stated by the source repository or portal of
each dataset, read on 8 December 2026. The
package ships no point clouds, rasters or embeddings: it reads them from their providers, and
products derived from them carry the attributions below. The tile lists and
coverage outlines in `providers/` are derived from the providers' indexes.

### Satellite embeddings

| Product | Provider | Licence | Attribution |
|---|---|---|---|
| AlphaEarth Foundations Satellite Embedding, annual, V1 | Google and Google DeepMind | CC BY 4.0 | "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind." (Brown et al., 2025) |
| TESSERA embeddings | University of Cambridge | CC0 (embeddings and model weights) | not required; requested by the authors: cite Feng et al. (2025) |

The TESSERA embeddings are read through the `geotessera` package, from the
store `https://data.source.coop/tessera/tessera/zarr/v1.1-dclimate` (variant
`v1.1-dclimate`, pinned in `data.embeddings.TESSERA_STORE` and recorded in
each model folder); their licence is the one stated in the repository of the
project. The AlphaEarth embeddings are read from
`gs://alphaearth_foundations/satellite_embedding/v1/annual`, which each model
folder records as its collection.

### Airborne LiDAR

| Product | Provider | Licence | Attribution |
|---|---|---|---|
| National LiDAR survey of mainland Portugal (point clouds, terrain and surface models) | Direção-Geral do Território (DGT) | CC BY 4.0 | "Fonte: Direção-Geral do Território (DGT)", with the licence and a statement of changes |
| PNOA LiDAR, second (2015-2021) and third (2022-2025) coverages | Instituto Geográfico Nacional, CNIG (Spain) | CC BY 4.0 | "LiDAR-PNOA-cob2 <year> CC-BY 4.0 scne.es", "LiDAR-PNOA-cob3 2022-2025 CC-BY 4.0 scne.es"; a derived work adds "Obra derivada de" |
| PNOA LiDAR of Castilla y León, as listed in the SCAYLE open data portal | Junta de Castilla y León | Creative Commons Attribution (CC BY) | "Convenio Lidar PNOA: IGN-JCYL-ITACYL" |
| Territorial LiDAR of Catalunya, 2021-2023 | Institut Cartogràfic i Geològic de Catalunya (ICGC) | CC BY 4.0 | "Map derived from <product> of the Institut Cartogràfic i Geològic de Catalunya (ICGC), used under a CC BY 4.0 license" |
| LiDAR of the Basque Country, 2017 | Eusko Jaurlaritza / Gobierno Vasco, geoEuskadi | CC BY 4.0 (the portal's default licence) | "Eusko Jaurlaritza / Gobierno Vasco. geoEuskadi" |
| LiDAR of Navarra | Gobierno de Navarra | CC BY 4.0 (the portal's default licence) | "Fuente de los datos: Gobierno de Navarra" |

### Reference and comparison data

| Product | Provider | Licence | Attribution |
|---|---|---|---|
| Carta de Uso e Ocupação do Solo (COS), 2025v1 | Direção-Geral do Território (DGT) | CC BY 4.0 | as the DGT survey above |
| Territórios ardidos (burnt area 1975-2025) | Instituto da Conservação da Natureza e das Florestas (ICNF) | open data under the terms of use of the geoCATALOGO; no Creative Commons licence named | "ICNF, <layer>, <download address>, <download date>" |
| ESA WorldCover 10 m 2021 v200 | European Space Agency, WorldCover consortium | CC BY 4.0 | "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium" (Zanaga et al., 2022) |
| Global canopy height 2020, 10 m | ETH Zurich | CC BY 4.0 | cite Lang et al. (2023) |
| Sentinel-2 surface reflectance | European Union, Copernicus programme | Copernicus Sentinel data legal notice | "Contains modified Copernicus Sentinel data <year>" |

Where each licence is stated:

- AlphaEarth: <https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL>
- TESSERA: <https://github.com/ucam-eo/tessera>
- DGT (LiDAR and COS): the records of the national geographic information register, <https://snig.dgterritorio.gov.pt/>
- PNOA: <https://www.ign.es/resources/licencia/Condiciones_licenciaUso_IGN.pdf>, <https://www.scne.es/>
- Castilla y León: <https://open.scayle.es/dataset/lidar-pnoa>
- ICGC: <https://www.icgc.cat/en/ICGC/Public-Information/Transparency/Re-use-information>
- geoEuskadi: <https://www.geo.euskadi.eus/inicio>
- Navarra: <https://filescartografia.navarra.es/>
- ICNF: <https://geocatalogo.icnf.pt/>
- ESA WorldCover: <https://esa-worldcover.org/en/data-access>
- Canopy height: <https://langnico.github.io/globalcanopyheight/>
- Sentinel: <https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice>

## References

- Brown, C. F., Kazmierski, M. R., Pasquarella, V. J., Rucklidge, W. J.,
  Samsikova, M., Zhang, C., Shelhamer, E., Lahera, E., Wiles, O.,
  Ilyushchenko, S., Gorelick, N., Zhang, L. L., Alj, S., Schechter, E.,
  Askay, S., Guinan, O., Moore, R., Boukouvalas, A., and Kohli, P.:
  AlphaEarth Foundations: An embedding field model for accurate and efficient
  global mapping from sparse label data, arXiv [preprint],
  <https://doi.org/10.48550/arXiv.2507.22291>, 2025.
- Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon,
  F., Hoersch, B., Isola, C., Laberinti, P., Martimort, P., Meygret, A.,
  Spoto, F., Sy, O., Marchese, F., and Bargellini, P.: Sentinel-2: ESA's
  optical high-resolution mission for GMES operational services, Remote Sens.
  Environ., 120, 25–36, <https://doi.org/10.1016/j.rse.2011.11.026>, 2012.
- Feng, Z., Atzberger, C., Jaffer, S., Knezevic, J., Sormunen, S., Young, R.,
  Lisaius, M. C., Immitzer, M., Jackson, T., Ball, J., Coomes, D. A.,
  Madhavapeddy, A., Blake, A., and Keshav, S.: TESSERA: Temporal Embeddings of
  Surface Spectra for Earth Representation and Analysis, arXiv [preprint],
  <https://doi.org/10.48550/arXiv.2506.20380>, 2025.
- Fernandes, P. M.: Combining forest structure data and fuel modelling to
  classify fire hazard in Portugal, Ann. For. Sci., 66, 415,
  <https://doi.org/10.1051/forest/2009013>, 2009.
- Hardy, C. C.: Wildland fire hazard and risk: problems, definitions, and
  context, Forest Ecol. Manag., 211, 73–82,
  <https://doi.org/10.1016/j.foreco.2005.01.029>, 2005.
- Lang, N., Jetz, W., Schindler, K., and Wegner, J. D.: A high-resolution
  canopy height model of the Earth, Nat. Ecol. Evol., 7, 1778–1789,
  <https://doi.org/10.1038/s41559-023-02206-6>, 2023.
- Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann,
  C., Kirches, G., Wevers, J., Cartus, O., Santoro, M., Fritz, S., Lesiv, M.,
  Herold, M., Tsendbazar, N.-E., Xu, P., Ramoino, F., and Arino, O.: ESA
  WorldCover 10 m 2021 v200, Zenodo [data set],
  <https://doi.org/10.5281/zenodo.7254221>, 2022.

The method and its sources are described in [METHOD.md](METHOD.md) and the
hazard classification in [HAZARD.md](HAZARD.md).

## Credentials

No credentials are stored in this repository. The DGT client reads them
through the layered settings above (`DGT_CDD_USERNAME` and `DGT_CDD_PASSWORD`
first). Test folders, logs and data are excluded by `.gitignore`.
