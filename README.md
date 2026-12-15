# hendek-sentinel-agb-spatial-validation

Google Earth Engine and Python workflows for Sentinel-1/2 aboveground biomass mapping, spatial cross-validation, error analysis, plot-support sensitivity assessment, and Kriging in the Hendek Forest Enterprise, Türkiye.

## Associated Manuscript

**Title:** Spatial Validation and Error Structure of Sentinel-1/2 Aboveground Biomass Maps in a Rugged, Broadleaf-Dominated Temperate Forest in North-Western Türkiye

### Abstract

Aboveground biomass (AGB) maps from Sentinel data are often evaluated with random data splits, which can overstate accuracy where plots are spatially clustered. In this single-site case study, we used spatial cross-validation as the primary evaluation to assess the accuracy and fine-scale error structure of 10 m AGB maps in the Hendek Forest Enterprise, a rugged, broadleaf-dominated forest in north-western Türkiye. Topographically corrected multi-temporal Sentinel-2 variables and Sentinel-1 C-band backscatter, derived in Google Earth Engine, were related to 2,089 inventory plots (81.7% broadleaved, 11.2% mixed, 7.0% coniferous) using Random Forest (RF) and Gradient-Boosted Trees (GBT) with fixed parameters. Under pooled spatial five-fold cross-validation, RF and GBT achieved nearly identical accuracy (RMSE 40.14 and 40.04 Mg ha⁻¹; MAE 31.73 and 31.15 Mg ha⁻¹; R² 0.570 and 0.572) and no difference was detected (paired bootstrap ΔR² = 0.002, 95% CI −0.009 to 0.012). A secondary random 70/30 split (n = 618; RMSE 38.34 and 38.59 Mg ha⁻¹) was included as a reference to earlier Sentinel-based studies; its RMSE was 1.5–1.8 Mg ha⁻¹ lower, but the two schemes are not directly comparable because they differ in evaluation-set composition and variance, and the spatial folds had no inter-fold buffer. Errors increased and bias became negative above approximately 200–300 Mg ha⁻¹, consistent with signal saturation. Errors were higher for plots with coniferous species (RMSE 45.9–46.8 vs. 38.4–38.7 Mg ha⁻¹ for broadleaved plots), a contrast that may be partly confounded with the longitude-based fold design and with biomass level. Out-of-fold residuals remained spatially autocorrelated (Moran's I = 0.24–0.28), and error surfaces showed spatial heterogeneity, indicating where the maps need cautious interpretation. The trained models are specific to one enterprise, year and sensor combination; the diagnostic workflow, which combines spatial validation, class-wise bias profiling, error surfaces and inter-model disagreement, may be applicable to other operational forest inventories, although its transfer was not tested here.

[![DOI](https://zenodo.org/badge/github/1497500019.svg)](https://doi.org/10.5281/zenodo.25230235)
## Archived version

Version DOI (v1.0.0): https://doi.org/10.5281/zenodo.25230236
Concept DOI (all versions): https://doi.org/10.5281/zenodo.25230235

## Repository Structure

```text
.
├── GEE/                 # Google Earth Engine scripts (Sentinel-1/2 preprocessing & extraction)
├── python/              # Spatial CV, RF/GBT modeling, error analysis, sensitivity & Kriging scripts
├── requirements.txt     # Python dependencies
├── CITATION.cff         # Citation metadata
└── LICENSE              # License file
