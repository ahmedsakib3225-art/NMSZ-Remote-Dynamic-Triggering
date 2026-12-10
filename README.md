
# Pilot Assessment of Remote Dynamic Triggering in the New Madrid Seismic Zone

### Global Seismology Research Project
**Author:** Ahmed Sakib  
**Affiliation:** Center for Earthquake Research and Information (CERI), University of Memphis

## Overview

This project investigates the possibility of remote dynamic triggering in the New Madrid Seismic Zone (NMSZ) following three major distant earthquakes:

- 2010 Maule, Chile earthquake
- 2011 Tohoku, Japan earthquake
- 2012 Indian Ocean earthquake

Seismic waves from distant earthquakes can produce transient stress changes on local faults, potentially influencing earthquake occurrence. This study examines whether these passing seismic waves were associated with measurable changes in local seismicity.

## Research Objectives

1. Analyze teleseismic ground motion recorded at seismic stations near the NMSZ.
2. Calculate peak ground velocity (PGV) and estimate dynamic-stress amplitudes.
3. Compare local earthquake activity before and after the arrival of distant seismic waves.
4. Evaluate the statistical significance and robustness of observed seismicity changes.

## Data and Methodology

### Data Sources
- **USGS Earthquake Catalog:** Local earthquake records from 2008–2013.
- **EarthScope Data Services:** Broadband seismic waveform data and instrument-response metadata.

### Seismic Stations
Four stations were used:
- PVMO
- PBMO
- UTMT
- SIUC

### Analysis
- Instrument-response correction and waveform preprocessing
- Horizontal-component rotation and bandpass filtering (0.02–0.10 Hz)
- Peak ground velocity and approximate dynamic-stress estimation
- Earthquake catalog completeness assessment
- Before-and-after seismicity comparison
- Random-date statistical testing
- Geographic, clustering, and processing-sensitivity analyses

## Key Results

| Earthquake | Median Transverse PGV (mm/s) | Dynamic-Stress Proxy (kPa) |
|---|---:|---:|
| Maule 2010 | 0.574 | 4.92 |
| Tohoku 2011 | 0.949 | 8.13 |
| Indian Ocean 2012 | 0.677 | 5.80 |

At a provisional magnitude threshold of M ≥ 1.7, seven-day local earthquake-count changes were:

| Earthquake | Before | After | Matched Random-Date p-value |
|---|---:|---:|---:|
| Maule 2010 | 0 | 3 | 0.0670 |
| Tohoku 2011 | 3 | 1 | 0.9048 |
| Indian Ocean 2012 | 1 | 2 | 0.4303 |

Although a delayed increase in seismicity was observed following Maule, the results did not establish statistically robust evidence of remote dynamic triggering after accounting for multiple comparisons and sensitivity to clustering and geographic selection.

## Repository Contents

- `main.tex` — LaTeX research paper
- `Global_Seismology_7Page_References.bib` — Scientific references
- `FIG/` — Eight main and two supplementary figure previews
- `opticajnl.cls` — LaTeX template class
- `paper.pdf` — Compiled seven-page research paper

The original Python analysis scripts and MiniSEED datasets are not included in this initial repository.

## Software and Tools

- Python
- ObsPy
- NumPy
- SciPy
- Pandas
- Matplotlib
- LaTeX / Overleaf

## Reproducing the Paper

Compile the LaTeX manuscript using:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Alternatively, upload the project files into Overleaf and select `main.tex` as the main document.

## Scientific Limitations

- Only three distant earthquakes were analyzed.
- Catalog magnitude completeness remains provisional.
- Dynamic-stress estimates are approximate proxies.
- Earthquake clustering and geographic selection influence some results.
- Instrument-response metadata require careful historical interpretation.
- Small earthquakes occurring during teleseismic wave passage were not independently detected.

The study does not establish a causal relationship between distant seismic waves and local earthquake occurrence.

## Data Availability

- USGS Earthquake Catalog: https://earthquake.usgs.gov/earthquakes/search/
- EarthScope Data Services: https://www.earthscope.org/

The manuscript contains additional information about processing methods and scientific references.

## Author

**Ahmed Sakib**  
Center for Earthquake Research and Information (CERI)  
University of Memphis, Tennessee, USA

## License and Attribution

No license has yet been assigned to this research project. The LaTeX template contains third-party files whose original license and attribution requirements should be checked before public redistribution.
