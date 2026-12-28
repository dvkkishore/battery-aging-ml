# Dataset sources and attribution

The five source releases below are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The original archives are available from the publishers. This repository includes compact processed inputs and the analysis outputs needed to inspect and reproduce the archived experiments. The data licences apply to the source material represented in those files.

| Study and release | Source and licence evidence |
|---|---|
| KIT result data, version 2 | Matthias Luh and Thomas Blank (2024). *Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell*. [Version 2 DOI](https://doi.org/10.35097/1969) · [KIT publisher record and licence](https://publikationen.bibliothek.kit.edu/en/1000169196) |
| Klick sodium-ion data | Sebastian Klick, Hendrik Laurenz Laufen, Moritz Fabian Schütte, Bowen Qian, Katharina Lilith Quade, Christiane Rahe, Matthieu Dubarry and Dirk Uwe Sauer (2025). *Data: Failure Mode and Degradation Analysis of a Commercial Sodium-Ion Battery With Severe Gassing Issue*. [Dataset DOI](https://doi.org/10.18154/RWTH-2024-05745) · [RWTH publisher record and licence](https://publications.rwth-aachen.de/record/987579) |
| Stroebl, Figshare version 1 | Florian Stroebl, Ronny Petersohn, Barbara Schricker, Florian Schaeufl, Oliver Bohlen and Herbert Palm (2024). *Multi-Stage Lithium Ion Battery Aging Study*. [Version 1 deposit](https://doi.org/10.6084/m9.figshare.25975315.v1) · [Authors' data records and licence statement](https://www.nature.com/articles/s41597-024-03859-z) |
| ISU–ILCC, version 2 | Adam Thelen, Tingkai Li, Jinqiang Liu, Chad Tischer and Chao Hu (2023). *ISU-ILCC Battery Aging Dataset*. [Version 2 deposit](https://doi.org/10.25380/iastate.22582234.v2) · [Publisher metadata and licence](https://api.figshare.com/v2/articles/22582234/versions/2) |
| Bahrke, mediaTUM version 1.0 | Julius Bahrke, Mathias Rehm, Johannes Natterer, Caroline Wendlandt and Andreas Jossen (2026). *Aging data for commercial sodium-ion batteries, including Check-ups and degradation mode analysis*. [Version 1.0 deposit](https://doi.org/10.14459/2026mp1840745) · [Deposit rights metadata](https://api.datacite.org/dois/10.14459/2026mp1840745) |

## What changed in the included data

- **KIT:** The preprocessing selected comparable reference visits, applied forecast eligibility rules and derived exposure features and normalised retention. Some tables retain physical identifiers and measured values to support checks of cohort membership and derived outcomes.
- **Klick:** The reference extracts select and summarise comparable phases and visits from the chamber and room-temperature records. Missing measurements and current-interrupt-device events constrain the eligible cohorts.
- **Stroebl:** The pilot selects calendar assignments and a cycling triplicate, aligns reference phases and visit times, and computes a compact reference ledger and waveform features.
- **ISU–ILCC:** The pilot reconstructs the study's test clock from publisher summaries, separates the two native visit contracts, and extracts aligned capacity and interpolated Q(V) features.
- **Bahrke:** The pilot reads three selected calendar visits from measured text files, identifies comparable reference phases, and computes the reference measurements and waveform features used in the calendar comparisons.

[Prepared inputs](Preprocessing/) hold the compact normalised and selected data. [Validation](Validation/) holds the KIT/Klick audit manifests and Klick reference extracts. [Acquisition](Acquisition/) holds publisher file inventories and selection records. The versioned [external source receipt](Preprocessing/External_Validation/source_receipts.json) identifies the files selected for each pilot. The [data dictionary](Data_Dictionary.md) and [external audit](External_Data_Audit.md) explain the fields, units and exclusions.

[Results tables and figures](../Results/README.md) and the [engineering journey figures](../Documentation/Engineering_Journey.md) are project outputs derived from the credited studies. These include split assignments, predictions, retained measured outcomes, replay summaries, plot aggregations and diagrams. The results preserve the original scored cohorts and study-specific units. The checkpoint compatibility analysis records an overlap check on the publicly described pretraining cohorts. It does not redistribute checkpoints or their training data.
