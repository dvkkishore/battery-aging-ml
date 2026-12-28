# Battery data and reproduction

Keep the original archives under `Data/Acquisition/raw/` or pass the input path where the script accepts one. The repository includes compact derived tables, source manifests and structural receipts used by the experiments. Units, source members, conditions and exclusions are described in the [data dictionary](Data_Dictionary.md) and [external pilot audit](External_Data_Audit.md).

## Source releases

| Study | Recorded payload and acquisition | What the project used |
|---|---|---|
| KIT, Luh & Blank | 333,402,624-byte processed results v2 BagIt. Save it as `raw/kit-results.bagit`. The publisher MD5 is `aa60c8fd08755a253ac7479dde41c93d`. [KIT processed release](https://radar.kit.edu/radar/en/dataset/CoNQplSNoVeXExyV) | 228 Li-ion cells in 76 triplicated conditions. Archived preparation yields 225 comparable forecast outcomes. |
| Klick, RWTH Aachen | 3,691,753,251-byte original ZIP. Save it as `raw/klick-aging.zip`. [RWTH release](https://publications.rwth-aachen.de/record/987579) | 79 archived sodium-ion IDs and 23 coarse conditions. The screened reference tables are included. Protocol and censoring restrict the learned comparisons. |
| Stroebl | 1,328,457,436 bytes selected within 1.5 GB. Use the included file IDs and publisher catalog. [Figshare release](https://doi.org/10.6084/m9.figshare.25975315) | Calendar entries and comparable later references. A cycling triplicate supports only a measurement and representation inspection. |
| ISU–ILCC | 47,949,205 bytes within 48 MB. Use the version 2 summaries in the pinned catalog. [ISU DataShare v2](https://iastate.figshare.com/articles/dataset/_b_ISU-ILCC_Battery_Aging_Dataset_b_/22582234/2) | Capacity and interpolated Q(V) summaries. Use the reconstructed test clock within each native protocol. |
| Bahrke | 812,452,529 bytes within the 2 GB pilot allowance. Use the pinned inventory for the three calendar visits. [mediaTUM release](https://doi.org/10.14459/2026mp1840745) | 24 sodium-ion serials and 23 scored cases. The Linux reader uses the verified text form of the measured reference. |

The [source attribution](Attribution.md) links the five CC BY 4.0 licence records and explains how the project processed the data. The archive fingerprints and analysis cohorts are in the [KIT audit receipt](Validation/kit_audit.json), [Klick audit receipt](Validation/klick_audit.json) and [independent-study receipt](Preprocessing/External_Validation/source_receipts.json).

## Verify and prepare measured inputs

Run the commands below from the repository root after setting up the environment in the [reproduction guide](../Documentation/Reproducibility.md). The output paths preserve the included derived tables.

```sh
mkdir -p .replay/data-checks Data/Acquisition/raw
python -m Data.Validation.validate_datasets kit Data/Acquisition/raw/kit-results.bagit --out .replay/data-checks/kit-audit.json
python -m Data.Validation.validate_datasets klick Data/Acquisition/raw/klick-aging.zip --inventory-only --out .replay/data-checks/klick-inventory.json
python -m Data.Preprocessing.extract_klick_references Data/Acquisition/raw/klick-aging.zip --phase dedicated --out .replay/data-checks/klick-reference.csv
python -m Data.Preprocessing.extract_klick_references Data/Acquisition/raw/klick-aging.zip --phase room_temperature --out .replay/data-checks/klick-rt-reference.csv
python -m Data.Preprocessing.prepare_kit Data/Acquisition/raw/kit-results.bagit --out .replay/data-checks/kit-prepared
```

Remove `--inventory-only` for the full structural parse of the Klick ZIP. The full parse streams the measured records and takes longer. KIT preparation enforces the original processed archive digest. Raw validation outputs may contain new output paths or run metadata. Compare substantive fields and eligible identities with the packaged receipts.

The knowledge-reuse comparison needs the exact inner EOC ZIP from the verified KIT payload. To stage just that inner file, run the snippet below.

```sh
python - <<'PY'
from pathlib import Path
from shutil import copyfile
from Data.Validation.load_datasets import kit_payload

raw = Path("Data/Acquisition/raw")
destination = raw / "10.35097-1969"
destination.mkdir(parents=True, exist_ok=True)
with kit_payload(raw / "kit-results.bagit") as source:
    copyfile(source / "cell_eocv2.zip", destination / "cell_eocv2.zip")
PY
```

## Reacquire the approved external pilots

The default acquisition scripts use the published file selections and enforce the original caps. They verify the expected publisher sizes and hashes. The local catalogs and selector files are included so the reproduced inventory does not depend on newly published files.

```sh
python -m Data.Acquisition.acquire_figshare_pilots
python -m Data.Acquisition.acquire_bahrke_pilot
python -m Data.Preprocessing.prepare_external --out .replay/external-prepared
python -m Data.Preprocessing.extract_waveforms --out .replay/waveform-prepared
```

External preparation checks the pilot download receipts before parsing. Waveform extraction uses the published eligibility and forecast receipts to recover comparable measured reference segments. The extractor reads the source ZIPs and Bahrke text files in the staged publisher structure. Independent validation uses each study's reference and timing contract, including the ISU reconstructed test-time windows. Allow at least 7 GB for the five source releases and extra space for derived files and scratch work.
