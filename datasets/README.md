# Datasets Directory

- `synthetic/`: Generated `AXIOM-DiagBench` trajectories stored as Apache Parquet.
- `external/`: Imported public benchmarks (e.g., NonlinearBenchmark, Stuttgart coupled MSD).
- `manifests/`: Checksummed metadata manifests (`source`, `time_units`, `physical_units`, `sampling_frequency_hz`, `missing_value_policy`, `noise_assumptions`, `preprocessing_history`, `sha256`).

Bulk `.parquet` files are gitignored; manifests and schemas are version-controlled.
