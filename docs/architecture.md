# Architecture

Pipeline:
- Data (sensor) -> Preprocessing -> Feature engineering -> Models (risk classifier, eco regressor) -> UI / API / Alerts

Storage:
- local csv (data/) in Phase 1
- later: encrypted trip logs, cloud storage

Notes:
- For Phase 1 we simulate data. Real integration requires reading from CAN bus / OBD-II / smartphone sensors.
