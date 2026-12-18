# Data

Raw datasets are gitignored rather than committed to the repository:

- `data/telemetry_dataset.csv`: recorded Mininet SDN telemetry (required for retraining the legacy LSTM/GRU/DQN models or running `replay_simulator.py`; available on the `sdn-course-project` branch or GitHub Releases).
- `data/azure_functions_2019/`: Microsoft Azure Functions 2019 trace for the autoscaling benchmark. See [AUTOSCALING.md](../AUTOSCALING.md#real-traffic-azure-functions-2019) for download and verification instructions.
