# Models

Binary model weights (`*.pth`, `*.onnx`, `*.zip`) are gitignored rather than committed to the repository.

Generate them locally from `data/telemetry_dataset.csv`:

```bash
python -m predictive_activation.train.forecaster --arch lstm
python -m predictive_activation.train.forecaster --arch gru
python -m predictive_activation.train.rl_agent
python -m predictive_activation.optimize
```
