# Triton Model Config Reference

These files are **reference examples** showing the full Triton/vLLM configuration options. The actual deployment uses the simplified configs in `k8s/model-configmap.yaml`.

## Files

- `config.pbtxt` - Full Triton model configuration with explicit input/output definitions
- `model.json` - vLLM engine configuration

## Why the k8s ConfigMap uses simpler configs

The vLLM backend auto-generates input/output tensor definitions, so you don't need to specify them manually. The minimal config in `k8s/model-configmap.yaml` is sufficient:

```protobuf
backend: "vllm"

instance_group [
  {
    count: 1
    kind: KIND_MODEL
  }
]
```

## When to use the full config

Use the verbose `config.pbtxt` in this directory if you need to:
- Customize input/output tensor names
- Add model warmup configurations
- Enable custom metrics reporting
- Set specific batching parameters

## Config file locations in Triton

Triton expects this directory structure:
```
/models/
  <model-name>/
    config.pbtxt          # Triton model config
    1/                    # Version 1
      model.json          # vLLM engine config (or model.py for custom backends)
```
