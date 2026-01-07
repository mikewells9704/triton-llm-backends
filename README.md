# Deploying Mistral 7B on EKS with NVIDIA Triton and vLLM

This guide walks you through deploying a production-ready LLM inference stack on Amazon EKS with private networking. By the end, you'll understand how Triton Inference Server, vLLM, and Kubernetes work together to serve large language models.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Prerequisites](#prerequisites)
3. [Understanding the Components](#understanding-the-components)
4. [Step 1: Create the EKS Cluster](#step-1-create-the-eks-cluster)
5. [Step 2: Deploy Kubernetes Resources](#step-2-deploy-kubernetes-resources)
6. [Step 3: Deploy the Bastion EC2](#step-3-deploy-the-bastion-ec2)
7. [Step 4: Test the Deployment](#step-4-test-the-deployment)
8. [Step 5: Monitor and Debug](#step-5-monitor-and-debug)
9. [Cleanup](#cleanup)
10. [Learning Resources](#learning-resources)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              AWS VPC (Private)                               │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         EKS Cluster (Private)                          │ │
│  │  ┌──────────────────────────────────────────────────────────────────┐  │ │
│  │  │                    GPU Node (g5.2xlarge)                          │  │ │
│  │  │  ┌────────────────────────────────────────────────────────────┐  │  │ │
│  │  │  │              Triton Inference Server                        │  │  │ │
│  │  │  │  ┌──────────────────────────────────────────────────────┐  │  │  │ │
│  │  │  │  │              vLLM Backend                              │  │  │  │ │
│  │  │  │  │  ┌────────────────────────────────────────────────┐  │  │  │  │ │
│  │  │  │  │  │         Mistral 7B Model                        │  │  │  │  │ │
│  │  │  │  │  │    (loaded on NVIDIA A10G GPU)                  │  │  │  │  │ │
│  │  │  │  │  └────────────────────────────────────────────────┘  │  │  │  │ │
│  │  │  │  └──────────────────────────────────────────────────────┘  │  │  │ │
│  │  │  └────────────────────────────────────────────────────────────┘  │  │ │
│  │  └──────────────────────────────────────────────────────────────────┘  │ │
│  │                              │                                          │ │
│  │                    ┌─────────┴─────────┐                               │ │
│  │                    │  ClusterIP Service │                               │ │
│  │                    │   :8000 (HTTP)     │                               │ │
│  │                    │   :8001 (gRPC)     │                               │ │
│  │                    │   :8002 (metrics)  │                               │ │
│  │                    └─────────┬─────────┘                               │ │
│  └──────────────────────────────┼─────────────────────────────────────────┘ │
│                                 │                                            │
│  ┌──────────────────────────────┼───────────────────────────────────────┐   │
│  │                    Bastion EC2 (t3.micro)                             │   │
│  │                    - No public IP                                     │   │
│  │                    - Access via Session Manager                       │   │
│  │                    - kubectl + curl installed                         │   │
│  └───────────────────────────────────────────────────────────────────────┘   │
│                                 │                                            │
└─────────────────────────────────┼────────────────────────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │   AWS Session Manager      │
                    │   (Your local machine)     │
                    └───────────────────────────┘
```

**What each component does:**

- **EKS (Private)**: Managed Kubernetes with nodes in private subnets only
- **g5.2xlarge**: EC2 instance with NVIDIA A10G GPU (24GB VRAM) — runs the model
- **Triton Inference Server**: NVIDIA's model serving platform — handles HTTP/gRPC requests, batching, metrics
- **vLLM Backend**: High-performance LLM inference engine — provides PagedAttention and continuous batching
- **Mistral 7B**: The actual language model weights (~14GB)
- **Bastion EC2**: Private instance for accessing the cluster via Session Manager
- **ClusterIP Service**: Internal-only service (no public exposure)

---

## Prerequisites

Before starting, ensure you have:

1. **AWS CLI** configured with appropriate permissions
   ```bash
   aws sts get-caller-identity  # Verify you're authenticated
   ```

2. **Session Manager plugin** installed
   ```bash
   # macOS
   brew install --cask session-manager-plugin
   
   # Or download from AWS:
   # https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html
   ```

3. **eksctl** installed (v0.215.0+)
   ```bash
   brew install eksctl  # macOS
   # or see https://eksctl.io/installation/
   ```

4. **kubectl** installed
   ```bash
   brew install kubectl  # macOS
   ```

5. **HuggingFace account** with:
   - An access token from https://huggingface.co/settings/tokens
   - Accepted license for Mistral at https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3

6. **AWS quota** for g5.2xlarge instances in us-east-2
   - Check at: EC2 → Limits → Running On-Demand G and VT instances

---

## Understanding the Components

### What is Triton Inference Server?

Triton is NVIDIA's open-source inference serving platform. Think of it as a "web server for ML models." It provides:

- **Multiple protocol support**: HTTP, gRPC, and native C++ API
- **Multi-framework support**: TensorFlow, PyTorch, ONNX, vLLM, TensorRT, and more
- **Dynamic batching**: Combines multiple requests for GPU efficiency (disabled for vLLM)
- **Model management**: Load/unload models, A/B testing, model versioning
- **Metrics**: Prometheus-compatible metrics for monitoring

### What is vLLM?

vLLM is a high-performance inference engine specifically for LLMs. Key innovations:

- **PagedAttention**: Manages GPU memory like an OS manages RAM — no wasted memory
- **Continuous batching**: Dynamically adds/removes requests from batches (more efficient than Triton's dynamic batching)
- **Optimized CUDA kernels**: Fast attention and sampling operations

When combined with Triton, vLLM acts as a "backend" — Triton handles the network layer while vLLM handles the actual model execution.

### Why this combination?

| Approach | Pros | Cons |
|----------|------|------|
| vLLM standalone | Simple, fast | Limited protocol support, no model management |
| Triton + TensorRT-LLM | Maximum performance | Complex setup, model conversion required |
| **Triton + vLLM** | Easy setup, good performance, production features | Slightly less optimized than TensorRT-LLM |

We're using Triton + vLLM because it balances ease of use with production readiness.

---

## Step 1: Create the EKS Cluster

The cluster configuration (`eks-cluster.yaml`) creates a private EKS cluster in us-east-2 with:
- Kubernetes 1.32 with AmazonLinux2 AMI
- Private networking (nodes in private subnets)
- Single g5.2xlarge GPU node
- OIDC enabled for IAM roles

```bash
# Create the cluster (~15-20 minutes)
eksctl create cluster -f eks-cluster.yaml
```

What happens behind the scenes:
1. Creates a VPC with public/private subnets
2. Provisions the EKS control plane
3. Launches the g5.2xlarge instance in a private subnet
4. Installs the NVIDIA device plugin (auto-detected from GPU instance)
5. Configures your local kubectl context

### Verify the Cluster

```bash
# Check nodes are ready
kubectl get nodes
# Expected: One node in "Ready" status

# Verify GPU is detected
kubectl describe node | grep -A10 "Allocatable:"
# Look for: nvidia.com/gpu: 1

# Confirm NVIDIA device plugin is running
kubectl get pods -n kube-system -l name=nvidia-device-plugin-ds
# Expected: One pod in "Running" status
```

---

## Step 2: Deploy Kubernetes Resources

### 2.1 Add Your HuggingFace Token

Edit `k8s/hf-secret.yaml` and replace `<YOUR_HUGGINGFACE_TOKEN>` with your actual token.

### 2.2 Deploy All Resources

```bash
kubectl apply -f k8s/
```

This deploys:
- **Namespace**: `triton-inference` — isolates resources
- **Secret**: HuggingFace token for model download
- **ConfigMap**: Triton and vLLM configuration files
- **Deployment**: Triton server with vLLM backend
- **Service**: ClusterIP (internal only, no public exposure)

**Note**: Due to Kubernetes resource ordering, you may see errors about the namespace not being found on first apply. This is normal — just run the command again:

```bash
# If you see namespace errors, run again
kubectl apply -f k8s/
```

### 2.3 Watch the Deployment

```bash
# Watch pod status (Ctrl+C to exit)
kubectl get pods -n triton-inference -w

# Once the pod is Running, watch the logs
kubectl logs -f deployment/triton-vllm-mistral -n triton-inference
```

You'll see:
1. `Pulling image...` — downloading the Triton container (~15GB, cached after first pull)
2. `Starting to load model...` — vLLM downloading Mistral from HuggingFace (~14GB)
3. `Loading model weights...` — loading into GPU memory
4. `successfully loaded 'mistral'` — model ready!
5. `Started HTTPService at 0.0.0.0:8000` — ready to serve!

First deployment takes 10-15 minutes (image pull + model download). Subsequent restarts are faster (~2-3 minutes) since the image is cached on the node.

---

## Step 3: Deploy the Bastion EC2

Since the cluster is private, we use a bastion EC2 instance to access it. The bastion:
- Has no public IP
- Is accessed via AWS Session Manager (no SSH keys needed)
- Has kubectl pre-installed
- Has IAM permissions to access EKS

### 3.1 Get VPC and Subnet IDs

```bash
# Get the VPC ID from EKS
VPC_ID=$(aws eks describe-cluster \
  --name mistral-inference-cluster \
  --region us-east-2 \
  --query 'cluster.resourcesVpcConfig.vpcId' \
  --output text)

# Get a private subnet ID
SUBNET_ID=$(aws ec2 describe-subnets \
  --region us-east-2 \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=tag:Name,Values=*Private*" \
  --query 'Subnets[0].SubnetId' \
  --output text)

echo "VPC: $VPC_ID"
echo "Subnet: $SUBNET_ID"
```

### 3.2 Deploy the CloudFormation Stack

```bash
aws cloudformation deploy \
  --template-file bastion/bastion-ec2.yaml \
  --stack-name triton-bastion \
  --parameter-overrides VpcId=$VPC_ID SubnetId=$SUBNET_ID \
  --capabilities CAPABILITY_NAMED_IAM \
  --region us-east-2
```

### 3.3 Get Stack Outputs

```bash
# Get instance ID and security group
aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region us-east-2 \
  --query 'Stacks[0].Outputs' \
  --output table
```

### 3.4 Configure Security Groups

The bastion needs network access to both the EKS API server and the EKS nodes:

```bash
# Get security group IDs
BASTION_SG=$(aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region us-east-2 \
  --query 'Stacks[0].Outputs[?OutputKey==`SecurityGroupId`].OutputValue' \
  --output text)

# EKS cluster security group (for kubectl API access)
EKS_CLUSTER_SG=$(aws eks describe-cluster \
  --name mistral-inference-cluster \
  --region us-east-2 \
  --query 'cluster.resourcesVpcConfig.clusterSecurityGroupId' \
  --output text)

# EKS node security group (for Triton port access)
EKS_NODE_SG=$(aws ec2 describe-security-groups \
  --region us-east-2 \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=*ClusterSharedNode*" \
  --query 'SecurityGroups[0].GroupId' \
  --output text)

echo "Bastion SG: $BASTION_SG"
echo "EKS Cluster SG: $EKS_CLUSTER_SG"
echo "EKS Node SG: $EKS_NODE_SG"

# Allow bastion to reach EKS API (port 443)
aws ec2 authorize-security-group-ingress \
  --region us-east-2 \
  --group-id $EKS_CLUSTER_SG \
  --protocol tcp \
  --port 443 \
  --source-group $BASTION_SG

# Allow bastion to reach Triton on EKS nodes (ports 8000-8002)
aws ec2 authorize-security-group-ingress \
  --region us-east-2 \
  --group-id $EKS_NODE_SG \
  --protocol tcp \
  --port 8000-8002 \
  --source-group $BASTION_SG
```

### 3.5 Grant Bastion IAM Role Access to Kubernetes

The bastion's IAM role needs to be mapped to a Kubernetes user:

```bash
eksctl create iamidentitymapping \
  --cluster mistral-inference-cluster \
  --region us-east-2 \
  --arn arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/triton-bastion-role \
  --group system:masters \
  --username bastion-admin
```

---

## Step 4: Test the Deployment

### 4.1 Connect to the Bastion

```bash
# Get instance ID
INSTANCE_ID=$(aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region us-east-2 \
  --query 'Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue' \
  --output text)

# Connect via Session Manager
aws ssm start-session --target $INSTANCE_ID --region us-east-2
```

Or connect via AWS Console: EC2 → Instances → Select instance → Connect → Session Manager

### 4.2 Configure kubectl on the Bastion

```bash
# Switch to bash (Session Manager starts in sh)
bash

# Configure kubectl
aws eks update-kubeconfig --name mistral-inference-cluster --region us-east-2

# Verify connection
kubectl get pods -n triton-inference
```

### 4.3 Port Forward and Test

```bash
# Start port forward in background
kubectl port-forward svc/triton-vllm-service 8000:8000 -n triton-inference &

# Wait for connection
sleep 2

# Test health endpoint
curl localhost:8000/v2/health/ready

# Test inference
curl -X POST localhost:8000/v2/models/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text_input": "What is the capital of France?",
    "parameters": {
      "stream": false,
      "temperature": 0.7,
      "max_tokens": 100
    }
  }'
```

Expected response:
```json
{
  "model_name": "mistral",
  "model_version": "1",
  "text_output": "The capital of France is Paris..."
}
```

### 4.4 Test with Different Parameters

```bash
# Code generation
curl -X POST localhost:8000/v2/models/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text_input": "Write a Python function to reverse a string:",
    "parameters": {"max_tokens": 150}
  }'

# Creative (higher temperature)
curl -X POST localhost:8000/v2/models/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text_input": "Write a haiku about Kubernetes:",
    "parameters": {"temperature": 0.9, "max_tokens": 50}
  }'

# Deterministic (temperature=0)
curl -X POST localhost:8000/v2/models/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text_input": "What is 2+2?",
    "parameters": {"temperature": 0, "max_tokens": 10}
  }'
```

---

## Step 5: Monitor and Debug

### 5.1 View vLLM Metrics

```bash
# On the bastion, port forward metrics
kubectl port-forward svc/triton-vllm-service 8002:8002 -n triton-inference &

# Fetch vLLM metrics
curl localhost:8002/metrics | grep vllm
```

Key metrics to watch:
- `vllm:time_to_first_token_seconds` — latency until first token
- `vllm:time_per_output_token_seconds` — generation speed
- `vllm:prompt_tokens_total` — total input tokens processed
- `vllm:generation_tokens_total` — total output tokens generated

### 5.2 Check GPU Utilization

```bash
# Exec into the pod
kubectl exec -it deployment/triton-vllm-mistral -n triton-inference -- nvidia-smi
```

### 5.3 Common Issues

| Symptom | Cause | Solution |
|---------|-------|----------|
| Pod stuck in `Pending` | No GPU available | Check node has GPU: `kubectl describe node` |
| Pod stuck in `ContainerCreating` | Image pulling | Wait ~5 min for 15GB image download |
| Pod `OOMKilled` | Out of memory | Reduce `gpu_memory_utilization` in model.json |
| `401 Unauthorized` in logs | Bad HF token | Verify token and license acceptance |
| `CUDA out of memory` | Model too large | Use smaller model or larger instance |
| `/dev/shm` errors | Missing shm volume | Ensure shm volume is mounted |
| `failed to load all models` | Config issue | Check model directory structure in logs |
| kubectl timeout from bastion | Security group | Add rule for bastion → EKS cluster SG port 443 |

### 5.4 View Detailed Logs

```bash
# All logs
kubectl logs deployment/triton-vllm-mistral -n triton-inference

# Follow logs in real-time
kubectl logs -f deployment/triton-vllm-mistral -n triton-inference

# Previous container logs (if it crashed)
kubectl logs deployment/triton-vllm-mistral -n triton-inference --previous
```

---

## Cleanup

```bash
# Delete the bastion
aws cloudformation delete-stack --stack-name triton-bastion --region us-east-2

# Delete Kubernetes resources
kubectl delete -f k8s/

# Delete the EKS cluster (~10 minutes)
eksctl delete cluster -f eks-cluster.yaml
```

---

## Learning Resources

### Triton Inference Server
- [Triton Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html)
- [Triton GitHub](https://github.com/triton-inference-server/server)
- [vLLM Backend](https://github.com/triton-inference-server/vllm_backend)

### vLLM
- [vLLM Documentation](https://docs.vllm.ai/)
- [vLLM GitHub](https://github.com/vllm-project/vllm)
- [PagedAttention Paper](https://arxiv.org/abs/2309.06180)

### EKS and Kubernetes
- [eksctl Documentation](https://eksctl.io/)
- [EKS Best Practices](https://aws.github.io/aws-eks-best-practices/)
- [Kubernetes GPU Scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

---

## Troubleshooting Notes

### ConfigMap subPath Mounts
When using `subPath` to mount individual files from a ConfigMap, the parent directories must exist. The deployment uses a shell command to create `/models/mistral/1` before starting Triton:

```yaml
command:
  - sh
  - -c
  - |
    mkdir -p /models/mistral/1
    exec tritonserver --model-repository=/models ...
```

### EKS Version Compatibility
- EKS 1.32 works with AmazonLinux2 AMI
- EKS 1.34+ requires AmazonLinux2023 or Bottlerocket AMI
- Don't use `privateCluster.enabled: true` with `clusterEndpoints` — they conflict

### Security Group Requirements
The bastion needs access to:
1. **EKS Cluster Security Group** on port 443 (for kubectl API calls)
2. **EKS Node Security Group** on ports 8000-8002 (for Triton access via port-forward)

### IAM Identity Mapping
The bastion's IAM role must be mapped to a Kubernetes user via `eksctl create iamidentitymapping` for kubectl to work.
