# Bastion EC2 for Triton Access

This bastion EC2 instance lets you access the Triton inference API from within the VPC using AWS Session Manager — no SSH keys, no public IPs, no open ports.

## Prerequisites

- EKS cluster deployed (to get VPC and subnet IDs)
- AWS CLI configured
- Session Manager plugin installed:
  ```bash
  # macOS
  brew install --cask session-manager-plugin
  
  # Or download from AWS:
  # https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html
  ```

## Deploy the Bastion

### 1. Get VPC and Subnet IDs from EKS

```bash
# Set your region
REGION=us-east-2

# Get the VPC ID
VPC_ID=$(aws eks describe-cluster \
  --name mistral-inference-cluster \
  --region $REGION \
  --query 'cluster.resourcesVpcConfig.vpcId' \
  --output text)

# Get a private subnet ID
SUBNET_ID=$(aws ec2 describe-subnets \
  --region $REGION \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=tag:Name,Values=*Private*" \
  --query 'Subnets[0].SubnetId' \
  --output text)

echo "VPC: $VPC_ID"
echo "Subnet: $SUBNET_ID"
```

### 2. Deploy the CloudFormation Stack

```bash
aws cloudformation deploy \
  --template-file bastion/bastion-ec2.yaml \
  --stack-name triton-bastion \
  --parameter-overrides VpcId=$VPC_ID SubnetId=$SUBNET_ID \
  --capabilities CAPABILITY_NAMED_IAM \
  --region $REGION
```

**Note**: Use `CAPABILITY_NAMED_IAM` (not `CAPABILITY_IAM`) because the template creates a role with a specific name.

### 3. Get Stack Outputs

```bash
aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region $REGION \
  --query 'Stacks[0].Outputs' \
  --output table
```

### 4. Configure Security Groups

The bastion needs to reach both the EKS API server (for kubectl) and the EKS nodes (for Triton):

```bash
# Get security group IDs
BASTION_SG=$(aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region $REGION \
  --query 'Stacks[0].Outputs[?OutputKey==`SecurityGroupId`].OutputValue' \
  --output text)

# EKS cluster security group (for kubectl API access on port 443)
EKS_CLUSTER_SG=$(aws eks describe-cluster \
  --name mistral-inference-cluster \
  --region $REGION \
  --query 'cluster.resourcesVpcConfig.clusterSecurityGroupId' \
  --output text)

# EKS node security group (for Triton port access)
EKS_NODE_SG=$(aws ec2 describe-security-groups \
  --region $REGION \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=*ClusterSharedNode*" \
  --query 'SecurityGroups[0].GroupId' \
  --output text)

echo "Bastion SG: $BASTION_SG"
echo "EKS Cluster SG: $EKS_CLUSTER_SG"
echo "EKS Node SG: $EKS_NODE_SG"

# Allow bastion to reach EKS API server (required for kubectl)
aws ec2 authorize-security-group-ingress \
  --region $REGION \
  --group-id $EKS_CLUSTER_SG \
  --protocol tcp \
  --port 443 \
  --source-group $BASTION_SG

# Allow bastion to reach Triton on EKS nodes (required for port-forward)
aws ec2 authorize-security-group-ingress \
  --region $REGION \
  --group-id $EKS_NODE_SG \
  --protocol tcp \
  --port 8000-8002 \
  --source-group $BASTION_SG
```

### 5. Grant Kubernetes Access to Bastion Role

The bastion's IAM role needs to be mapped to a Kubernetes user:

```bash
# Get the role ARN from stack outputs
ROLE_ARN=$(aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region $REGION \
  --query 'Stacks[0].Outputs[?OutputKey==`RoleArn`].OutputValue' \
  --output text)

# Create the IAM identity mapping
eksctl create iamidentitymapping \
  --cluster mistral-inference-cluster \
  --region $REGION \
  --arn $ROLE_ARN \
  --group system:masters \
  --username bastion-admin
```

## Connect to the Bastion

### Option 1: AWS CLI

```bash
INSTANCE_ID=$(aws cloudformation describe-stacks \
  --stack-name triton-bastion \
  --region $REGION \
  --query 'Stacks[0].Outputs[?OutputKey==`InstanceId`].OutputValue' \
  --output text)

aws ssm start-session --target $INSTANCE_ID --region $REGION
```

### Option 2: AWS Console

1. Go to **EC2 → Instances** in us-east-2
2. Select the `triton-bastion` instance
3. Click **Connect** → **Session Manager** → **Connect**

## Access Triton from the Bastion

Once connected to the bastion:

```bash
# Switch to bash (Session Manager starts in sh)
bash

# Configure kubectl
aws eks update-kubeconfig --name mistral-inference-cluster --region us-east-2

# Verify connection
kubectl get pods -n triton-inference

# Port forward Triton service
kubectl port-forward svc/triton-vllm-service 8000:8000 -n triton-inference &

# Wait for connection
sleep 2

# Test health
curl localhost:8000/v2/health/ready

# Test inference
curl -X POST localhost:8000/v2/models/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text_input": "What is the capital of France?",
    "parameters": {"max_tokens": 100}
  }'
```

## Troubleshooting

### "AccessDeniedException: eks:DescribeCluster"

The bastion IAM role doesn't have EKS permissions. This should be fixed in the latest CloudFormation template. If using an older version, update the stack:

```bash
aws cloudformation update-stack \
  --stack-name triton-bastion \
  --template-body file://bastion/bastion-ec2.yaml \
  --parameters ParameterKey=VpcId,ParameterValue=$VPC_ID ParameterKey=SubnetId,ParameterValue=$SUBNET_ID \
  --capabilities CAPABILITY_NAMED_IAM \
  --region $REGION
```

### "dial tcp: i/o timeout" when running kubectl

The bastion can't reach the EKS API server. Add the security group rule:

```bash
aws ec2 authorize-security-group-ingress \
  --region $REGION \
  --group-id $EKS_CLUSTER_SG \
  --protocol tcp \
  --port 443 \
  --source-group $BASTION_SG
```

### "error: You must be logged in to the server (Unauthorized)"

The bastion's IAM role isn't mapped to a Kubernetes user. Run:

```bash
eksctl create iamidentitymapping \
  --cluster mistral-inference-cluster \
  --region $REGION \
  --arn $ROLE_ARN \
  --group system:masters \
  --username bastion-admin
```

### Port forward fails or curl can't connect

1. Check the port-forward is running: `jobs`
2. If it exited, check for errors and restart it
3. Ensure the Triton pod is running: `kubectl get pods -n triton-inference`

## Cleanup

```bash
aws cloudformation delete-stack --stack-name triton-bastion --region us-east-2
```

This removes the EC2 instance, security group, and IAM role. The security group rules added to EKS security groups will become orphaned but harmless (they reference a deleted security group).
