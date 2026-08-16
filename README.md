# 🤖 Amazon Bedrock AgentCore FAQ Agent

An AI agent I built on **Amazon Bedrock AgentCore**, a fully managed service for building and deploying intelligent agents. This repo contains three progressive agent implementations that leverage language models, RAG (Retrieval-Augmented Generation), and long-term memory — deployed as a serverless container on AWS.

## 📚 Project Structure

Three implementations of increasing complexity:

1. **`00_langgraph_agent.py`** - Basic LangGraph agent with FAQ search capabilities using LangChain
2. **`01_agentcore_runtime.py`** - AgentCore runtime integration with tool-based FAQ search and query reformulation
3. **`02_agentcore_memory.py`** - Advanced agent with memory management for maintaining conversation history and user preferences

Each example uses the **Lauki Q&A dataset** (`lauki_qna.csv`) as a knowledge base for the agent to search and provide answers to user questions.

## 🏗️ Architecture

![AgentCore FAQ Agent Architecture](./architecture.png)

## 🛠️ **Set-up & Pre-requisites**

### System Requirements

- **Python**: 3.13 or newer (see [python.org/downloads](https://www.python.org/downloads/) to install)
- **Operating System**: Windows, macOS, or Linux
- **uv**: Ultra-fast Python package installer and resolver

Check your Python version:
```bash
python --version
```

Install uv:
```bash
pip install uv
```
Or follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

### AWS Account & Credentials

- An **AWS account** with access to Amazon Bedrock
- **AWS credentials** configured (see [AWS CLI Configuration](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-quickstart.html))
- Region set to a supported AgentCore region (deployed here in `ap-south-1`)

### API Keys

- **GROQ API Key**: Required for accessing the Groq LLM service
  - Sign up at [console.groq.com](https://console.groq.com)
  - Create an API key in your account settings
- ~~HuggingFace API key~~ — not needed. This project uses `FastEmbedEmbeddings` (ONNX-based, runs locally) instead of HuggingFace/`sentence-transformers`, so there's no HF key or account required.

## 📦 Installation

### Step 1: Clone the Repository

```bash
git clone <your-repo-url>
cd <repo-folder>
```

### Step 2: Install Dependencies

#### Option A: Using uv with pyproject.toml (Recommended)

```bash
uv sync
```

This installs all dependencies specified in `pyproject.toml`.

#### Option B: Using pip in a virtual environment

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate       # macOS/Linux

pip install -e .
```

### Step 3: Configure Environment Variables

Copy `.sample_env` to `.env` in the project root directory and add your key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## ▶️ Running the Agents

### Example 1: Basic LangGraph Agent

A simple agent implementation using LangGraph with FAQ search capabilities:

```bash
python 00_langgraph_agent.py
```

This runs an agent that answers a sample question using semantic search over the FAQ knowledge base.

### Example 2: AgentCore Runtime Agent

An agent deployed in the AgentCore runtime with tool-based search and query reformulation.

Test locally first:
```bash
python 01_agentcore_runtime.py
```

Deploy the agent:

```bash
agentcore launch --env GROQ_API_KEY=your_groq_api_key_here
```

Test the deployed agent:

```bash
agentcore invoke "Explain roaming activation"
```

This example demonstrates:

- Tool definitions for FAQ search
- Query reformulation for complex questions
- AgentCore entrypoint for production deployment

### Example 3: AgentCore with Memory

An advanced agent with conversation memory and user preferences.

Deploy the agent:

```bash
agentcore launch --env GROQ_API_KEY=your_groq_api_key_here
```

Test the deployed agent:

```bash
agentcore invoke "What's the return policy?"
```

This example demonstrates:

- Persistent memory using AgentCore Memory
- Pre and post-model hooks for memory management (`before_model` / `after_model`)
- Session-based conversation tracking
- User preference retrieval

## ⚙️ Troubleshooting

### Issue: Docker image exceeds AgentCore's 2GB size limit
**Cause**: `HuggingFaceEmbeddings` pulls in PyTorch as a dependency — easily 1.5–2.5GB on its own.
**Solution**: This project uses `FastEmbedEmbeddings` instead (ONNX-based, no PyTorch), which keeps the deployed image well under the limit with no changes needed to the FAISS retrieval logic.

### Issue: `agentcore launch` fails with a stale `pyproject.toml not found` error
**Cause**: `.bedrock_agentcore.yaml`'s `source_path`/`entrypoint` pointing at an old project folder location.
**Solution**: If you rename or move your project folder, update `source_path` and `entrypoint` in `.bedrock_agentcore.yaml` to match.

### Issue: Agent invocation fails silently or errors on the LLM call
**Cause**: `GROQ_API_KEY` not passed to the deployed runtime (`.env` is intentionally excluded from the container).
**Solution**: Always pass it explicitly at deploy time: `agentcore launch --env GROQ_API_KEY=your_key`

### Issue: Python version error
**Solution**: Ensure you have Python 3.13 or newer installed:
```bash
python --version
```

### Issue: Missing `GROQ_API_KEY`
**Solution**: Verify your `.env` file contains the key and is in the project root:
```bash
cat .env
```

### Issue: FAISS installation fails
**Solution**: Install the CPU version explicitly:
```bash
uv pip install --upgrade faiss-cpu
```

### Issue: AWS credentials not found
**Solution**: Configure AWS credentials using AWS CLI:
```bash
aws configure
```

## 📚 Additional Resources

- [Amazon Bedrock AgentCore](https://aws.amazon.com/bedrock/agentcore/)
- [Amazon Bedrock AgentCore Documentation](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-toolkit.html)
- [Amazon Bedrock AgentCore Samples](https://github.com/awslabs/amazon-bedrock-agentcore-samples)
