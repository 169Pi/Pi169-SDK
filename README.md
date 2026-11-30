# Pi169 Python SDK

[![PyPI](https://img.shields.io/badge/PyPI-pi169-blue)](https://pypi.org/project/pi169/)

Pi169 is the official Python SDK and CLI for **169Pi** models, including **Alpie Core (`alpie-32b`)**—a fine-tuned 32B pure-reasoning model running in native 4-bit precision—and **Alpie Seed (`alpie_seed`)**—a 9B multimodal model supporting text, images, video, and tool calling. It provides a production-ready interface for synchronous, asynchronous, and streaming inference with automatic session-isolated semantic memory.

## Quick Start

```bash
# Install the SDK (with optional image & video support)
pip install "pi169[all]"

# Set your API key
export ALPIE_API_KEY="your_key_here"

# Start using the CLI (session memory is active automatically)
pi169 "Explain 4-bit quantization in simple terms"
pi169 "Summarize this chart" --model alpie_seed --image Benchmark.png --stream
pi169 "What did Alpie Core score on SWE-bench?" --model alpie_seed
```

That's it! You're ready to interact with Alpie Core and Alpie Seed from your terminal.

## Installation

```bash
# Base SDK
pip install pi169

# Optional multimodal extras for Alpie Seed
pip install "pi169[image]"   # Pillow support for PIL.Image inputs
pip install "pi169[video]"   # OpenCV support for video frame extraction
pip install "pi169[all]"     # Both image and video extras
```

Python 3.10+ required.

## Authentication

Pi169 uses Bearer Token authentication.

**Synchronous Client:**
```python
from pi169 import Pi169Client

client = Pi169Client(api_key="YOUR_API_KEY")
```

**Asynchronous Client:**
```python
from pi169 import AsyncPi169Client

client = AsyncPi169Client(api_key="YOUR_API_KEY")
```

Every request automatically sends ([Create API Key](https://playground.169pi.ai/dashboard/api-keys)):
```text
Authorization: Bearer <API_KEY>
```

## Base URL & Client Configuration

**Synchronous Client:**
```python
from pi169 import Pi169Client

client = Pi169Client(
    api_key="YOUR_API_KEY",
    base_url="[https://api.169pi.com/v1](https://api.169pi.com/v1)",
    timeout=60.0,
    max_retries=2,
)
```

**Asynchronous Client:**
```python
from pi169 import AsyncPi169Client

client = AsyncPi169Client(
    api_key="YOUR_API_KEY",
    base_url="[https://api.169pi.com/v1](https://api.169pi.com/v1)",
    timeout=60.0,
    max_retries=2,
)
```

- `base_url` → API root (`https://api.169pi.com/v1`)
- `timeout` → max wait time in seconds
- `max_retries` → safe retry logic for network issues
- `memory` → enable/disable automatic session memory (default: `True`)
- `session_id` → optional custom session ID (auto-generated per client instance if omitted)
- `memory_config` → optional `MemoryConfig` for local SQLite + FAISS storage settings

## Available Models

| Model ID | Product Name | Architecture / Mode | Parameters | Context Window | Max Tokens | Modalities & Capabilities |
|----------|--------------|---------------------|------------|----------------|------------|---------------------------|
| `alpie-32b` | Alpie Core | Pure Reasoning (dedicated `<think>` reasoning, non-hybrid) | 32B (4-bit) | 65,536 | Up to 16,384 | **Text-only** (Mathematics, Coding, Deep Reasoning; no images/video or tool calling) |
| `alpie_seed` | Alpie Seed | Multimodal + Tool-Capable (Qwen3.5-9B) | ~9B | 262,144 | 500 – 100,000 | **Text, Images, Video** (frame-based), **Tool Calling**, 50+ Languages |

> **Model Selection Notes:**
> - **`alpie-32b` (Alpie Core)** is a dedicated pure-reasoning text model (not a hybrid toggle model). It does not accept image/video inputs or `tools`/`tool_choice` parameters—passing them raises `UnsupportedParamsError`.
> - **`alpie_seed` (Alpie Seed)** requires `max_tokens` between **500 and 100,000**. When `max_tokens` is omitted, the SDK automatically defaults to `1024` for `alpie_seed` and `1000` for `alpie-32b`.

### Performance Benchmarks

![Alpie 32B Benchmark Results](Benchmark.png)

## Features

- **Multi-Model Support** for `alpie-32b` (Alpie Core) and `alpie_seed` (Alpie Seed) with pre-flight parameter validation
- **Multimodal Inputs (`alpie_seed`)** via `encode_image`, `extract_video_frames`, and `build_multimodal_content`
- **Tool / Function Calling (`alpie_seed`)** with OpenAI-compatible `tools`, `tool_choice`, and `ToolCall` / `FunctionCall` types
- **Automatic Session-Isolated Semantic Memory** backed by SQLite and FAISS (enabled by default; pass `memory=False` or `--no-memory` for stateless calls)
- **CLI Integration** for text, image, video, tool-calling, and persistent memory workflows
- **Streaming & Non-Streaming Chat Completions**
- **Async/Await Support** for high-performance concurrent requests
- **Clean, Type-Safe Python Interface** (dataclasses, type hints)
- **Robust Error Handling** with typed exceptions
- **Production-Ready Networking** (timeouts, connection pooling, httpx)
- **Fully Tested with pytest**

## CLI Integration

The Pi169 SDK includes a command-line interface for quick interactions with Alpie models directly from your terminal.

### Setting Up Your API Key

Before using the CLI, set your API key as an environment variable:

**macOS/Linux:**
```bash
export ALPIE_API_KEY="your_api_key_here"
```

**Windows Command Prompt:**
```cmd
set ALPIE_API_KEY=your_api_key_here
```

**Windows PowerShell:**
```powershell
$env:ALPIE_API_KEY = "your_api_key_here"
```

### CLI Usage

**Non-Streaming Mode (default):**
```bash
pi169 "What is the capital of France?"
```

**Streaming Mode:**
```bash
pi169 "What is the capital of France?" --stream
```

**Alpie Seed Multimodal (Image & Video):**
```bash
# Image understanding
pi169 "Summarize this chart" --model alpie_seed --image Benchmark.png --stream

# Video understanding (extracts timestamped frames automatically)
pi169 "Describe what happens in this demo video" --model alpie_seed --video demo.mp4 --max-frames 8 --stream
```

**Alpie Seed Tool Calling:**
```bash
pi169 "What is the weather in Patna right now?" --model alpie_seed --test-tools --stream
```

**Automatic Session Memory (with Optional Isolation / Stateless Overrides):**
```bash
# Memory works automatically across CLI calls (uses default 'cli-default' session)
pi169 "Remember that my target latency is 150ms" --model alpie_seed
pi169 "What is my target latency?" --model alpie_seed

# Isolate a separate project session
pi169 "Remember deployment region is Patna" --model alpie_seed --session-id prod-notes

# Run a stateless command without reading or writing memory
pi169 "Give me a quick regex for email validation" --no-memory
```

### CLI Options

- `--model` → Model identifier (`alpie-32b` or `alpie_seed`, default: `alpie-32b`)
- `--stream` → Enable streaming mode for real-time token-by-token responses
- `--max-tokens` → Maximum tokens to generate (`500`–`100000` for `alpie_seed`; `1`–`16384` for `alpie-32b`)
- `--image` → Path or URL to an image (repeatable for multiple images, `alpie_seed` only)
- `--video` → Path to a local video file (`alpie_seed` only, requires `opencv-python-headless`)
- `--max-frames` → Maximum video frames to sample when `--video` is passed (default: `8`)
- `--test-tools` → Run a full tool-calling round-trip using built-in demo tools (`alpie_seed` only)
- `--tools-file` → Path to a JSON file containing OpenAI-compatible tool definitions
- `--memory` → Enable persistent local SQLite + FAISS memory (enabled by default)
- `--no-memory` → Disable persistent local memory for a stateless command
- `--session-id` → Memory session ID for conversation isolation (default: `cli-default`)

## Quickstart Examples

### Synchronous Usage

#### Non-Streaming Chat Completion
```python
import os
from dotenv import load_dotenv
from pi169 import Pi169Client

load_dotenv()

api_key = os.getenv("ALPIE_API_KEY")
if not api_key:
    raise ValueError("API key missing")

client = Pi169Client(api_key=api_key)

response = client.chat.completions.create(
    model="alpie-32b",
    messages=[
        {"role": "user", "content": "What is the capital of France?"}
    ],
    stream=False,
)

# Print the assistant reply
if response.choices:
    message = response.choices[0].message
    if message and message.content:
        print(message.content)
else:
    print("No choices returned")
```

#### Streaming Chat Completion
```python
import os
from dotenv import load_dotenv
from pi169 import Pi169Client

load_dotenv()

api_key = os.getenv("ALPIE_API_KEY")
if not api_key:
    raise ValueError("API key missing")

client = Pi169Client(api_key=api_key)

stream = client.chat.completions.create(
    model="alpie-32b",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    stream=True,
)

for chunk in stream:
    if chunk.delta_content:
        print(chunk.delta_content, end="", flush=True)
print()
```

Streaming responses yield partial tokens in real time — ideal for chatbots, UIs, and live applications.

---

### Multimodal Usage (`alpie_seed`)

#### Image and Video Understanding
Use `build_multimodal_content`, `encode_image`, or `extract_video_frames` to send images (local paths, URLs, bytes, or `PIL.Image`) and videos to `alpie_seed`:

```python
import os
from dotenv import load_dotenv
from pi169 import Pi169Client, build_multimodal_content

load_dotenv()

client = Pi169Client(api_key=os.environ["ALPIE_API_KEY"])

content = build_multimodal_content(
    text="Summarize the chart in the image and describe the sequence of events in the video.",
    images=["Benchmark.png"],
    video="alpie_offline_mobile_demo.mp4",
    max_video_frames=8,
)

response = client.chat.completions.create(
    model="alpie_seed",
    messages=[{"role": "user", "content": content}],
    max_tokens=1024,
)

print(response.choices[0].message.content)
```

---

### Tool / Function Calling (`alpie_seed`)

`alpie_seed` supports OpenAI-compatible tool definitions and structured `ToolCall` responses:

```python
import json
import os
from dotenv import load_dotenv
from pi169 import Pi169Client

load_dotenv()

client = Pi169Client(api_key=os.environ["ALPIE_API_KEY"])

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"],
            },
        },
    }
]

messages = [{"role": "user", "content": "What is the weather in Patna right now?"}]

# Step 1: Model decides to invoke a tool
response = client.chat.completions.create(
    model="alpie_seed",
    messages=messages,
    tools=tools,
    tool_choice="auto",
)

assistant_msg = response.choices[0].message
if assistant_msg.tool_calls:
    messages.append(assistant_msg.to_dict())

    for tool_call in assistant_msg.tool_calls:
        args = json.loads(tool_call.function.arguments)
        # Execute local tool logic
        tool_result = json.dumps({"city": args["city"], "temp_c": 26, "condition": "Clear"})

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.function.name,
            "content": tool_result,
        })

    # Step 2: Model generates final response using tool output
    final_response = client.chat.completions.create(
        model="alpie_seed",
        messages=messages,
        tools=tools,
    )
    print(final_response.choices[0].message.content)
```

---

### Automatic Session Memory (`SQLite + FAISS`)

Every `Pi169Client` and `AsyncPi169Client` instance automatically tracks session-isolated semantic memory across turns—no extra flags required:

```python
import os
from dotenv import load_dotenv
from pi169 import Pi169Client

load_dotenv()

client = Pi169Client(api_key=os.environ["ALPIE_API_KEY"])

# Turn 1: Context is saved automatically to this client's session
client.chat.completions.create(
    model="alpie_seed",
    messages=[{"role": "user", "content": "Our production cluster runs in Patna with max_tokens=2048."}],
)

# Turn 2: Context is recalled automatically on subsequent turns
response = client.chat.completions.create(
    model="alpie_seed",
    messages=[{"role": "user", "content": "Where is our cluster hosted and what is max_tokens?"}],
)
print(response.choices[0].message.content)

# Optional: Run a stateless call without reading or writing memory
stateless = client.chat.completions.create(
    model="alpie-32b",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    memory=False,
)

client.close()
```

To resume a named session across separate script runs, pass `session_id="ops-session"` to `Pi169Client(...)` or `create(...)`.

---

### Asynchronous Usage

#### Non-Streaming Chat Completion (Async)
```python
import asyncio
import os
from dotenv import load_dotenv
from pi169 import AsyncPi169Client

load_dotenv()

async def main():
    api_key = os.getenv("ALPIE_API_KEY")
    if not api_key:
        raise ValueError("API key missing")

    async with AsyncPi169Client(api_key=api_key) as client:
        response = await client.chat.completions.create(
            model="alpie_seed",
            messages=[
                {"role": "user", "content": "What is the capital of France?"}
            ],
        )
        print(response.choices[0].message.content)

if __name__ == "__main__":
    asyncio.run(main())
```

#### Streaming Chat Completion (Async)
```python
import asyncio
import os
from dotenv import load_dotenv
from pi169 import AsyncPi169Client

load_dotenv()

async def main():
    api_key = os.getenv("ALPIE_API_KEY")
    if not api_key:
        raise ValueError("API key missing")

    async with AsyncPi169Client(api_key=api_key) as client:
        stream = await client.chat.completions.create(
            model="alpie_seed",
            messages=[
                {"role": "user", "content": "What is the capital of France?"}
            ],
            stream=True,
        )

        async for chunk in stream:
            if chunk.delta_content:
                print(chunk.delta_content, end="", flush=True)
        print()

if __name__ == "__main__":
    asyncio.run(main())
```

#### Concurrent Requests (Async)
Process multiple requests concurrently for better performance:

```python
import asyncio
import os
from dotenv import load_dotenv
from pi169 import AsyncPi169Client

load_dotenv()

async def main():
    api_key = os.getenv("ALPIE_API_KEY")
    if not api_key:
        raise ValueError("API key missing")

    async with AsyncPi169Client(api_key=api_key, memory=False) as client:
        tasks = [
            client.chat.completions.create(
                model="alpie-32b",
                messages=[{"role": "user", "content": f"What is {n} + {n}?"}]
            )
            for n in range(1, 6)
        ]

        responses = await asyncio.gather(*tasks)

        for i, response in enumerate(responses, 1):
            print(f"Response {i}: {response.choices[0].message.content}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## Rate Limits and Quotas

Pi169 enforces rate limits to ensure fair and stable usage of the API.

### General Rate Limits

- **Requests per minute (RPM):** 60
- **Requests per hour (RPH):** 1000

If you exceed the limit, the API will return:
```json
{
  "status": 429,
  "error": "rate_limit_exceeded"
}
```

### Retry and Backoff Recommendations

- Wait for the `Retry-After` header
- Avoid retry storms by ensuring you do not send parallel retries

### Best Practices

- Batch multiple operations into fewer requests
- Use streaming for long outputs to avoid token bursts
- Let built-in session memory manage multi-turn context automatically (or pass `memory=False` for independent one-off queries)
- Cache responses when appropriate
- Spread requests evenly instead of sending them in spikes
- **Use async client for concurrent requests** to maximize throughput while respecting rate limits

## Error Handling

The SDK includes a full typed exception hierarchy for safe and predictable error handling.

### Base Exception
```python
class Pi169Error(Exception):
    ...
```

### Exception Hierarchy
```text
Pi169Error
├── APIError
├── ContentPolicyViolationError
├── ContextWindowExceededError
├── UnsupportedParamsError
├── AuthError
├── RateLimitError
├── ServerError
├── EngineOverloadedError
├── TimeoutError
├── ModelNotFoundError
├── LimitExceededError
└── KeyNotActive
```

### Example Error Response (from backend)
```json
{
  "error": {
    "message": "Key not active",
    "type": "key_not_active",
    "code": 402
  }
}
```

SDK automatically maps this to:
```python
KeyNotActive("Key not active", status_code=402, response_data={...})
```

### Catching Errors (Sync)

**Catch all Pi169-related errors:**
```python
from pi169 import Pi169Error

try:
    client.chat.completions.create(...)
except Pi169Error as e:
    print("Error:", e.message)
```

**Catch specific errors:**
```python
from pi169 import (
    Pi169Client,
    AuthError,
    UnsupportedParamsError,
    RateLimitError,
    TimeoutError,
    KeyNotActive,
    ModelNotFoundError,
    Pi169Error,
)

client = Pi169Client(api_key="YOUR_API_KEY")

try:
    response = client.chat.completions.create(
        model="alpie_seed",
        messages=[{"role": "user", "content": "Hello!"}],
        max_tokens=500,
    )

except AuthError:
    print("Invalid API key.")

except KeyNotActive:
    print("Your API key is not active.")

except UnsupportedParamsError as e:
    print("Invalid parameter for model:", e.message)

except RateLimitError:
    print("Rate limit exceeded. Please try again later.")

except TimeoutError:
    print("The request timed out.")

except ModelNotFoundError:
    print("The requested model does not exist.")

except Pi169Error as e:
    print("A Pi169 SDK error occurred:", e)

else:
    print("Response:", response.choices[0].message.content)
```

### Catching Errors (Async)

Error handling works identically in async contexts:

```python
import asyncio
from pi169 import (
    AsyncPi169Client,
    AuthError,
    UnsupportedParamsError,
    RateLimitError,
    TimeoutError,
    KeyNotActive,
    ModelNotFoundError,
    Pi169Error,
)

async def main():
    async with AsyncPi169Client(api_key="YOUR_API_KEY") as client:
        try:
            response = await client.chat.completions.create(
                model="alpie_seed",
                messages=[{"role": "user", "content": "Hello!"}],
                max_tokens=500,
            )

        except AuthError:
            print("Invalid API key.")

        except KeyNotActive:
            print("Your API key is not active.")

        except UnsupportedParamsError as e:
            print("Invalid parameter for model:", e.message)

        except RateLimitError:
            print("Rate limit exceeded. Please try again later.")

        except TimeoutError:
            print("The request timed out.")

        except ModelNotFoundError:
            print("The requested model does not exist.")

        except Pi169Error as e:
            print("A Pi169 SDK error occurred:", e)

        else:
            print("Response:", response.choices[0].message.content)

if __name__ == "__main__":
    asyncio.run(main())
```

### Error-to-Exception Mapping

| API Error | SDK Exception |
|-----------|---------------|
| 401 auth failure | `AuthError` |
| 402 key not active | `KeyNotActive` |
| 402 credit/quota limit exceeded | `LimitExceededError` |
| 400 invalid params (or local validation failure) | `UnsupportedParamsError` |
| 400 context window exceeded | `ContextWindowExceededError` |
| 400 / 403 content policy violation | `ContentPolicyViolationError` |
| 404 model not found | `ModelNotFoundError` |
| 429 rate limit exceeded | `RateLimitError` |
| 500 internal server error | `ServerError` |
| 503 engine overloaded | `EngineOverloadedError` |
| 504 request timeout | `TimeoutError` |

## Best Practices

### When to Use CLI vs Python SDK

**Use CLI when:**
- Quick testing or prototyping
- One-off queries, image/video analysis, or tool-calling smoke tests
- Shell scripting and automation
- Learning the API without writing code
- Debugging API responses

**Use Python SDK when:**
- Building applications or services
- Need complex multi-turn or tool-calling workflows
- Require granular error handling and retries
- Processing multiple requests
- Integrating with existing Python code

### When to Use Async vs Sync

**Use Async when:**
- Making multiple concurrent API requests
- Building high-performance web servers (FastAPI, aiohttp)
- Integrating with other async libraries
- Handling many simultaneous streaming connections
- You need maximum throughput within rate limits

**Use Sync when:**
- Writing simple scripts
- Making sequential requests
- Working in environments without async support
- Prototyping or learning

## Project Structure

```text
src/pi169/
├── __init__.py          # Public exports (clients, types, multimodal & model helpers, errors)
├── alpie_types.py       # Dataclasses for messages, multimodal content, ToolCall, StreamChunk
├── model_registry.py    # Model specs & pre-flight validation (alpie-32b, alpie_seed)
├── multimodal.py        # encode_image, extract_video_frames, build_multimodal_content
├── client.py            # Synchronous Pi169Client
├── async_client.py      # Asynchronous AsyncPi169Client
├── cli.py               # CLI entrypoint (text, image, video, tool-calling, memory)
├── exceptions.py        # Typed exception hierarchy
└── memory/              # SQLite + FAISS local semantic memory subsystem
    ├── config.py
    ├── context_builder.py
    ├── embeddings.py
    ├── manager.py
    ├── models.py
    ├── retrieval.py
    ├── storage.py
    ├── vector_store.py
    └── backends/
```

## Testing

The Pi169 SDK includes a pytest-based test suite.

**Run all tests:**
```bash
pytest -v
```

### Install Test Dependencies
```bash
pip install pytest pytest-httpx pytest-asyncio respx pytest-mock
```

This allows mocking API responses so tests run offline.

### Running Specific Test Files

```bash
# Alpie Core (alpie-32b) tests
pytest tests/test_alpie_core.py -v

# Alpie Seed (alpie_seed) & memory tests
pytest tests/test_alpie_seed.py -v

# Multimodal image & video encoding tests
pytest tests/test_multimodal.py -v

# CLI integration tests
pytest tests/test_cli_seed.py -v
```

## Environment Variables

The SDK works seamlessly with environment variables for secure API key management:

```bash
# .env file
ALPIE_API_KEY=your_api_key_here
```

```python
import os
from dotenv import load_dotenv
from pi169 import Pi169Client

load_dotenv()

api_key = os.getenv("ALPIE_API_KEY")
client = Pi169Client(api_key=api_key)
```

## Support

For questions, feature requests, or bug reports:

- **Playground & API Keys:** [https://playground.169pi.ai/](https://playground.169pi.ai/)
- **GitHub Issues:** [https://github.com/169Pi/SDK_DEV](https://github.com/169Pi/SDK_DEV)
- **Support Email:** support@169pi.com

When contacting support, include:

- SDK version
- Python version
- Model identifier (`alpie-32b` or `alpie_seed`)
- API endpoint used
- HTTP status code and error message or traceback
- Minimal reproducible example if possible (never include your API key)
- Whether you're using sync, async, or CLI

## Changelog

### Version 0.2.0

**Added support for Alpie Seed (`alpie_seed`), multimodal inputs, tool calling, and automatic session-isolated semantic memory.**

**New Features:**
- **Alpie Seed (`alpie_seed`) Support:** Added model registry (`MODEL_REGISTRY`, `get_model_spec`) with automatic `max_tokens` defaults and pre-flight validation (`500`–`100,000` token range, 262K context window)
- **Multimodal Helpers:** Added `encode_image`, `extract_video_frames`, and `build_multimodal_content` for images and timestamped video frame extraction
- **Tool Calling:** Added `tools`, `tool_choice`, and `parallel_tool_calls` parameters along with `ToolCall` and `FunctionCall` dataclasses across sync, async, and streaming APIs
- **Automatic Session-Isolated Memory:** Enabled local SQLite + FAISS semantic memory by default per client/CLI session (`memory=False` / `--no-memory` to opt out) with `<think>` reasoning-token filtering
- **CLI Enhancements:** Added `--model`, `--image`, `--video`, `--max-frames`, `--max-tokens`, `--test-tools`, `--tools-file`, `--memory`, `--no-memory`, and `--session-id` flags

### Version 0.1

**Initial public release of Pi169 Python SDK with sync, async, and streaming support for Alpie-Core.**

**New Features:**
- CLI integration for command-line interactions
- Async/await support with `AsyncPi169Client` client
- Async streaming support
- Async error handling
- Concurrent request examples
- Context manager support for both sync and async clients
- Chat completions (sync and streaming)
- Typed exceptions and error mapping
- Retry logic, timeout configuration, and base client setup
- Available models listing
- Full pytest-based test suite

## License

Apache 2.0

© 169PI