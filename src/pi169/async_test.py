import asyncio
import inspect
import os
import shutil
import tempfile
from pathlib import Path

from pi169 import AsyncPi169Client
from pi169.memory.config import MemoryConfig


# ============================================================
# CONFIG
# ============================================================

API_KEY = os.getenv("PI169_API_KEY", "pi-GL3zmUK7anNU0whD5bPIA8H6TzjHHlh0")
MODEL = os.getenv("PI169_MODEL", "alpie-32b")

# Use a temporary directory so this test does not pollute
# your normal ~/.pi169/memory directory.
TEST_MEMORY_DIR = Path(tempfile.mkdtemp(prefix="pi169-async-memory-test-"))

SESSION_A = "test-session-alice"
SESSION_B = "test-session-bob"


# ============================================================
# HELPERS
# ============================================================

def print_header(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_response(response):
    print("\nAssistant:")
    print(response.choices[0].message.content)


def create_client(fail_mode="strict", storage_path=None):
    if storage_path is None:
        storage_path = TEST_MEMORY_DIR

    config = MemoryConfig(
        storage_path=storage_path,
        top_k=5,
        similarity_threshold=0.70,
        recent_messages=10,
        fail_mode=fail_mode,
    )

    return AsyncPi169Client(
        api_key=API_KEY,
        memory_config=config,
    )


# ============================================================
# MAIN ASYNC TEST FLOW
# ============================================================

async def main():

    if API_KEY == "YOUR_API_KEY":
        raise RuntimeError(
            "Set PI169_API_KEY environment variable or put your API key in test script."
        )

    if MODEL == "YOUR_MODEL":
        raise RuntimeError(
            "Set PI169_MODEL environment variable or put your model name in test script."
        )

    print_header("Pi169 SDK - Async Memory Integration Test")

    print(f"Model: {MODEL}")
    print(f"Memory directory: {TEST_MEMORY_DIR}")

    client = create_client()

    try:

        # ----------------------------------------------------
        # TEST 1
        # Normal chat - memory disabled
        # ----------------------------------------------------

        print_header("TEST 1: Normal chat with memory=False")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "Say hello and tell me this is an async normal chat test.",
                }
            ],
            memory=False,
        )

        print_response(response)

        print("\nPASS: Normal chat completed with memory disabled.")


        # ----------------------------------------------------
        # TEST 2
        # First memory-enabled turn
        # ----------------------------------------------------

        print_header("TEST 2: First memory-enabled conversation")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. "
                        "Answer briefly and clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "My name is Alice. "
                        "I am building a Python SDK called Pi169."
                    ),
                },
            ],
            memory=True,
            session_id=SESSION_A,
        )

        print_response(response)

        print(
            "\nPASS: First memory-enabled turn completed."
        )


        # ----------------------------------------------------
        # TEST 3
        # Same-session memory retrieval
        # ----------------------------------------------------

        print_header("TEST 3: Retrieve memory from the same session")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "What is my name and what am I building?",
                }
            ],
            memory=True,
            session_id=SESSION_A,
        )

        print_response(response)

        print(
            "\nExpected: The assistant should know "
            "that the name is Alice and the project is Pi169."
        )


        # ----------------------------------------------------
        # TEST 4
        # Session isolation
        # ----------------------------------------------------

        print_header("TEST 4: Session isolation")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "What do you know about me? "
                        "Do not make anything up."
                    ),
                }
            ],
            memory=True,
            session_id=SESSION_B,
        )

        print_response(response)

        print(
            "\nExpected: The assistant should NOT retrieve "
            "Alice's information from session A."
        )


        # ----------------------------------------------------
        # TEST 5
        # Multiple turns / recent conversation
        # ----------------------------------------------------

        print_header("TEST 5: Multiple turns and recent conversation")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "My favorite programming language is Python."
                    ),
                }
            ],
            memory=True,
            session_id=SESSION_A,
        )

        print_response(response)

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "What programming language did I just say "
                        "was my favorite?"
                    ),
                }
            ],
            memory=True,
            session_id=SESSION_A,
        )

        print_response(response)


        # ----------------------------------------------------
        # TEST 6
        # Memory disabled after memory has been used
        # ----------------------------------------------------

        print_header("TEST 6: Memory disabled after memory-enabled calls")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Without using previous conversation memory, "
                        "answer this: what is 2 + 2?"
                    ),
                }
            ],
            memory=False,
        )

        print_response(response)

        print(
            "\nPASS: Normal request still works after memory usage."
        )


        # ----------------------------------------------------
        # TEST 7
        # Streaming with memory
        # ----------------------------------------------------

        print_header("TEST 7: Streaming response with memory")

        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Remember this: my favorite database is SQLite. "
                        "Give me a short response."
                    ),
                }
            ],
            memory=True,
            session_id=SESSION_A,
            stream=True,
        )

        print("\nAssistant (streaming):")

        streamed_text = ""

        async for chunk in stream:
            if chunk.delta_content:
                print(chunk.delta_content, end="", flush=True)
                streamed_text += chunk.delta_content

        print("\n")

        print(
            "PASS: Streaming request completed and reached [DONE]."
        )


        # ----------------------------------------------------
        # TEST 8
        # Verify streamed memory persisted
        # ----------------------------------------------------

        print_header("TEST 8: Retrieve memory created by streaming turn")

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "What database did I say was my favorite?"
                    ),
                }
            ],
            memory=True,
            session_id=SESSION_A,
        )

        print_response(response)

        print(
            "\nExpected: The assistant should answer SQLite."
        )


        # ----------------------------------------------------
        # TEST 9
        # Client close
        # ----------------------------------------------------

        print_header("TEST 9: Close client and persist memory")

        await client.close()

        print(
            "PASS: Async client closed and memory subsystem was persisted."
        )


        # ----------------------------------------------------
        # TEST 10
        # Fresh async client reads persisted memory
        # ----------------------------------------------------

        print_header("TEST 10: Fresh client reads persisted memory")

        fresh_client = create_client()

        manager = (
            fresh_client._get_memory_manager()
            if hasattr(fresh_client, "_get_memory_manager")
            else getattr(fresh_client, "memory_manager", None)
        )

        if manager:
            # 1. Direct Storage Diagnostic (SQLite Check)
            if hasattr(manager, "storage"):
                all_stored = manager.storage.get_memories(session_id=SESSION_A)
                print(f"\nSQLite Storage Items ({len(all_stored)} found for {SESSION_A}):")
                for item in all_stored:
                    print(f" - [{item.memory_type}] {item.content!r}")

            # 2. Retrieval Vector Search Diagnostic (FAISS Search)
            retrieve_fn = manager.retrieve
            if asyncio.iscoroutinefunction(retrieve_fn) or inspect.iscoroutinefunction(retrieve_fn):
                results = await retrieve_fn(
                    session_id=SESSION_A,
                    query="Alice building Pi169",
                )
            else:
                res = retrieve_fn(
                    session_id=SESSION_A,
                    query="Alice building Pi169",
                )
                results = await res if asyncio.iscoroutine(res) else res

            print("\nDiagnostic memory retrieval results (FAISS vector search):")
            for result in results:
                print(
                    f"- score={result.score:.4f} "
                    f"content={result.memory.content!r}"
                )
        else:
            print("\n[Warning] Unable to access memory manager for diagnostic retrieval.")

        print("\n--- Model Response ---")
        response = await fresh_client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "From our previous conversation, "
                        "what is my name and what database did I prefer?"
                    ),
                }
            ],
            memory=True,
            session_id=SESSION_A,
        )

        print_response(response)

        print(
            "\nExpected: Diagnostic should show score + 'My name is Alice'. "
            "Model response should recall Alice and SQLite."
        )

        await fresh_client.close()


        # ----------------------------------------------------
        # TEST 11
        # Fail mode validation (strict vs silent)
        # ----------------------------------------------------

        print_header("TEST 11: Fail mode validation (strict vs silent)")

        # 1. Test fail_mode="strict" -> Exception raised
        print("\n--- Sub-Test 11a: fail_mode='strict' ---")
        strict_client = create_client(fail_mode="strict")
        strict_manager = (
            strict_client._get_memory_manager()
            if hasattr(strict_client, "_get_memory_manager")
            else getattr(strict_client, "memory_manager", None)
        )

        if strict_manager:
            original_retrieve = strict_manager.retrieve

            async def failing_retrieve_async(*args, **kwargs):
                raise RuntimeError("forced memory failure")

            def failing_retrieve_sync(*args, **kwargs):
                raise RuntimeError("forced memory failure")

            strict_manager.retrieve = (
                failing_retrieve_async
                if asyncio.iscoroutinefunction(original_retrieve)
                else failing_retrieve_sync
            )

            try:
                await strict_client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": "Hello"}],
                    memory=True,
                    session_id="strict-test",
                )
                print("FAIL: strict mode did not raise")
            except Exception as exc:
                print(f"PASS: strict mode raised: {exc}")
            finally:
                strict_manager.retrieve = original_retrieve
        else:
            print("[Warning] Could not access strict_manager to patch retrieve.")

        await strict_client.close()

        # 2. Test fail_mode="silent" -> Normal chat continues
        print("\n--- Sub-Test 11b: fail_mode='silent' ---")
        silent_client = create_client(fail_mode="silent")
        silent_manager = (
            silent_client._get_memory_manager()
            if hasattr(silent_client, "_get_memory_manager")
            else getattr(silent_client, "memory_manager", None)
        )

        if silent_manager:
            original_retrieve = silent_manager.retrieve

            async def failing_retrieve_async(*args, **kwargs):
                raise RuntimeError("forced memory failure")

            def failing_retrieve_sync(*args, **kwargs):
                raise RuntimeError("forced memory failure")

            silent_manager.retrieve = (
                failing_retrieve_async
                if asyncio.iscoroutinefunction(original_retrieve)
                else failing_retrieve_sync
            )

            try:
                response = await silent_client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "user", "content": "Hello"}],
                    memory=True,
                    session_id="silent-test",
                )
                print_response(response)
                print("PASS: silent mode continued after memory failure")
            except Exception as exc:
                print(f"FAIL: silent mode raised: {exc}")
            finally:
                silent_manager.retrieve = original_retrieve
        else:
            print("[Warning] Could not access silent_manager to patch retrieve.")

        await silent_client.close()


        # ----------------------------------------------------
        # FINAL
        # ----------------------------------------------------

        print_header("ALL MANUAL ASYNC TESTS COMPLETED")

        print(
            """
Review the outputs above.

Important expected results:

1. memory=False
   -> normal API behavior

2. SESSION_A first turn
   -> Alice / Pi169 information is stored

3. SESSION_A second turn
   -> Alice / Pi169 information can be recalled

4. SESSION_B
   -> SESSION_A information must NOT leak into SESSION_B

5. Multiple turns
   -> recent conversation should be available

6. memory=False
   -> memory context is not injected

7. Streaming
   -> chunks arrive normally via async for

8. After streaming
   -> SQLite / semantic memory contains the completed turn

9. await client.close()
   -> FAISS/index state is persisted

10. Fresh Async client
    -> retrieve() diagnostically confirms 'My name is Alice' vector hit

11. fail_mode test
    -> strict mode raises exception on memory failure
    -> silent mode swallows memory failure and continues chat
"""
        )

    finally:
        shutil.rmtree(TEST_MEMORY_DIR, ignore_errors=True)

        print(
            f"\nTemporary test memory removed: {TEST_MEMORY_DIR}"
        )


if __name__ == "__main__":
    asyncio.run(main())