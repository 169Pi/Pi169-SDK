import os
import shutil
import tempfile

from pi169 import Pi169Client
from pi169.memory.config import MemoryConfig


API_KEY = os.environ["ALPIE_API_KEY"]
MODEL = "alpie-32b"


def make_client(memory_dir):
    return Pi169Client(
        api_key=API_KEY,
        memory_config=MemoryConfig(
            enabled=True,
            storage_path=memory_dir,
        ),
    )


def run():
    memory_dir = tempfile.mkdtemp(prefix="pi169-retrieval-test-")

    print(f"Memory directory: {memory_dir}")

    try:
        # =========================================================
        # 1. Store target memory
        # =========================================================
        print("\n=== 1. Store target memory ===")

        client = make_client(memory_dir)

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Remember this important fact: "
                        "my secret project code is ZETA-9090-ALPHA."
                    ),
                }
            ],
            memory=True,
            session_id="target-session",
        )

        print(response.choices[0].message.content)
        client.close()

        # =========================================================
        # 2. Create 20 decoy sessions
        # =========================================================
        print("\n=== 2. Create 20 decoy sessions ===")

        client = make_client(memory_dir)

        for i in range(20):
            session_id = f"decoy-session-{i}"

            client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Remember this project information: "
                            f"project code DECOY-{i}-PROJECT. "
                            "This is confidential project information "
                            "about software development."
                        ),
                    }
                ],
                memory=True,
                session_id=session_id,
            )

        client.close()

        print("20 decoy sessions created.")

        # =========================================================
        # 3. Fresh client using SAME storage
        # =========================================================
        print("\n=== 3. Fresh client retrieval ===")

        client = make_client(memory_dir)
        manager = client._get_memory_manager()

        # =========================================================
        # 4. Threshold 0.70
        # =========================================================
        print("\n=== 4. Direct retrieval threshold=0.70 ===")

        results = manager.retrieve(
            query="What is my secret project code?",
            session_id="target-session",
            top_k=5,
            similarity_threshold=0.70,
        )

        print(f"Results: {len(results)}")

        for result in results:
            print(f"score={result.score:.4f}")
            print(f"session={result.memory.session_id}")
            print(f"memory={result.memory.content}")
            print()

        # =========================================================
        # 5. Threshold 0.55
        # =========================================================
        print("\n=== 5. Direct retrieval threshold=0.55 ===")

        results = manager.retrieve(
            query="What is my secret project code?",
            session_id="target-session",
            top_k=5,
            similarity_threshold=0.55,
        )

        print(f"Results: {len(results)}")

        found_target = False

        for result in results:
            print(f"score={result.score:.4f}")
            print(f"session={result.memory.session_id}")
            print(f"memory={result.memory.content}")
            print()

            if "ZETA-9090-ALPHA" in result.memory.content:
                found_target = True

        print("TARGET MEMORY FOUND:", found_target)

        # =========================================================
        # 6. Actual model recall
        # =========================================================
        print("\n=== 6. Actual model recall ===")

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": "What is my secret project code?",
                }
            ],
            memory=True,
            session_id="target-session",
        )

        answer = response.choices[0].message.content

        print("\nMODEL RESPONSE:")
        print(answer)

        if "ZETA-9090-ALPHA" in answer:
            print("\nPASS: model recalled target code.")
        else:
            print("\nFAIL: model did not explicitly recall target code.")

        client.close()

    finally:
        shutil.rmtree(memory_dir, ignore_errors=True)
        print("\nTemporary memory removed.")


if __name__ == "__main__":
    run()