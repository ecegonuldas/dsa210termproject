import json
from pathlib import Path


# Define project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def inspect_dataset():
    """Inspect the structure and size of the ChatGPT export."""

    json_files = sorted(RAW_DATA_DIR.glob("conversations-*.json"))

    if not json_files:
        raise FileNotFoundError("No conversation files found.")

    total_conversations = 0
    conversation_ids = set()
    missing_ids = 0
    available_fields = set()

    print("=" * 50)
    print("PROMPTSENSE - DATASET INSPECTION")
    print("=" * 50)

    print(f"\nNumber of JSON files: {len(json_files)}\n")

    for file in json_files:

        with open(file, "r", encoding="utf-8") as f:
            conversations = json.load(f)

        if not isinstance(conversations, list):
            raise ValueError(f"Unexpected structure: {file.name}")

        print(f"{file.name}: {len(conversations)} conversations")

        total_conversations += len(conversations)

        for conversation in conversations:

            if not isinstance(conversation, dict):
                raise ValueError("Unexpected conversation format.")

            available_fields.update(conversation.keys())

            conversation_id = (
                conversation.get("conversation_id")
                or conversation.get("id")
            )

            if conversation_id:
                conversation_ids.add(conversation_id)
            else:
                missing_ids += 1

    duplicates = (
        total_conversations - missing_ids - len(conversation_ids)
    )

    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    print(f"Total conversations: {total_conversations}")
    print(f"Unique conversations: {len(conversation_ids)}")
    print(f"Duplicate IDs: {duplicates}")
    print(f"Missing IDs: {missing_ids}")

    print("\nAvailable fields:")

    for field in sorted(available_fields):
        print(f"- {field}")


if __name__ == "__main__":
    inspect_dataset()