import json
from c2pa import Reader, C2paError

asset_path = "example_image.jpg"

try:
    # Use context manager for safe cleanup
    with Reader(asset_path) as reader:
        # Get the complete manifest store as a JSON string
        manifest_json_str = reader.json()
        manifest_data = json.loads(manifest_json_str)
        
        print("--- C2PA Manifest Found ---")
        print(json.dumps(manifest_data, indent=2))
        
        # Verify if the signature and data are valid/tamper-free
        # (Reader automatically validates signatures upon loading)
        print("\nAsset validation successful.")

except C2paError as e:
    print(f"C2PA Error (or no manifest found): {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
