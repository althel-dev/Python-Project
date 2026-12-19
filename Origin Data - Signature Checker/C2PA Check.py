import json
from c2pa import Reader, C2paError

asset_path = "example_image.jpg"

try:
    
    with Reader(asset_path) as reader:
        manifest_json_str = reader.json()
        manifest_data = json.loads(manifest_json_str)
        
        print("--- C2PA Manifest Found ---")
        print(json.dumps(manifest_data, indent=2))
        
        print("\nAsset validation successful.")

except C2paError as e:
    print(f"C2PA Error (or no manifest found): {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
