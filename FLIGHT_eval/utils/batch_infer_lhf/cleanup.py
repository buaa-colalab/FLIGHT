
import os
import glob
import json
import argparse

from bootstrap_paths import resolve_batch_path

def cleanup_jsons(target_dir):
    if not os.path.exists(target_dir):
        print(f"Directory not found: {target_dir}")
        return

    json_files = glob.glob(os.path.join(target_dir, "*.json"))
    print(f"Found {len(json_files)} JSON files in {target_dir}")

    count_modified = 0

    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            modified = False
            
            if isinstance(data, list):
                if len(data) > 4:
                    print(f"Processing {os.path.basename(json_file)}: List length {len(data)} -> 4")
                    data = data[:4]
                    modified = True
            elif isinstance(data, dict):
                if "positions" in data and isinstance(data["positions"], list):
                    if len(data["positions"]) > 4:
                        print(f"Processing {os.path.basename(json_file)}: Dict positions length {len(data['positions'])} -> 4")
                        data["positions"] = data["positions"][:4]
                        modified = True
            
            if modified:
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                count_modified += 1
            else:
                pass

        except Exception as e:
            print(f"Error processing {json_file}: {e}")

    print(f"Done. Modified {count_modified} files.")

if __name__ == "__main__":
    # Default target directory
    default_dir = resolve_batch_path(os.path.join("jsons", "default_run"))
    
    parser = argparse.ArgumentParser(description="Cleanup JSON files to keep only first 4 positions.")
    parser.add_argument("--dir", default=default_dir, help="Target directory containing JSON files")
    
    args = parser.parse_args()
    args.dir = resolve_batch_path(args.dir)
    
    print(f"Target Directory: {args.dir}")
    cleanup_jsons(args.dir)
