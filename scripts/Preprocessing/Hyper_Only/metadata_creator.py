import os
import json
from pathlib import Path

# Define data root and folder paths
DATA_ROOT = Path(r"D:\\cologne\\HyperNetwork\\Data")
TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"
VAL_DIR = DATA_ROOT / "val"

# Metadata template
metadata_template = {
    "magnification": "20x",
    "laser_power": 36,
    "laser_speed": 10,
    "laser_aperture": 3,
    "cut_method": "shapes with final pulse",
    "tissue": "Brain",
    "final_pulse_power": 10
}

# Function to create metadata for a directory
def create_metadata(directory: Path, output_file: Path):
    metadata = {}
    for subdir in ["good_cut", "bad_cut"]:
        subdir_path = directory / subdir
        if subdir_path.exists():
            for image_file in subdir_path.glob("*.png"):  # Adjust extension if needed
                image_name = str(image_file.name)  # Use only the filename
                metadata[image_name] = metadata_template.copy()
    with open(output_file, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Generated metadata for {directory.name} with {len(metadata)} entries: {output_file}")

# Generate metadata for each set
create_metadata(TRAIN_DIR, DATA_ROOT / "train_metadata.json")
create_metadata(TEST_DIR, DATA_ROOT / "test_metadata.json")
create_metadata(VAL_DIR, DATA_ROOT / "val_metadata.json")

print("Metadata generation complete.")