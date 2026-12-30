import os
import shutil
import random
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)

# Define data root and folder paths
DATA_ROOT = Path("D:\\cologne\\HyperNetwork\\Data_Orginal")  # Adjust this path if needed
SOURCE_GOOD_CUT = DATA_ROOT / "good_cut"
SOURCE_BAD_CUT = DATA_ROOT / "bad_cut"

# Create destination folders
TRAIN_DIR = DATA_ROOT / "train"
TEST_DIR = DATA_ROOT / "test"
VAL_DIR = DATA_ROOT / "val"

for dir_path in [TRAIN_DIR, TEST_DIR, VAL_DIR]:
    GOOD_SUBDIR = dir_path / "good_cut"
    BAD_SUBDIR = dir_path / "bad_cut"
    for subdir in [GOOD_SUBDIR, BAD_SUBDIR]:
        subdir.mkdir(parents=True, exist_ok=True)

# Load all image files
good_cut_files = [f for f in SOURCE_GOOD_CUT.glob("*.png")]  # Adjust extension if needed
bad_cut_files = [f for f in SOURCE_BAD_CUT.glob("*.png")]    # Adjust extension if needed

# Verify counts (should match 28 good, 64 bad)
print(f"Found {len(good_cut_files)} good cut images, {len(bad_cut_files)} bad cut images")

# Shuffle files
good_cut_files_shuffled = good_cut_files.copy()
bad_cut_files_shuffled = bad_cut_files.copy()
random.shuffle(good_cut_files_shuffled)
random.shuffle(bad_cut_files_shuffled)

# Calculate split sizes
total_files = len(good_cut_files) + len(bad_cut_files)
train_size = int(0.6 * total_files)
val_size = int(0.2 * total_files)
test_size = total_files - train_size - val_size  # Ensure exact split

# Distribute files across splits (proportional to class sizes)
good_train_size = int(0.6 * len(good_cut_files))
good_val_size = int(0.2 * len(good_cut_files))
good_test_size = len(good_cut_files) - good_train_size - good_val_size

bad_train_size = int(0.6 * len(bad_cut_files))
bad_val_size = int(0.2 * len(bad_cut_files))
bad_test_size = len(bad_cut_files) - bad_train_size - bad_val_size

# Assign files to splits
train_good = good_cut_files_shuffled[:good_train_size]
val_good = good_cut_files_shuffled[good_train_size:good_train_size + good_val_size]
test_good = good_cut_files_shuffled[good_train_size + good_val_size:]

train_bad = bad_cut_files_shuffled[:bad_train_size]
val_bad = bad_cut_files_shuffled[bad_train_size:bad_train_size + bad_val_size]
test_bad = bad_cut_files_shuffled[bad_train_size + bad_val_size:]

# Copy files to respective folders
for file in train_good:
    shutil.copy(file, TRAIN_DIR / "good_cut" / file.name)
for file in val_good:
    shutil.copy(file, VAL_DIR / "good_cut" / file.name)
for file in test_good:
    shutil.copy(file, TEST_DIR / "good_cut" / file.name)

for file in train_bad:
    shutil.copy(file, TRAIN_DIR / "bad_cut" / file.name)
for file in val_bad:
    shutil.copy(file, VAL_DIR / "bad_cut" / file.name)
for file in test_bad:
    shutil.copy(file, TEST_DIR / "bad_cut" / file.name)

# Print split sizes for verification
print(f"Train: {len(train_good) + len(train_bad)} images ({len(train_good)} good, {len(train_bad)} bad)")
print(f"Validation: {len(val_good) + len(val_bad)} images ({len(val_good)} good, {len(val_bad)} bad)")
print(f"Test: {len(test_good) + len(test_bad)} images ({len(test_good)} good, {len(test_bad)} bad)")