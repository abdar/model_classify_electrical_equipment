import os
import shutil
import random

# Get absolute path to workspace root
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(WORKSPACE_ROOT, 'data', 'train')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
LABELS_DIR = os.path.join(DATA_DIR, 'labels')
VAL_IMAGES_DIR = os.path.join(WORKSPACE_ROOT, 'data', 'val', 'images')
VAL_LABELS_DIR = os.path.join(WORKSPACE_ROOT, 'data', 'val', 'labels')
TEST_IMAGES_DIR = os.path.join(WORKSPACE_ROOT, 'data', 'test', 'images')
TEST_LABELS_DIR = os.path.join(WORKSPACE_ROOT, 'data', 'test', 'labels')

# Create val and test directories if not exist
os.makedirs(VAL_IMAGES_DIR, exist_ok=True)
os.makedirs(VAL_LABELS_DIR, exist_ok=True)
os.makedirs(TEST_IMAGES_DIR, exist_ok=True)
os.makedirs(TEST_LABELS_DIR, exist_ok=True)

# Get all image files
image_files = [f for f in os.listdir(IMAGES_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
image_files.sort()
random.seed(42)
random.shuffle(image_files)

total = len(image_files)
train_count = int(total * 0.7)
val_count = int(total * 0.2)
test_count = total - train_count - val_count

train_files = image_files[:train_count]
val_files = image_files[train_count:train_count+val_count]
test_files = image_files[train_count+val_count:]

def move_files(files, dest_img_dir, dest_lbl_dir):
    for img_file in files:
        lbl_file = os.path.splitext(img_file)[0] + '.txt'
        src_img = os.path.join(IMAGES_DIR, img_file)
        src_lbl = os.path.join(LABELS_DIR, lbl_file)
        dst_img = os.path.join(dest_img_dir, img_file)
        dst_lbl = os.path.join(dest_lbl_dir, lbl_file)
        if os.path.exists(src_img):
            shutil.move(src_img, dst_img)
        if os.path.exists(src_lbl):
            shutil.move(src_lbl, dst_lbl)

# Move val and test files (ย้ายและลบไฟล์ต้นฉบับ)
move_files(val_files, VAL_IMAGES_DIR, VAL_LABELS_DIR)
move_files(test_files, TEST_IMAGES_DIR, TEST_LABELS_DIR)

print(f"Total images: {total}")
print(f"Train: {train_count}, Val: {val_count}, Test: {test_count}")
print("Split complete. Files moved to respective folders and removed from train folder.")
