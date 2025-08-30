import os
from PIL import Image
# Assuming 'path' has the dataset directory or ZIP file location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, "..", "Data", "archive.zip")

# If it's a ZIP file, extract it first
import zipfile
if dataset_path.endswith(".zip"):
    extract_dir = os.path.join(os.path.dirname(dataset_path), "celeba_dataset")
    with zipfile.ZipFile(dataset_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    dataset_path = extract_dir

print("Dataset available at:", dataset_path)
# You can now load images or CSV files from 'dataset_path'

# For example, list files:
print(len(os.listdir(dataset_path)))



# Path to extracted images folder
images_folder = dataset_path

# List all image files (e.g., JPG)
image_files = [f for f in os.listdir(images_folder) if f.endswith('.JPG') or f.endswith('.jpg')]

# Example: Open and display the first image
# image_path = os.path.join(images_folder, image_files[0])
# image = Image.open(image_path)
# image.show()  # or process as needed

# Load images in a loop or for your ML pipeline
for img_file in image_files[:10]:  # sample 10 images
    img_path = os.path.join(images_folder, img_file)
    img = Image.open(img_path)
    # preprocess or feed to model