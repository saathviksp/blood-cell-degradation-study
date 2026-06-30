import cv2
import os

# Define input and output folders
INPUT_FOLDER = "data/raw"
OUTPUT_FOLDER = "data/processed"


def preprocess_image(image):
    """
    Apply the full preprocessing pipeline (resize -> CLAHE
    contrast enhancement -> light denoise) to a single image.

    Args:
        image: BGR numpy array, e.g. from cv2.imread() or
               cv2.imdecode() of an uploaded file.

    Returns:
        BGR numpy array, 512x512, contrast-enhanced and denoised.
    """

    # -------------------------------
    # Step 1: Resize image
    # -------------------------------
    image = cv2.resize(image, (512, 512))

    # -------------------------------
    # Step 2: Contrast Enhancement
    # -------------------------------

    # Convert image to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Split channels
    l, a, b = cv2.split(lab)

    # Apply CLAHE to brightness channel
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    cl = clahe.apply(l)

    # Merge channels back
    enhanced_lab = cv2.merge((cl, a, b))

    # Convert back to BGR
    image = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )

    # -------------------------------
    # Step 3: Light Noise Reduction
    # -------------------------------
    image = cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )

    return image


def run_batch(input_folder=INPUT_FOLDER, output_folder=OUTPUT_FOLDER):
    """Original batch-script behavior: process every image in a folder."""

    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(input_folder):

        if filename.endswith((".jpg", ".jpeg", ".png")):

            image_path = os.path.join(input_folder, filename)
            image = cv2.imread(image_path)

            if image is None:
                print(f"Could not read {filename}")
                continue

            processed = preprocess_image(image)

            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, processed)

            print(f"Processed: {filename}")

    print("Preprocessing complete 🚀")


if __name__ == "__main__":
    run_batch()