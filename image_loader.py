import pandas as pd
import requests
import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# --- Configuration for Maximum Speed ---
IMAGE_FOLDER = './data/train/images_download'
# Set a high number of workers for an I/O-bound task like downloading
MAX_WORKERS = 25
IMAGE_LINKS_COLUMN = 'image_link'
REQUESTS_TIMEOUT = 10  # seconds - prevents threads from hanging indefinitely

# --- 1. Define the Download Function ---

def download_image(url):
    """
    Downloads a single image and returns 1 for success, 0 for failure.
    """
    try:
        # Construct filename
        filename = os.path.join(IMAGE_FOLDER, os.path.basename(url).split('?')[0])
        
        # Check if the file already exists (to avoid re-downloading)
        if os.path.exists(filename):
            return 1 # Count as successful if already present

        # Get the image data with a timeout
        response = requests.get(url, stream=True, timeout=REQUESTS_TIMEOUT)
        response.raise_for_status() 

        # Save the image content
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                
        return 1 # Success
    
    except requests.exceptions.RequestException as e:
        # print(f"❌ Failed to download {url}: {e}") # Keep this commented for speed
        return 0 # Failure
    except Exception as e:
        return 0 # Unexpected error

# --- 2. Main Execution Block ---

def download_images_from_dataframe(df):
    """
    Manages folder creation and thread pool execution with tqdm progress.
    """
    print(f"Starting large-scale download with {MAX_WORKERS} threads...")
    
    # Create the images folder
    os.makedirs(IMAGE_FOLDER, exist_ok=True)
    print(f"Target folder '{IMAGE_FOLDER}' is ready.")

    # Get the list of links
    links = df[IMAGE_LINKS_COLUMN].dropna().astype(str).tolist()
    
    if not links:
        print("No valid image links found.")
        return

    total_links = len(links)
    successful_downloads = 0

    # Use ThreadPoolExecutor to download images concurrently
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        
        # Map the download_image function to all links
        results_iterator = executor.map(download_image, links)
        
        # Wrap the iterator with tqdm to display progress
        for result in tqdm(results_iterator, total=total_links, desc="Downloading Images (High Concurrency)"):
            successful_downloads += result


    # 2.4 Summary
    print("\n--- Download Summary ---")
    print(f"Total links processed: {total_links}")
    print(f"Target minimum downloads: 35,000")
    print(f"Successful downloads: {successful_downloads}")
    print(f"Failed downloads: {total_links - successful_downloads}")
    
    if successful_downloads == len(df):
        print("✅ Goal achieved!")
    else:
        print("⚠️ Goal not met. Few images lost.")


# To simulate a smaller run for testing purposes, uncomment the line below:
df = pd.read_csv("./data/combined_parsed.csv", usecols=['image_link']) 
download_images_from_dataframe(df)