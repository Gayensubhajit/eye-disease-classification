import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor

from src.data.preprocessing import crop_fundus_area, apply_clahe

SRC_SPLITS = [
    ("train", Path("data_clean/train")),
    ("val", Path("data_clean/val"))
]
DEST_ROOT = Path("data_clean_lossless_cache")

def process_single_image(args):
    src_file, dst_file = args
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Read raw image
    raw_bgr = cv2.imread(str(src_file))
    if raw_bgr is None:
        raise ValueError(f"Failed to read image: {src_file}")
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    
    # 2. Existing pipeline: crop_fundus_area -> apply_clahe
    cropped = crop_fundus_area(raw_rgb)
    clahe_exact = apply_clahe(cropped, clip_limit=2.0, tile_grid_size=(8, 8))
    
    # 3. Save as lossless PNG (compression level 1 for maximum speed and 100% bit-exactness)
    clahe_bgr = cv2.cvtColor(clahe_exact, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(dst_file), clahe_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    
    # 4. Strict round-trip verification: read back and verify bit-level identity
    read_back_bgr = cv2.imread(str(dst_file))
    read_back_rgb = cv2.cvtColor(read_back_bgr, cv2.COLOR_BGR2RGB)
    
    if not np.array_equal(clahe_exact, read_back_rgb):
        diff = np.abs(clahe_exact.astype(int) - read_back_rgb.astype(int))
        raise AssertionError(f"Lossless verification failed on {src_file}! Max diff: {np.max(diff)}")
        
    return src_file.name

def main():
    print("=== GENERATING LOSSLESS DETERMINISTIC PREPROCESSING CACHE ===")
    t0 = time.perf_counter()
    tasks = []
    
    for split_name, split_path in SRC_SPLITS:
        if not split_path.exists():
            continue
        class_dirs = [d for d in split_path.iterdir() if d.is_dir()]
        for cdir in class_dirs:
            # Skip Pterygium if present (though Pterygium is only in disk root, not clean)
            if cdir.name == "Pterygium":
                continue
            images = sorted(list(cdir.glob("*.jpg")) + list(cdir.glob("*.jpeg")) + list(cdir.glob("*.png")))
            for img in images:
                dst = DEST_ROOT / split_name / cdir.name / f"{img.stem}.png"
                tasks.append((img, dst))
                
    print(f"Total images to process & verify: {len(tasks)}")
    
    num_workers = min(os.cpu_count() or 4, 8)
    print(f"Launching ProcessPoolExecutor with {num_workers} parallel workers...")
    
    done_count = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for res in executor.map(process_single_image, tasks):
            done_count += 1
            if done_count % 500 == 0 or done_count == len(tasks):
                print(f"  [{done_count}/{len(tasks)}] images processed and 100% verified.")
                
    elapsed = time.perf_counter() - t0
    print(f"\nSUCCESS: Generated and verified {done_count} images in {elapsed:.1f} seconds ({done_count/elapsed:.1f} img/s).")
    print(f"Cache location: {DEST_ROOT.resolve()}")
    
    # Print cache stats
    total_bytes = sum(f.stat().st_size for f in DEST_ROOT.rglob("*.png"))
    print(f"Total cache size: {total_bytes / (1024**3):.2f} GB across {len(list(DEST_ROOT.rglob('*.png')))} lossless PNGs.")

if __name__ == "__main__":
    main()
