"""
Threshold Tuning Utility for YuNet + SFace.
Evaluates FAR (False Acceptance Rate), FRR (False Rejection Rate), accuracy,
and processing speed across thresholds for the new Apache 2.0 pipeline.

Usage:
  uv run python src/tune.py --dir data/photos/
"""

import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Ensure project root is in sys.path so we can import from src
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from database import get_session, load_all_persons
from recognizer import extract_embedding, recognize_embedding


def load_validation_images(test_dir: Path, gallery_names: list[str]) -> list[tuple[str, np.ndarray, str]]:
    """
    Loads test images from directory.
    Ground truth is determined if the registered name is a substring of the filename,
    otherwise it is treated as 'unknown'.
    """
    test_cases = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for path in test_dir.glob(ext):
            filename_lower = path.name.lower()
            ground_truth = "unknown"
            
            # Match registered name in filename (case-insensitive)
            for name in gallery_names:
                if name.lower() in filename_lower:
                    ground_truth = name
                    break
            
            img = cv2.imread(str(path))
            if img is None:
                print(f"[WARN] Cannot read image: {path.name}")
                continue
            
            test_cases.append((path.name, img, ground_truth))
            
    return test_cases


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the image by a given angle to simulate variance."""
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    return cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)


def tune_thresholds(test_dir: str):
    test_path = Path(test_dir)
    if not test_path.is_dir():
        print(f"[ERR] Validation directory does not exist: {test_path}")
        sys.exit(1)

    # 1. Load gallery from database
    session = get_session()
    records = load_all_persons(session)
    session.close()

    if not records:
        print("[ERR] The database gallery is empty. Register some faces first.")
        sys.exit(1)

    gallery = {r.name: r.embedding for r in records}
    gallery_names = list(gallery.keys())

    # 2. Load images
    print(f"[INFO] Scanning directory '{test_dir}'...")
    test_cases = load_validation_images(test_path, gallery_names)
    
    if not test_cases:
        print(f"[WARN] No validation images (*.jpg, *.jpeg, *.png) found in {test_path}")
        return

    # Check if we are running in self-test/cross-val mode (evaluating the main gallery directory)
    is_self_test = False
    registered_set = set(gallery_names)
    test_gt_set = set(gt for _, _, gt in test_cases if gt != "unknown")
    if registered_set == test_gt_set:
        is_self_test = True
        print("[INFO] Running in Cross-Comparison & Augmentation Mode (testing directly on gallery images).")

    # 3. Process cases & generate embeddings + measure speed
    processed_cases = []
    total_extract_time = 0.0
    num_extractions = 0
    
    if is_self_test:
        print("[INFO] Generating augmented variations (rotations) to test False Rejection Rate (FRR)...")
        for filename, img, ground_truth in test_cases:
            t0 = time.perf_counter()
            emb = extract_embedding(img)
            t1 = time.perf_counter()
            total_extract_time += (t1 - t0)
            num_extractions += 1
            if emb is not None:
                processed_cases.append((filename, emb, ground_truth, True))

            for angle in (-5.0, 5.0):
                aug_img = rotate_image(img, angle)
                t0 = time.perf_counter()
                emb_aug = extract_embedding(aug_img)
                t1 = time.perf_counter()
                total_extract_time += (t1 - t0)
                num_extractions += 1
                if emb_aug is not None:
                    processed_cases.append((f"{filename}_rot_{angle}", emb_aug, ground_truth, False))
    else:
        print("[INFO] Extracting embeddings for validation images...")
        for filename, img, ground_truth in test_cases:
            t0 = time.perf_counter()
            emb = extract_embedding(img)
            t1 = time.perf_counter()
            total_extract_time += (t1 - t0)
            num_extractions += 1
            if emb is None:
                print(f"  [SKIP] No face detected in: {filename}")
                continue
            is_impostor = (ground_truth == "unknown")
            processed_cases.append((filename, emb, ground_truth, is_impostor))

    if not processed_cases:
        print("[ERR] No face embeddings could be extracted.")
        return

    avg_ms = (total_extract_time / num_extractions) * 1000 if num_extractions > 0 else 0
    fps = num_extractions / total_extract_time if total_extract_time > 0 else 0
    print(f"[INFO] Pipeline speed (YuNet + SFace): {avg_ms:.1f} ms/face  |  {fps:.1f} FPS")

    # 4. Evaluate across threshold ranges (for SFace cosine distance, usually ranges from 0.10 to 0.70)
    thresholds = np.arange(0.10, 1.01, 0.05)
    results = []

    print("\n[INFO] Evaluating threshold values...")
    for t in thresholds:
        tp = fp = fn = tn = 0
        total_genuine = total_impostor = 0

        for filename, emb, ground_truth, is_impostor_test in processed_cases:
            if is_self_test:
                if is_impostor_test:
                    temp_gallery = {name: val for name, val in gallery.items() if name != ground_truth}
                    match_res = recognize_embedding(emb, temp_gallery, threshold=t)
                    pred_name = match_res.name
                    total_impostor += 1
                    if pred_name == "unknown":
                        tn += 1
                    else:
                        fp += 1
                else:
                    match_res = recognize_embedding(emb, gallery, threshold=t)
                    pred_name = match_res.name
                    total_genuine += 1
                    if pred_name == ground_truth:
                        tp += 1
                    elif pred_name == "unknown":
                        fn += 1
                    else:
                        fp += 1
            else:
                match_res = recognize_embedding(emb, gallery, threshold=t)
                pred_name = match_res.name
                if not is_impostor_test:
                    total_genuine += 1
                    if pred_name == ground_truth:
                        tp += 1
                    elif pred_name == "unknown":
                        fn += 1
                    else:
                        fp += 1
                else:
                    total_impostor += 1
                    if pred_name == "unknown":
                        tn += 1
                    else:
                        fp += 1

        far = (fp / total_impostor) * 100 if total_impostor > 0 else 0.0
        frr = (fn / total_genuine) * 100 if total_genuine > 0 else 0.0
        accuracy = ((tp + tn) / (total_genuine + total_impostor)) * 100

        results.append({
            "threshold": t, "accuracy": accuracy, "far": far, "frr": frr,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn
        })

    # 5. Output comparison results
    print("\n## Threshold Evaluation Summary\n")
    print("| Threshold | Accuracy | FAR (False Accept %) | FRR (False Reject %) | TP/FP/FN/TN |")
    print("|-----------|----------|----------------------|----------------------|-------------|")
    for r in results:
        counts = f"{r['tp']}/{r['fp']}/{r['fn']}/{r['tn']}"
        print(f"|  {r['threshold']:.2f}     |  {r['accuracy']:5.1f}%  |       {r['far']:5.1f}%        |       {r['frr']:5.1f}%        | {counts:11s} |")

    # Filter out thresholds that have FAR > 0% if possible (security first)
    safe_results = [r for r in results if r["far"] == 0.0]
    if safe_results:
        best_res = max(safe_results, key=lambda x: x["accuracy"])
        print(f"\n[OPTIMAL] Best threshold with 0% FAR is **{best_res['threshold']:.3f}** with **{best_res['accuracy']:.1f}%** accuracy.")
    else:
        best_res = max(results, key=lambda x: x["accuracy"])
        print(f"\n[OPTIMAL] Best threshold is **{best_res['threshold']:.3f}** with **{best_res['accuracy']:.1f}%** accuracy (FAR={best_res['far']:.1f}%).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune YuNet + SFace Threshold")
    parser.add_argument(
        "--dir",
        default="data/photos",
        help="Path to directory containing test/validation images (default: data/photos)"
    )
    parser.add_argument(
        "--compare-models",
        action="store_true",
        help="Deprecated for InsightFace models. Swapped to YuNet + SFace."
    )
    args = parser.parse_args()

    if args.compare_models:
        print("[INFO] Model comparison is deprecated. Swapped to YuNet + SFace for commercial safety.")
        tune_thresholds(args.dir)
    else:
        tune_thresholds(args.dir)
