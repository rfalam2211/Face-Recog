"""
Face Recognition — CLI entry point.

Usage:
  uv run python src/main.py register <name> <photo_path>
  uv run python src/main.py recognize <photo_path>
  uv run python src/main.py camera
  uv run python src/main.py gate [--gate-name "Gate A"]
  uv run python src/main.py gate-log
  uv run python src/main.py list
  uv run python src/main.py delete <name>
  uv run python src/main.py init-db
  uv run python src/main.py import-dir <photos_dir>
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path so "from src import ..." works
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import cv2
import numpy as np

from database import (
    init_db,
    get_session,
    save_person,
    load_all_persons,
    delete_person,
    log_entry,
    has_entered_today,
    get_entries_today,
)
from recognizer import (
    extract_embedding,
    recognize_embedding,
    load_gallery_from_directory,
    detect_faces,
    extract_embedding_from_face,
)


def cmd_init_db(_args):
    init_db()
    print("[OK] Database tables created.")


def cmd_register(args):
    name = args.name
    photo_path = Path(args.photo_path)
    if not photo_path.exists():
        print(f"[ERR] File not found: {photo_path}")
        sys.exit(1)

    img = cv2.imread(str(photo_path))
    if img is None:
        print(f"[ERR] Cannot read image: {photo_path}")
        sys.exit(1)

    emb = extract_embedding(img)
    if emb is None:
        print("[ERR] No face detected in the photo.")
        sys.exit(1)

    session = get_session()
    save_person(session, name, emb)
    session.close()
    print(f"[OK] Registered '{name}' (embedding dim={emb.shape[0]})")


def cmd_recognize(args):
    photo_path = Path(args.photo_path)
    if not photo_path.exists():
        print(f"[ERR] File not found: {photo_path}")
        sys.exit(1)

    img = cv2.imread(str(photo_path))
    if img is None:
        print(f"[ERR] Cannot read image: {photo_path}")
        sys.exit(1)

    emb = extract_embedding(img)
    if emb is None:
        print("[ERR] No face detected in the photo.")
        sys.exit(1)

    session = get_session()
    records = load_all_persons(session)
    session.close()

    gallery = {r.name: r.embedding for r in records}
    result = recognize_embedding(emb, gallery)

    if result.matched:
        print(f"[MATCH] {result.name}  (distance={result.distance:.4f})")
    else:
        print(f"[NO MATCH] unknown  (closest={result.name}, dist={result.distance})")


def cmd_camera(_args):
    """Real-time recognition from webcam."""
    session = get_session()
    records = load_all_persons(session)
    session.close()
    gallery = {r.name: r.embedding for r in records}

    if not gallery:
        print("[WARN] No registered persons in database. Register some first.")
        print("       Use: uv run python src/main.py register <name> <photo>")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERR] Cannot open camera.")
        sys.exit(1)

    print("[INFO] Camera opened. Press 'q' to quit, 's' to snapshot & recognize.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Show live feed
        display = frame.copy()
        cv2.putText(
            display,
            "Press 's' to snapshot, 'q' to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Face Recognition", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            _snapshot_and_recognize(frame, gallery)

    cap.release()
    cv2.destroyAllWindows()


def _snapshot_and_recognize(frame: np.ndarray, gallery: dict):
    emb = extract_embedding(frame)
    if emb is None:
        print("[RESULT] No face detected in snapshot.")
        return

    result = recognize_embedding(emb, gallery)
    if result.matched:
        print(f"[RESULT] Recognized: {result.name}  (dist={result.distance:.4f})")
    else:
        print(f"[RESULT] Unknown person  (closest={result.name}, dist={result.distance})")


# --------------- Stadium Gate Scanner ---------------

def cmd_gate(args):
    """Real-time stadium gate entrance scanner with entry logging."""
    gate_name = args.gate_name

    # Load gallery
    session = get_session()
    records = load_all_persons(session)
    gallery = {r.name: r.embedding for r in records}

    if not gallery:
        print("[WARN] No registered persons in database. Register some first.")
        session.close()
        return

    # Count today's entries so far
    entries_today = len(get_entries_today(session))
    session_entries = 0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERR] Cannot open camera.")
        session.close()
        sys.exit(1)

    print(f"[INFO] Stadium Gate Scanner started — {gate_name}")
    print(f"[INFO] {len(gallery)} registered person(s) loaded.")
    print(f"[INFO] Entries today so far: {entries_today}")
    print("[INFO] Press 'q' to quit.\n")

    # Cooldown tracker: {person_name: last_scan_timestamp}
    cooldowns: dict[str, float] = {}
    COOLDOWN_SECONDS = 3.0

    # Status overlay state
    overlay_text = ""
    overlay_color = (200, 200, 200)
    overlay_expire = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        now = time.time()

        # Detect faces using YuNet
        faces = detect_faces(frame)

        for face in faces:
            x1, y1, x2, y2 = face.bbox
            emb = extract_embedding_from_face(frame, face)
            if emb is None:
                continue
            result = recognize_embedding(emb, gallery)

            if result.matched:
                person_name = result.name

                # Check cooldown
                last_scan = cooldowns.get(person_name, 0)
                if now - last_scan < COOLDOWN_SECONDS:
                    # Still in cooldown — just show the box, don't re-log
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 200, 255), 2)
                    cv2.putText(display, f"{person_name}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                    continue

                cooldowns[person_name] = now

                # Check if already entered today
                already = has_entered_today(session, person_name)

                if already:
                    # Already entered — yellow warning
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 200, 255), 3)
                    cv2.putText(display, f"{person_name}", (x1, y1 - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                    cv2.putText(display, "ALREADY ENTERED", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
                    overlay_text = f"[!] {person_name} — ALREADY ENTERED"
                    overlay_color = (0, 200, 255)
                    overlay_expire = now + 2.0
                    print(f"  [WARN] {person_name} already entered today at {gate_name}")
                else:
                    # New entry — log it! Green box
                    log_entry(session, person_name, gate_name)
                    entries_today += 1
                    session_entries += 1
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(display, f"{person_name}", (x1, y1 - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display, "ENTRY LOGGED", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    overlay_text = f"[OK] {person_name} — ENTRY LOGGED"
                    overlay_color = (0, 255, 0)
                    overlay_expire = now + 2.0
                    print(f"  [ENTRY] {person_name} entered via {gate_name} (total today: {entries_today})")
            else:
                # Unknown person — red box
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(display, "UNKNOWN", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Draw footer bar
        h, w = display.shape[:2]
        cv2.rectangle(display, (0, h - 40), (w, h), (30, 30, 30), -1)
        footer = f"{gate_name}  |  Today (DB): {entries_today}  |  Session: {session_entries}  |  'r': reset session, 'q': quit"
        cv2.putText(display, footer, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Draw status overlay (temporary notification)
        if now < overlay_expire:
            cv2.rectangle(display, (0, 0), (w, 50), (30, 30, 30), -1)
            cv2.putText(display, overlay_text, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, overlay_color, 2)

        cv2.imshow(f"Stadium Gate — {gate_name}", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            session_entries = 0
            cooldowns.clear()
            overlay_text = "[RESET] Session count & cooldowns cleared"
            overlay_color = (255, 150, 0)
            overlay_expire = now + 2.0
            print("  [INFO] Local scan process count and cooldowns reset. Database preserved.")

    cap.release()
    cv2.destroyAllWindows()
    session.close()
    print(f"\n[INFO] Gate scanner stopped. Total entries today: {entries_today}")


def cmd_gate_log(_args):
    """Print all gate entries logged today."""
    session = get_session()
    entries = get_entries_today(session)
    session.close()

    if not entries:
        print("(no entries logged today)")
        return

    print(f"\n  Stadium Entry Log — {len(entries)} entries today\n")
    print(f"  {'#':>3}  {'Name':20s}  {'Gate':12s}  {'Time'}")
    print(f"  {'---':>3}  {'----':20s}  {'----':12s}  {'----'}")
    for i, e in enumerate(entries, 1):
        time_str = e.entered_at.strftime("%H:%M:%S")
        print(f"  {i:3d}  {e.person_name:20s}  {e.gate:12s}  {time_str}")

    print()


# --------------- Other Commands ---------------

def cmd_list(_args):
    session = get_session()
    records = load_all_persons(session)
    session.close()
    if not records:
        print("(no persons registered)")
        return
    for r in records:
        print(f"  {r.id:3d}  {r.name:20s}  embedding dim={r.embedding.shape[0]}")


def cmd_delete(args):
    session = get_session()
    ok = delete_person(session, args.name)
    session.close()
    if ok:
        print(f"[OK] Deleted '{args.name}'")
    else:
        print(f"[WARN] Person '{args.name}' not found.")


def cmd_import_dir(args):
    """Import all photos from a directory into the database."""
    photos_dir = Path(args.photos_dir)
    if not photos_dir.is_dir():
        print(f"[ERR] Not a directory: {photos_dir}")
        sys.exit(1)

    gallery = load_gallery_from_directory(photos_dir)
    if not gallery:
        print("[WARN] No valid faces found in directory.")
        return

    session = get_session()
    for name, emb in gallery.items():
        save_person(session, name, emb)
    session.close()
    print(f"[OK] Imported {len(gallery)} person(s) into database.")


def cmd_clear_entries(_args):
    """Clear all gate entry logs in the database."""
    confirm = input("Are you sure you want to clear all entry logs in the database? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted.")
        return
    from database import clear_all_entries
    session = get_session()
    count = clear_all_entries(session)
    session.close()
    print(f"[OK] Cleared {count} entry log(s) from the database.")


def cmd_serve(args):
    """Start the FastAPI API server."""
    try:
        import uvicorn
    except ImportError:
        print("[ERR] uvicorn is not installed. Run: uv add 'uvicorn[standard]'")
        sys.exit(1)

    print(f"[INFO] Starting Face Recognition API server on {args.host}:{args.port}")
    print(f"[INFO] API docs available at http://{args.host}:{args.port}/docs")
    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


def main():
    parser = argparse.ArgumentParser(description="Face Recognition CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Create database tables")

    p_register = sub.add_parser("register", help="Register a new person")
    p_register.add_argument("name")
    p_register.add_argument("photo_path")

    p_recognize = sub.add_parser("recognize", help="Recognize a face in a photo")
    p_recognize.add_argument("photo_path")

    sub.add_parser("camera", help="Real-time recognition via webcam")

    p_gate = sub.add_parser("gate", help="Stadium gate entrance scanner")
    p_gate.add_argument("--gate-name", default="Gate A", help="Name of the gate (default: Gate A)")

    sub.add_parser("gate-log", help="View today's gate entry log")

    sub.add_parser("list", help="List registered persons")

    p_delete = sub.add_parser("delete", help="Delete a person")
    p_delete.add_argument("name")

    p_import = sub.add_parser("import-dir", help="Import photos from a directory")
    p_import.add_argument("photos_dir")

    sub.add_parser("clear-entries", help="Clear all gate entry logs in the database (reset total entries)")

    p_serve = sub.add_parser("serve", help="Start the Face Recognition API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development")

    args = parser.parse_args()

    commands = {
        "init-db": cmd_init_db,
        "register": cmd_register,
        "recognize": cmd_recognize,
        "camera": cmd_camera,
        "gate": cmd_gate,
        "gate-log": cmd_gate_log,
        "list": cmd_list,
        "delete": cmd_delete,
        "import-dir": cmd_import_dir,
        "clear-entries": cmd_clear_entries,
        "serve": cmd_serve,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()