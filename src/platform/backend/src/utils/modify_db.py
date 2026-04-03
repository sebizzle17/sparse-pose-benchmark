import shutil
import sqlite3
import os
DB_PATH = "src/platform/backend/data.db"
BACKUP_PATH = "src/platform/backend/data_backup.db"

def check_db_file_correct():
    if not os.path.exists(DB_PATH):
        print(f"Database file '{DB_PATH}' not found.")
        exit(1)

def copy_db():
    check_db_file_correct()
    shutil.copy(DB_PATH, BACKUP_PATH)
    print(f"Backup created at '{BACKUP_PATH}'")

    if check_db_file_correct():
        shutil.copy(DB_PATH, BACKUP_PATH)
        print(f"Backup created at '{BACKUP_PATH}'")

def reset_submissions():
    copy_db()  # Create a backup before resetting
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("DROP TABLE submissions")
        cursor.execute("DROP TABLE scores")
        print("Dropped 'submissions' and 'scores' tables.")
    except Exception as e:
        print("Failed to drop 'submissions':", e)
    conn.commit()
    conn.close()
    create_db()  # Recreate the database after dropping the table

def reset_users():
    copy_db()  # Create a backup before resetting
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("DROP TABLE IF EXISTS users")
        print("Dropped 'users' table.")
    except Exception as e:
        print("Failed to drop 'users':", e)
    conn.commit()
    conn.close()
    create_db()  # Recreate the database after dropping the table

def create_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE,
            password_hash TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS submissions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            display_name TEXT,
            short_name TEXT,
            version TEXT,
            full_name TEXT,
            pub_title TEXT,
            pub_authors TEXT,
            pub_venue TEXT,
            pub_url TEXT,
            description TEXT,
            hardware TEXT,
            parameters TEXT,
            availability TEXT,
            availability_url TEXT,
            contact_email TEXT,
            status TEXT CHECK(status IN ('uncompleted', 'published')),
            FOREIGN KEY(user_id) REFERENCES users(id),
            UNIQUE(short_name, version)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            submission_id INTEGER,
            dataset TEXT,
            angle REAL,
            sip REAL,
            joint_pos REAL,
            jitter REAL,
            abs_jitter REAL,
            drift REAL,
            foot_pen REAL,
            foot_sliding REAL,
            mpjve REAL,
            trans_2m REAL,
            trans_5m REAL,
            FOREIGN KEY(submission_id) REFERENCES submissions(id)
        )
    """)
    conn.commit()
    conn.close()
    print("Database created.")

def view_db(relation: str):
    if relation not in ["users", "submissions", "scores"]:
        print("Invalid relation. Choose from 'users', 'submissions', or 'scores'.")
        return
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT * FROM {relation}")
        rows = cursor.fetchall()
        for row in rows:
            print(row)
    except Exception as e:
        print(f"Failed to query '{relation}':", e)
    conn.close()

def recreate_submissions_from_files(user_id, import_submissions_dir, keep_old=False):
    """
    Recreate the submissions and scores tables from files in the submissions/ directory.
    """
    import json
    new_submissions_dir = "src/platform/backend/submissions"
    os.makedirs(new_submissions_dir, exist_ok=True)

    if not keep_old:
        reset_submissions()
        # Delete new_submissions_dir contents
        for f in os.listdir(new_submissions_dir):
            file_path = os.path.join(new_submissions_dir, f)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Warning: Could not delete {file_path}: {e}")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Iterate over folders in submissions/
    if not os.path.isdir(import_submissions_dir):
        print(f"Import Submissions '{import_submissions_dir}' not found.")
        return
    
    folders = [f for f in os.listdir(import_submissions_dir) if os.path.isdir(os.path.join(import_submissions_dir, f))]
    for folder in sorted(folders):
        folder_path = os.path.join(import_submissions_dir, folder)
        info_path = os.path.join(folder_path, "submission_info.json")
        eval_path = os.path.join(folder_path, "evaluation.json")
        # Read submission_info.json
        try:
            with open(info_path, "r") as f:
                info = json.load(f)
        except Exception as e:
            print(f"Warning: Could not read {info_path}: {e}")
            continue
        # Read evaluation.json
        try:
            with open(eval_path, "r") as f:
                evaluation = json.load(f)
        except Exception as e:
            print(f"Warning: Could not read {eval_path}: {e}")
            continue

        # Prepare submission row
        short_name = info.get("shortName", "")
        version = info.get("version")
        display_name = f"{short_name} v{version}" if version else short_name
        # Insert into submissions
        try:
            cursor.execute("""
                INSERT INTO submissions (
                    user_id, display_name, short_name, version, full_name, pub_title, pub_authors, pub_venue, pub_url,
                    description, hardware, parameters, availability, availability_url, contact_email, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id,
                display_name,
                short_name,
                version,
                info.get("fullName"),
                info.get("pubTitle"),
                info.get("pubAuthors"),
                info.get("pubVenue"),
                info.get("pubUrl"),
                info.get("description"),
                info.get("hardware"),
                info.get("parameters"),
                info.get("availability"),
                info.get("availabilityUrl"),
                info.get("contactEmail"),
                info.get("status") if info.get("status") in ("uncompleted", "published") else "published"
            ))
            conn.commit()
            submission_id = cursor.lastrowid
        except Exception as e:
            print(f"Warning: Failed to insert submission for {folder}: {e}")
            continue

        # Parse evaluation.json for metrics for all datasets
        try:
            overall = evaluation.get("overall", {})
            if not overall:
                raise Exception("Missing 'overall' section.")
            for dataset, dataset_metrics in overall.items():
                metrics = {
                    "angle": dataset_metrics.get("angle"),
                    "sip": dataset_metrics.get("sip"),
                    "joint_pos": dataset_metrics.get("joint_pos"),
                    "jitter": dataset_metrics.get("jitter"),
                    "abs_jitter": dataset_metrics.get("abs_jitter"),
                    "drift": dataset_metrics.get("drift"),
                    "foot_pen": dataset_metrics.get("foot_pen"),
                    "foot_sliding": dataset_metrics.get("foot_sliding"),
                    "mpjve": dataset_metrics.get("mpjve"),
                    "trans_2m": dataset_metrics.get("trans_2m"),
                    "trans_5m": dataset_metrics.get("trans_5m"),
                }
                try:
                    cursor.execute("""
                        INSERT INTO scores (
                            submission_id, dataset, angle, sip, joint_pos, jitter, abs_jitter, drift, foot_pen, foot_sliding, mpjve, trans_2m, trans_5m
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        submission_id,
                        dataset,
                        metrics["angle"],
                        metrics["sip"],
                        metrics["joint_pos"],
                        metrics["jitter"],
                        metrics["abs_jitter"],
                        metrics["drift"],
                        metrics["foot_pen"],
                        metrics["foot_sliding"],
                        metrics["mpjve"],
                        metrics["trans_2m"],
                        metrics["trans_5m"],
                    ))
                    conn.commit()
                except Exception as e:
                    print(f"Warning: Failed to insert score for {folder} dataset {dataset}: {e}")
                    continue
        except Exception as e:
            print(f"Warning: Failed to parse metrics from {eval_path}: {e}")
            continue

        # Check if we need to copy submission files

        dest_folder = os.path.join(new_submissions_dir, str(submission_id))
        try:
            shutil.copytree(folder_path, dest_folder)
        except Exception as e:
            print(f"Warning: Could not copy files to {dest_folder}: {e}")

        print(f"Processed submission folder: {folder}")
    conn.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Database modification script")
    parser.add_argument("command", choices=["copy", "create", "reset-user", "reset-submissions", "view-users", "view-scores", "recreate-submissions"], help="Mode of operation [copy, create, reset-user, reset-submissions, view-users, view-scores, recreate-submissions]")
    parser.add_argument("--user-id", type=int, help="User ID for recreating submissions")
    parser.add_argument("--path", type=str, help="Path to new submissions", default=DB_PATH)
    parser.add_argument("--keep-old", action="store_true", help="Keep old submissions when recreating")
    args = parser.parse_args()
    check_db_file_correct()

    if args.command == "copy":
        copy_db()
    elif args.command == "create":
        create_db()
    elif args.command == "reset-user":
        reset_users()
    elif args.command == "reset-submissions":
        reset_submissions()
    elif args.command == "view-users":
        view_db("users")
    elif args.command == "view-scores":
        view_db("scores")
    elif args.command == "recreate-submissions":
        if args.user_id is None or args.user_id <= 0 or args.path is None:
            print("Error: --user-id is required for 'recreate-submissions' command.")
            exit(1)
        recreate_submissions_from_files(args.user_id, args.path, args.keep_old)
    else:
        print("Unknown command. Use 'copy', 'create', 'reset-user', or 'reset-submissions'.")
        exit(1)
    