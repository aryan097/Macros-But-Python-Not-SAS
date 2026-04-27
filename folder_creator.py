r"""
Folder Manager Utility
----------------------
Manage folders in an S3 bucket and on the local hard drive.

Supported operations:
    create   - Create a folder (idempotent)
    exists   - Check if a folder exists
    delete   - Delete a folder (and optionally its contents)
    list     - List immediate contents of a folder
    info     - Show folder size, file count, last-modified
    copy     - Copy a folder (recursive)
    move     - Move/rename a folder (recursive)
    sync     - Mirror a local folder structure to S3 (folders only, no files)

Each operation is exposed as a callable function AND a CLI sub-command,
so the script can be re-invoked from a shell or imported as a library.

S3 credentials live in config.ini; never hard-code them here.

Usage examples:
    python folder_creator.py create --target s3    --path raw/2026/04/ --bucket my-bucket
    python folder_creator.py create --target local --path D:\data\raw\2026\04\
    python folder_creator.py exists --target both  --path raw/2026/04/ --bucket my-bucket --local-root D:\data
    python folder_creator.py delete --target s3    --path raw/2026/04/ --bucket my-bucket --recursive --yes
    python folder_creator.py list   --target local --path D:\data\raw\
    python folder_creator.py info   --target s3    --path raw/2026/04/ --bucket my-bucket
    python folder_creator.py copy   --target local --path src/ --dest backup/src/
    python folder_creator.py move   --target s3    --path old/ --dest new/ --bucket my-bucket
    python folder_creator.py sync   --path D:\data\raw\ --bucket my-bucket --s3-prefix archive/

Most commands also support:
    --path-file  paths.txt   (batch mode, one path per line)
    --dry-run                (log what would happen, change nothing)
"""

import argparse
import configparser
import logging
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

# ---------- Logging setup ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("folder_manager")


# ============================================================
# Config + S3 client
# ============================================================
def load_s3_config(config_path: str = "config.ini") -> dict:
    """Load S3 credentials and defaults from a .ini file."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    parser = configparser.ConfigParser()
    parser.read(config_path)

    if "aws" not in parser:
        raise ValueError("Missing [aws] section in config.ini")

    return {
        "aws_access_key_id": parser["aws"].get("aws_access_key_id"),
        "aws_secret_access_key": parser["aws"].get("aws_secret_access_key"),
        "region_name": parser["aws"].get("region_name", "ap-south-1"),
        "default_bucket": parser.get("s3", "default_bucket", fallback=None),
    }


_s3_client = None


def get_s3_client(config_path: str = "config.ini"):
    """Build (and cache) a boto3 S3 client."""
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    cfg = load_s3_config(config_path)
    _s3_client = boto3.client(
        "s3",
        aws_access_key_id=cfg["aws_access_key_id"],
        aws_secret_access_key=cfg["aws_secret_access_key"],
        region_name=cfg["region_name"],
    )
    return _s3_client


def _normalize_s3_prefix(folder_path: str) -> str:
    """Strip leading '/', enforce trailing '/'."""
    folder_path = folder_path.lstrip("/")
    if not folder_path.endswith("/"):
        folder_path += "/"
    return folder_path


def _human_size(num_bytes: int) -> str:
    """Convert bytes -> '1.23 MB' style string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} PB"


# ============================================================
# CREATE
# ============================================================
def create_s3_folder(bucket: str, folder_path: str,
                     config_path: str = "config.ini",
                     dry_run: bool = False) -> bool:
    """Create a zero-byte key ending in '/' to represent a folder in S3."""
    folder_path = _normalize_s3_prefix(folder_path)
    try:
        s3 = get_s3_client(config_path)
        try:
            s3.head_object(Bucket=bucket, Key=folder_path)
            log.info("S3 folder already exists: s3://%s/%s", bucket, folder_path)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise

        if dry_run:
            log.info("[DRY-RUN] Would create S3 folder: s3://%s/%s", bucket, folder_path)
            return True

        s3.put_object(Bucket=bucket, Key=folder_path)
        log.info("Created S3 folder: s3://%s/%s", bucket, folder_path)
        return True

    except NoCredentialsError:
        log.error("AWS credentials missing or invalid in %s", config_path)
        return False
    except ClientError as e:
        log.error("S3 error creating s3://%s/%s -> %s", bucket, folder_path, e)
        return False


def create_local_folder(folder_path: str, dry_run: bool = False) -> bool:
    """Create a local folder recursively (idempotent)."""
    try:
        path = Path(folder_path).expanduser().resolve()
        if path.exists():
            if path.is_dir():
                log.info("Local folder already exists: %s", path)
                return True
            log.error("Path exists but is a file, not a folder: %s", path)
            return False
        if dry_run:
            log.info("[DRY-RUN] Would create local folder: %s", path)
            return True
        path.mkdir(parents=True, exist_ok=True)
        log.info("Created local folder: %s", path)
        return True
    except PermissionError:
        log.error("Permission denied creating: %s", folder_path)
        return False
    except OSError as e:
        log.error("OS error creating %s -> %s", folder_path, e)
        return False


# ============================================================
# EXISTS
# ============================================================
def s3_folder_exists(bucket: str, folder_path: str,
                     config_path: str = "config.ini") -> bool:
    """True if a folder marker OR any object with this prefix exists."""
    folder_path = _normalize_s3_prefix(folder_path)
    try:
        s3 = get_s3_client(config_path)
        try:
            s3.head_object(Bucket=bucket, Key=folder_path)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey"):
                raise
        resp = s3.list_objects_v2(Bucket=bucket, Prefix=folder_path, MaxKeys=1)
        return resp.get("KeyCount", 0) > 0
    except (NoCredentialsError, ClientError) as e:
        log.error("S3 exists-check failed: %s", e)
        return False


def local_folder_exists(folder_path: str) -> bool:
    """True only if the path exists AND is a directory."""
    p = Path(folder_path).expanduser().resolve()
    return p.exists() and p.is_dir()


# ============================================================
# DELETE
# ============================================================
def delete_s3_folder(bucket: str, folder_path: str,
                     config_path: str = "config.ini",
                     recursive: bool = False,
                     dry_run: bool = False) -> bool:
    """
    Delete an S3 folder.
    recursive=False: only the empty marker. Fails if objects exist.
    recursive=True : the marker AND everything under the prefix.
    """
    folder_path = _normalize_s3_prefix(folder_path)
    try:
        s3 = get_s3_client(config_path)

        keys_to_delete = []
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=folder_path):
            for obj in page.get("Contents", []):
                keys_to_delete.append(obj["Key"])

        if not keys_to_delete:
            log.info("Nothing to delete at s3://%s/%s", bucket, folder_path)
            return True

        non_marker = [k for k in keys_to_delete if k != folder_path]
        if non_marker and not recursive:
            log.error("Folder s3://%s/%s contains %d object(s). Use --recursive.",
                      bucket, folder_path, len(non_marker))
            return False

        if dry_run:
            log.info("[DRY-RUN] Would delete %d S3 object(s) under s3://%s/%s",
                     len(keys_to_delete), bucket, folder_path)
            for k in keys_to_delete[:10]:
                log.info("[DRY-RUN]   %s", k)
            if len(keys_to_delete) > 10:
                log.info("[DRY-RUN]   ... and %d more", len(keys_to_delete) - 10)
            return True

        # delete_objects accepts max 1000 per call
        for i in range(0, len(keys_to_delete), 1000):
            batch = [{"Key": k} for k in keys_to_delete[i:i + 1000]]
            s3.delete_objects(Bucket=bucket, Delete={"Objects": batch, "Quiet": True})

        log.info("Deleted %d object(s) from s3://%s/%s",
                 len(keys_to_delete), bucket, folder_path)
        return True
    except (NoCredentialsError, ClientError) as e:
        log.error("S3 delete failed: %s", e)
        return False


def delete_local_folder(folder_path: str,
                        recursive: bool = False,
                        dry_run: bool = False) -> bool:
    """
    Delete a local folder.
    recursive=False: only if empty.
    recursive=True : folder and all contents.
    """
    try:
        path = Path(folder_path).expanduser().resolve()
        if not path.exists():
            log.info("Local folder does not exist: %s", path)
            return True
        if not path.is_dir():
            log.error("Not a folder: %s", path)
            return False

        contents = list(path.iterdir())
        if contents and not recursive:
            log.error("Folder %s is not empty (%d item(s)). Use --recursive.",
                      path, len(contents))
            return False

        if dry_run:
            log.info("[DRY-RUN] Would delete local folder: %s (%d item(s))",
                     path, len(contents))
            return True

        if recursive:
            shutil.rmtree(path)
        else:
            path.rmdir()
        log.info("Deleted local folder: %s", path)
        return True
    except PermissionError:
        log.error("Permission denied deleting: %s", folder_path)
        return False
    except OSError as e:
        log.error("OS error deleting %s -> %s", folder_path, e)
        return False


# ============================================================
# LIST
# ============================================================
def list_s3_folder(bucket: str, folder_path: str,
                   config_path: str = "config.ini") -> list:
    """List immediate children (files + sub-folders) of an S3 prefix."""
    folder_path = _normalize_s3_prefix(folder_path)
    items = []
    try:
        s3 = get_s3_client(config_path)
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=folder_path, Delimiter="/"):
            for cp in page.get("CommonPrefixes", []) or []:
                items.append({"type": "folder", "name": cp["Prefix"], "size": None})
            for obj in page.get("Contents", []) or []:
                if obj["Key"] == folder_path:
                    continue
                items.append({
                    "type": "file",
                    "name": obj["Key"],
                    "size": obj["Size"],
                    "modified": obj["LastModified"],
                })
        return items
    except (NoCredentialsError, ClientError) as e:
        log.error("S3 list failed: %s", e)
        return []


def list_local_folder(folder_path: str) -> list:
    """List immediate children of a local folder."""
    items = []
    try:
        path = Path(folder_path).expanduser().resolve()
        if not path.is_dir():
            log.error("Not a folder: %s", path)
            return []
        for child in sorted(path.iterdir()):
            stat = child.stat()
            items.append({
                "type": "folder" if child.is_dir() else "file",
                "name": str(child),
                "size": stat.st_size if child.is_file() else None,
                "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
            })
        return items
    except OSError as e:
        log.error("OS error listing %s -> %s", folder_path, e)
        return []


# ============================================================
# INFO  (size, count, last-modified)
# ============================================================
def info_s3_folder(bucket: str, folder_path: str,
                   config_path: str = "config.ini") -> dict:
    """Total size, object count, most recent modification under an S3 prefix."""
    folder_path = _normalize_s3_prefix(folder_path)
    total_bytes, count, last_modified = 0, 0, None
    try:
        s3 = get_s3_client(config_path)
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=folder_path):
            for obj in page.get("Contents", []):
                if obj["Key"] == folder_path:
                    continue
                total_bytes += obj["Size"]
                count += 1
                if last_modified is None or obj["LastModified"] > last_modified:
                    last_modified = obj["LastModified"]
        return {
            "path": f"s3://{bucket}/{folder_path}",
            "files": count,
            "size_bytes": total_bytes,
            "size_human": _human_size(total_bytes),
            "last_modified": last_modified,
        }
    except (NoCredentialsError, ClientError) as e:
        log.error("S3 info failed: %s", e)
        return {}


def info_local_folder(folder_path: str) -> dict:
    """Total size, file count, last modification of a local folder (recursive)."""
    total_bytes, count, last_modified = 0, 0, None
    try:
        path = Path(folder_path).expanduser().resolve()
        if not path.is_dir():
            log.error("Not a folder: %s", path)
            return {}
        for f in path.rglob("*"):
            if f.is_file():
                stat = f.stat()
                total_bytes += stat.st_size
                count += 1
                mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
                if last_modified is None or mtime > last_modified:
                    last_modified = mtime
        return {
            "path": str(path),
            "files": count,
            "size_bytes": total_bytes,
            "size_human": _human_size(total_bytes),
            "last_modified": last_modified,
        }
    except OSError as e:
        log.error("OS error inspecting %s -> %s", folder_path, e)
        return {}


# ============================================================
# COPY  (within same target type)
# ============================================================
def copy_s3_folder(bucket: str, src_path: str, dest_path: str,
                   config_path: str = "config.ini",
                   dry_run: bool = False) -> bool:
    """Copy all objects under src prefix to dest prefix in same bucket."""
    src_path = _normalize_s3_prefix(src_path)
    dest_path = _normalize_s3_prefix(dest_path)
    try:
        s3 = get_s3_client(config_path)
        copied = 0
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=src_path):
            for obj in page.get("Contents", []):
                src_key = obj["Key"]
                dest_key = dest_path + src_key[len(src_path):]
                if dry_run:
                    log.info("[DRY-RUN] Would copy s3://%s/%s -> s3://%s/%s",
                             bucket, src_key, bucket, dest_key)
                else:
                    s3.copy_object(
                        Bucket=bucket, Key=dest_key,
                        CopySource={"Bucket": bucket, "Key": src_key},
                    )
                copied += 1
        if copied == 0:
            log.warning("Nothing to copy from s3://%s/%s", bucket, src_path)
            return True
        log.info("%s %d object(s) from s3://%s/%s to s3://%s/%s",
                 "Would copy" if dry_run else "Copied",
                 copied, bucket, src_path, bucket, dest_path)
        return True
    except (NoCredentialsError, ClientError) as e:
        log.error("S3 copy failed: %s", e)
        return False


def copy_local_folder(src_path: str, dest_path: str,
                      dry_run: bool = False) -> bool:
    """Recursively copy a local folder."""
    try:
        src = Path(src_path).expanduser().resolve()
        dest = Path(dest_path).expanduser().resolve()
        if not src.is_dir():
            log.error("Source is not a folder: %s", src)
            return False
        if dry_run:
            log.info("[DRY-RUN] Would copy %s -> %s", src, dest)
            return True
        shutil.copytree(src, dest, dirs_exist_ok=True)
        log.info("Copied %s -> %s", src, dest)
        return True
    except OSError as e:
        log.error("Local copy failed: %s", e)
        return False


# ============================================================
# MOVE  (copy + delete source)
# ============================================================
def move_s3_folder(bucket: str, src_path: str, dest_path: str,
                   config_path: str = "config.ini",
                   dry_run: bool = False) -> bool:
    """Move (rename) an S3 prefix."""
    if copy_s3_folder(bucket, src_path, dest_path, config_path, dry_run):
        return delete_s3_folder(bucket, src_path, config_path,
                                recursive=True, dry_run=dry_run)
    return False


def move_local_folder(src_path: str, dest_path: str,
                      dry_run: bool = False) -> bool:
    """Move/rename a local folder."""
    try:
        src = Path(src_path).expanduser().resolve()
        dest = Path(dest_path).expanduser().resolve()
        if not src.is_dir():
            log.error("Source is not a folder: %s", src)
            return False
        if dry_run:
            log.info("[DRY-RUN] Would move %s -> %s", src, dest)
            return True
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        log.info("Moved %s -> %s", src, dest)
        return True
    except OSError as e:
        log.error("Local move failed: %s", e)
        return False


# ============================================================
# SYNC  (mirror local folder tree -> S3 folder markers only)
# ============================================================
def sync_local_tree_to_s3(local_root: str, bucket: str,
                          s3_prefix: str = "",
                          config_path: str = "config.ini",
                          dry_run: bool = False) -> bool:
    """Walk a local folder tree; create matching folder markers in S3 (no files)."""
    try:
        root = Path(local_root).expanduser().resolve()
        if not root.is_dir():
            log.error("Not a folder: %s", root)
            return False

        s3_prefix = _normalize_s3_prefix(s3_prefix) if s3_prefix else ""
        created = 0
        for dirpath, _, _ in os.walk(root):
            rel = Path(dirpath).relative_to(root).as_posix()
            key = s3_prefix if rel == "." else f"{s3_prefix}{rel}/"
            if not key:
                continue
            if create_s3_folder(bucket, key, config_path, dry_run=dry_run):
                created += 1

        log.info("%s %d folder(s) to s3://%s/%s",
                 "Would sync" if dry_run else "Synced",
                 created, bucket, s3_prefix)
        return True
    except Exception as e:
        log.error("Sync failed: %s", e)
        return False


# ============================================================
# Helpers
# ============================================================
def read_paths_from_file(path_file: str) -> list:
    """One folder path per line; '#' comments and blank lines ignored."""
    with open(path_file, "r", encoding="utf-8") as f:
        return [line.strip() for line in f
                if line.strip() and not line.strip().startswith("#")]


def _resolve_local_path(raw_path: str, local_root: str) -> str:
    """Combine local_root with raw_path unless raw_path is already absolute."""
    return raw_path if os.path.isabs(raw_path) else os.path.join(local_root, raw_path)


def _resolve_bucket(args) -> str:
    """Pick bucket from --bucket flag, else default_bucket in config."""
    if args.bucket:
        return args.bucket
    try:
        b = load_s3_config(args.config).get("default_bucket")
    except FileNotFoundError as e:
        log.error(str(e))
        sys.exit(1)
    if not b:
        log.error("No --bucket provided and no default_bucket in config.ini")
        sys.exit(1)
    return b


def _confirm(prompt: str) -> bool:
    """Interactive y/N confirmation."""
    try:
        ans = input(f"{prompt} [y/N]: ").strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


# ============================================================
# CLI
# ============================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="Manage folders in S3 and on the local hard drive.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--target", choices=["s3", "local", "both"], required=True)
        grp = sp.add_mutually_exclusive_group(required=True)
        grp.add_argument("--path", help="Single folder path")
        grp.add_argument("--path-file", help="Text file with one path per line")
        sp.add_argument("--bucket", help="S3 bucket (else default_bucket from config)")
        sp.add_argument("--local-root", default=".",
                        help="Root for relative local paths (default: cwd)")
        sp.add_argument("--config", default="config.ini")
        sp.add_argument("--dry-run", action="store_true",
                        help="Log actions without changing anything")

    sp = sub.add_parser("create", help="Create folder(s)")
    add_common(sp)

    sp = sub.add_parser("exists", help="Check if folder(s) exist")
    add_common(sp)

    sp = sub.add_parser("delete", help="Delete folder(s)")
    add_common(sp)
    sp.add_argument("--recursive", action="store_true",
                    help="Delete contents too (otherwise folder must be empty)")
    sp.add_argument("--yes", action="store_true",
                    help="Skip the y/N confirmation prompt")

    sp = sub.add_parser("list", help="List immediate folder contents")
    add_common(sp)

    sp = sub.add_parser("info", help="Show folder size + file count")
    add_common(sp)

    sp = sub.add_parser("copy", help="Copy a folder")
    add_common(sp)
    sp.add_argument("--dest", required=True, help="Destination path")

    sp = sub.add_parser("move", help="Move/rename a folder")
    add_common(sp)
    sp.add_argument("--dest", required=True, help="Destination path")

    sp = sub.add_parser("sync",
                        help="Mirror local folder tree to S3 (folders only, no files)")
    sp.add_argument("--path", required=True, help="Local root to walk")
    sp.add_argument("--bucket", help="S3 bucket (else default_bucket from config)")
    sp.add_argument("--s3-prefix", default="", help="Destination prefix in S3")
    sp.add_argument("--config", default="config.ini")
    sp.add_argument("--dry-run", action="store_true")

    return p


def _gather_paths(args) -> list:
    return read_paths_from_file(args.path_file) if getattr(args, "path_file", None) else [args.path]


def cmd_create(args):
    paths = _gather_paths(args)
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None
    failures = 0
    for raw in paths:
        log.info("Processing: %s", raw)
        if args.target in ("s3", "both"):
            if not create_s3_folder(bucket, raw, args.config, args.dry_run):
                failures += 1
        if args.target in ("local", "both"):
            local = _resolve_local_path(raw, args.local_root)
            if not create_local_folder(local, args.dry_run):
                failures += 1
    return failures


def cmd_exists(args):
    paths = _gather_paths(args)
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None
    for raw in paths:
        if args.target in ("s3", "both"):
            ok = s3_folder_exists(bucket, raw, args.config)
            log.info("S3    %-40s -> %s", raw, "EXISTS" if ok else "MISSING")
        if args.target in ("local", "both"):
            local = _resolve_local_path(raw, args.local_root)
            ok = local_folder_exists(local)
            log.info("LOCAL %-40s -> %s", local, "EXISTS" if ok else "MISSING")
    return 0


def cmd_delete(args):
    paths = _gather_paths(args)
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None

    if not args.yes and not args.dry_run:
        log.warning("About to delete %d folder(s) from %s%s",
                    len(paths), args.target,
                    " (recursive)" if args.recursive else "")
        if not _confirm("Continue?"):
            log.info("Aborted.")
            return 0

    failures = 0
    for raw in paths:
        if args.target in ("s3", "both"):
            if not delete_s3_folder(bucket, raw, args.config,
                                    args.recursive, args.dry_run):
                failures += 1
        if args.target in ("local", "both"):
            local = _resolve_local_path(raw, args.local_root)
            if not delete_local_folder(local, args.recursive, args.dry_run):
                failures += 1
    return failures


def cmd_list(args):
    paths = _gather_paths(args)
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None
    for raw in paths:
        if args.target in ("s3", "both"):
            log.info("Contents of s3://%s/%s", bucket, raw)
            for item in list_s3_folder(bucket, raw, args.config):
                size = _human_size(item["size"]) if item["size"] is not None else "-"
                log.info("  [%s] %-50s %s", item["type"][0].upper(), item["name"], size)
        if args.target in ("local", "both"):
            local = _resolve_local_path(raw, args.local_root)
            log.info("Contents of %s", local)
            for item in list_local_folder(local):
                size = _human_size(item["size"]) if item["size"] is not None else "-"
                log.info("  [%s] %-50s %s", item["type"][0].upper(), item["name"], size)
    return 0


def cmd_info(args):
    paths = _gather_paths(args)
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None
    for raw in paths:
        if args.target in ("s3", "both"):
            i = info_s3_folder(bucket, raw, args.config)
            if i:
                log.info("S3    %s | files=%d | size=%s | last_modified=%s",
                         i["path"], i["files"], i["size_human"], i["last_modified"])
        if args.target in ("local", "both"):
            local = _resolve_local_path(raw, args.local_root)
            i = info_local_folder(local)
            if i:
                log.info("LOCAL %s | files=%d | size=%s | last_modified=%s",
                         i["path"], i["files"], i["size_human"], i["last_modified"])
    return 0


def cmd_copy(args):
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None
    failures = 0
    if args.target in ("s3", "both"):
        if not copy_s3_folder(bucket, args.path, args.dest, args.config, args.dry_run):
            failures += 1
    if args.target in ("local", "both"):
        src = _resolve_local_path(args.path, args.local_root)
        dst = _resolve_local_path(args.dest, args.local_root)
        if not copy_local_folder(src, dst, args.dry_run):
            failures += 1
    return failures


def cmd_move(args):
    bucket = _resolve_bucket(args) if args.target in ("s3", "both") else None
    failures = 0
    if args.target in ("s3", "both"):
        if not move_s3_folder(bucket, args.path, args.dest, args.config, args.dry_run):
            failures += 1
    if args.target in ("local", "both"):
        src = _resolve_local_path(args.path, args.local_root)
        dst = _resolve_local_path(args.dest, args.local_root)
        if not move_local_folder(src, dst, args.dry_run):
            failures += 1
    return failures


def cmd_sync(args):
    bucket = _resolve_bucket(args)
    return 0 if sync_local_tree_to_s3(
        args.path, bucket, args.s3_prefix, args.config, args.dry_run
    ) else 1


COMMANDS = {
    "create": cmd_create, "exists": cmd_exists, "delete": cmd_delete,
    "list":   cmd_list,   "info":   cmd_info,   "copy":   cmd_copy,
    "move":   cmd_move,   "sync":   cmd_sync,
}


def main():
    args = build_parser().parse_args()
    failures = COMMANDS[args.command](args)
    if failures:
        log.warning("Completed with %d failure(s).", failures)
        sys.exit(2)


if __name__ == "__main__":
    main()
