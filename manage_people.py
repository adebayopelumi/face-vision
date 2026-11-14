"""Manage known people and captured unknown faces from the terminal.

    python manage_people.py list                         # people + pending unknown groups
    python manage_people.py rename Person_1 Pelumi       # no retraining needed
    python manage_people.py delete Person_2              # then retrain
    python manage_people.py merge Person_3 Pelumi        # same person enrolled twice; then retrain
    python manage_people.py enroll <group id> [name]     # turn an unknown group into a person
    python manage_people.py discard <group id>           # delete an unknown group
    python manage_people.py retrain [--epochs 30]
"""
from __future__ import annotations

import argparse
import json
import sys

import config
from vision.enrollment import UnknownFaceManager
from vision.people import delete_person, list_people, merge_people, rename_person
from vision.training import NotEnoughData, train_recognizer


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p = sub.add_parser("rename")
    p.add_argument("old")
    p.add_argument("new")
    p = sub.add_parser("delete")
    p.add_argument("name")
    p = sub.add_parser("merge")
    p.add_argument("source")
    p.add_argument("into")
    p = sub.add_parser("enroll")
    p.add_argument("group")
    p.add_argument("name", nargs="?")
    p = sub.add_parser("discard")
    p.add_argument("group")
    p = sub.add_parser("retrain")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    try:
        if args.cmd == "list":
            people = list_people()
            print("Known people:" if people else "No known people yet.")
            for person in people:
                print(f"  {person['name']:24s} {person['images']} face photos")
            summary = config.FACE_RECOGNIZER_PATH.with_suffix(".json")
            if summary.exists():
                for a, b, sim in json.loads(summary.read_text()).get("possible_duplicates", []):
                    print(f"  ! {a} and {b} may be the same person (similarity {sim:.2f}): merge {b} {a}")
            groups = UnknownFaceManager().list_groups()
            print("Pending unknown faces:" if groups else "No pending unknown faces.")
            for g in groups:
                note = "" if g["auto_enroll"] else "  (enrol by hand)"
                print(f"  {g['id']:28s} {g['images']}/{g['needed']} photos, last seen {g['last_seen']}{note}")
        elif args.cmd == "rename":
            patched = rename_person(args.old, args.new)
            print(f"Renamed {args.old} -> {args.new}" + (" (model updated too)" if patched else ""))
        elif args.cmd == "delete":
            delete_person(args.name)
            print(f"Deleted {args.name}. Run: python manage_people.py retrain")
        elif args.cmd == "merge":
            moved = merge_people(args.source, args.into)
            print(f"Moved {moved} photos from {args.source} into {args.into}. Run: python manage_people.py retrain")
        elif args.cmd == "enroll":
            name = UnknownFaceManager().enroll_group(args.group, args.name)
            print(f"Enrolled as {name}. Run: python manage_people.py retrain")
        elif args.cmd == "discard":
            UnknownFaceManager().delete_group(args.group)
            print(f"Deleted {args.group}")
        elif args.cmd == "retrain":
            train_recognizer(epochs=args.epochs, warm_start=not args.fresh)
    except (KeyError, ValueError, NotEnoughData) as exc:
        print(exc.args[0] if exc.args else exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
