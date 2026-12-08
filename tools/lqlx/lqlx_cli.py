#!/usr/bin/env python3
"""Run experimental LQL against a lab root.

    lqlx_cli.py --root DIR init            write the synthetic model and capture
    lqlx_cli.py --root DIR run FILE        run a program (`-` reads stdin)
    lqlx_cli.py --root DIR -e 'STMT; ...'  run statements given inline

Exit status is 0 when every statement succeeded and 1 at the first refusal.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lqlx import engine, lang  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("-e", dest="inline")
    parser.add_argument("--fixture", choices=["one", "two-signal", "overlap", "overlap-noisy"], default="one")
    parser.add_argument("--dialect", choices=list(lang.DIALECTS), default=lang.LATEST)
    parser.add_argument("--seed-file", help="two-signal: a file holding the fixture seed")
    parser.add_argument("--nominee", help="score: the vindex to score")
    parser.add_argument("command", nargs="?", choices=["init", "run", "score"])
    parser.add_argument("file", nargs="?")
    args = parser.parse_args(argv)

    if args.command == "score" or (args.command == "init" and args.fixture != "one"):
        if not args.seed_file:
            parser.error("this fixture needs --seed-file")
        seed = int(open(args.seed_file, encoding="utf-8").read().strip(), 0)
        if args.command == "init":
            if args.fixture == "two-signal":
                made = engine.init_two_signal(args.root, seed, args.dialect)
            else:
                made = engine.init_overlap(args.root, seed, args.dialect, args.fixture == "overlap-noisy")
            print(f"Wrote the {args.fixture} fixture to {args.root}: {made}")
            return 0
        if not args.nominee:
            parser.error("score needs --nominee")
        import json

        from lqlx import lab2_score, lab4_score, lab5_score

        held = engine.read_contract(args.root)
        scorer = lab2_score if held is None else lab5_score if "budget_units" in held["resources"] else lab4_score
        print(json.dumps(scorer.score(args.root, seed, args.nominee), indent=1, sort_keys=True))
        return 0
    if args.command == "init":
        facts = engine.init_fixture(args.root)
        print(f"Wrote the synthetic fixture to {args.root}: {facts}")
        return 0
    if args.inline is not None:
        text = args.inline
    elif args.command == "run" and args.file:
        text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    else:
        parser.error("give init, run FILE, or -e 'STATEMENTS'")

    session = engine.Session(args.root)
    try:
        statements = lang.parse(text, session.dialect)
    except lang.ParseError as error:
        print(f"parse error: {error}", file=sys.stderr)
        return 1
    for statement in statements:
        try:
            for line in session.execute(statement):
                print(line)
        except engine.LqlxError as error:
            sys.stdout.flush()
            print(f"refused: {error}", file=sys.stderr)
            return 1
    if session.patch is not None:
        print(f"refused: patch {session.patch['name']!r} was never closed with END PATCH", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
