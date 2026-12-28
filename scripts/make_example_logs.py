"""Write artificial simulator logs, so that the other scripts can be tried out.

Example:
    python scripts/make_example_logs.py --output example
"""

import argparse
from pathlib import Path

from driving_events.example_data import write_example_logs


def main() -> None:
    """Read the command line and write the logs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="folder to create")
    arguments = parser.parse_args()

    write_example_logs(arguments.output)
    print(f"Wrote artificial logs to {arguments.output}")


if __name__ == "__main__":
    main()
