#!/usr/bin/env python3
"""Set fields in a metrics.json: edit_metrics.py <file> key=<json value> ...

Values are parsed as JSON (so NaN, -1e9, "npa" with quotes, etc.).
"""

import json
import sys


def main() -> None:
    path = sys.argv[1]
    with open(path) as f:
        data = json.load(f)
    for item in sys.argv[2:]:
        key, value = item.split("=", 1)
        data[key] = json.loads(value)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
