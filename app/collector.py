"""Deprecated standalone collector entry point.

Scheduled collection is orchestrated by the public-site crawler workflow.
This module intentionally does not import or call Sportradar or API-Football.
"""


def main():
    print(
        "Standalone collector is disabled. Use the registered public-source "
        "crawler workflow; excluded providers are never called."
    )


if __name__ == "__main__":
    main()
