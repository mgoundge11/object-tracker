"""Command-line entry point for the object-tracker package."""

from object_tracker import __version__


def main() -> None:
    """Print basic package status."""
    print(f"object-tracker v{__version__} is installed and ready.")


if __name__ == "__main__":
    main()
