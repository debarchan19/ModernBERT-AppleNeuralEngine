#!/usr/bin/env python3
"""
Convenience wrapper for converting ModernBERT to CoreML embeddings.

This delegates to ``convert.py`` while forcing the ``--embeddings`` flag so it
shares the exact same implementation and configuration surface.
"""

import sys

import convert


def main():
    argv = ["--embeddings", *sys.argv[1:]]
    convert.main(argv)


if __name__ == "__main__":
    main()
