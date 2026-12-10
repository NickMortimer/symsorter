"""
SymSorter - A CLIP-based image classification and similarity tool

SymSorter provides intelligent image sorting and classification using CLIP embeddings
for semantic similarity analysis. Perfect for research workflows involving large
image collections.
"""

__version__ = "0.1.0"
__author__ = "Nick Mortimer"
__email__ = "nick.mortimer@csiro.au"

__all__ = ["ImageBrowser", "load_existing_embeddings"]


def __getattr__(name):
    # Lazy: ``import symsorter.review_app`` must not load torch or ImageBrowser.
    # ``from symsorter import ImageBrowser`` still resolves here.
    if name == "ImageBrowser":
        from .image_browser import ImageBrowser

        globals()["ImageBrowser"] = ImageBrowser
        return ImageBrowser
    if name == "load_existing_embeddings":
        from .clip_encode import load_existing_embeddings

        globals()["load_existing_embeddings"] = load_existing_embeddings
        return load_existing_embeddings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
