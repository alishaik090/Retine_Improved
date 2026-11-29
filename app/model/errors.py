"""Model-related public exceptions that are safe to import without PyTorch."""


class ModelLoadError(RuntimeError):
    """Raised when a configured model cannot be loaded safely."""
