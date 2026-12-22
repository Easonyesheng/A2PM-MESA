"""Point matcher exports with optional model imports loaded on demand."""
from importlib import import_module as _import_module

__all__ = ['ASpanFormer']


def __getattr__(name):
    if name == 'ASpanFormer':
        model = _import_module(
            '.ASpanFormer.src.ASpanFormer.aspanformer', __name__
        ).ASpanFormer
        globals()[name] = model
        return model
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
