# __init__.py
# Submodules load on first use: they need tkinter, which some Pythons (e.g. 3D Slicer's)
# do not have. `from cardpy.GUI_Tools import IntERACT` and `cardpy.GUI_Tools.IntERACT` still work.
def __getattr__(name):
    if name in ('IntERACT', 'IntERCOMS_Spline'):
        import importlib
        return importlib.import_module('cardpy.GUI_Tools.' + name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")