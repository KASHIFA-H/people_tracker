import importlib
import os

def resource_filename(package_or_module, resource_name):
    """Return filesystem path to resource inside package.

    This is a minimal shim to satisfy packages expecting pkg_resources.resource_filename.
    """
    try:
        module = importlib.import_module(package_or_module)
    except Exception:
        # If package_or_module is a distribution name, try first component
        module = importlib.import_module(package_or_module.split(".")[0])
    pkg_dir = os.path.dirname(getattr(module, "__file__", ""))
    return os.path.join(pkg_dir, resource_name)

# Minimal compatibility aliases
get_provider = lambda pkg: pkg
require = lambda *args, **kwargs: None
