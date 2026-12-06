"""llm_catalogue: model names, pricing, and free-tier metadata for OpenAI,
Anthropic, Google Gemini, and any other provider the registry grows.

    from llm_catalogue import Catalog

    catalog = Catalog()
    catalog.get_free_models("google")

The data format and loader are built to accept registries written by newer
releases than the one you have installed -- unknown vendors, statuses and
fields are preserved rather than rejected. See :mod:`llm_catalogue.models`
and :mod:`llm_catalogue.catalogue` for the specifics.

**Logging.** Everything this package would otherwise do silently -- which
registry it loaded, a refresh that failed and left your data in place, a
model entry it had to skip -- is reported on the ``llm_catalogue`` logger.
As a library it configures nothing and attaches a
:class:`logging.NullHandler`, so those records go nowhere until your
application sets logging up::

    import logging

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("llm_catalogue").setLevel(logging.DEBUG)  # loading details

``INFO`` carries successful refreshes, ``WARNING`` the degraded cases that
return quietly (a failed refresh, skipped entries, an unwritable cache), and
``DEBUG`` the load-path detail you want when a Catalog holds data you didn't
expect.
"""
import logging

from ._version import __version__
from .catalogue import SCHEMA_VERSION, Catalog, IncompatibleRegistryError, RegistryData, parse_registry
from .models import AIModel, FreeTierPolicy, ModelStatus, TieredPricing, TokenPricing, Vendor

# A library must not configure logging for the application that imports it;
# the NullHandler keeps "no handlers could be found" off stderr while leaving
# every record available to whatever the application does configure.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "Catalog",
    "AIModel",
    "TokenPricing",
    "TieredPricing",
    "FreeTierPolicy",
    "ModelStatus",
    "Vendor",
    "RegistryData",
    "parse_registry",
    "IncompatibleRegistryError",
    "SCHEMA_VERSION",
    "__version__",
]
