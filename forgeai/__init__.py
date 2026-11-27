"""ForgeAI - the agent that builds agents."""
import warnings

# PyMuPDF prints a deprecation notice for its legacy alias on import in some versions.
warnings.filterwarnings("ignore", message=".*fitz.*deprecated.*", category=FutureWarning)

__version__ = "1.0.0"
