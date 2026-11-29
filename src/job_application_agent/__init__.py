"""job-application-agent: a LangGraph agent that drafts tailored job
application notes using only verified profile facts.
"""

from .graph import run_agent
from .profile import load_profile

__version__ = "0.1.0"
__all__ = ["run_agent", "load_profile", "__version__"]
