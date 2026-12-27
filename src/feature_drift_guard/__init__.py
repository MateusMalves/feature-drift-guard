"""Feature drift guard: reference profiles + a policy gate for new data."""

from .drift import check_drift
from .models import DatasetProfile, DriftReport, Finding, Severity
from .policy import Policy, load_policy
from .profile import ProfileConfig, build_profile

__version__ = "0.1.0"
__all__ = [
    "DatasetProfile",
    "DriftReport",
    "Finding",
    "Policy",
    "ProfileConfig",
    "Severity",
    "__version__",
    "build_profile",
    "check_drift",
    "load_policy",
]
