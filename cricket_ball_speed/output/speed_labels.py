"""One wording for what a reported speed refers to, shared by all outputs."""

from typing import Optional

DETECTED_RELEASE = "DETECTED_RELEASE"
EARLY_FLIGHT = "EARLY_FLIGHT_AT_FIRST_USED_OBSERVATION"


def speed_label(speed_reference: Optional[str], release_detected: bool) -> str:
    if speed_reference == DETECTED_RELEASE and release_detected:
        return "Release speed"
    if speed_reference == EARLY_FLIGHT:
        return "Early-flight speed (first used observation)"
    return "Ball speed"
