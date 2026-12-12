"""Configuration package for StudentWell AI."""

from config.department_mapping import (
    APPROVED_ROUTING_DEPARTMENTS,
    DEPARTMENT_SUPPORT_MAPPING,
    DepartmentResource,
)
from config.thresholds import DEFAULT_THRESHOLDS, DetectionThresholds

__all__ = [
    "APPROVED_ROUTING_DEPARTMENTS",
    "DEPARTMENT_SUPPORT_MAPPING",
    "DepartmentResource",
    "DEFAULT_THRESHOLDS",
    "DetectionThresholds",
]
