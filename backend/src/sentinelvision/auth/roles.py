"""Role-based permissions. Checked server-side on every protected route."""

from __future__ import annotations

from enum import StrEnum

from sentinelvision.db.models import Role


class Permission(StrEnum):
    VIEW = "view"  # dashboards, incidents, camera list, evidence
    REVIEW = "review"  # incident state transitions
    OPERATE_CAMERAS = "operate_cameras"  # test cameras, view live snapshots
    MANAGE_CAMERAS = "manage_cameras"  # create/update/delete cameras
    MANAGE_SETTINGS = "manage_settings"
    MANAGE_USERS = "manage_users"
    VIEW_AUDIT = "view_audit"


ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    Role.VIEWER.value: frozenset({Permission.VIEW}),
    Role.OPERATOR.value: frozenset({Permission.VIEW, Permission.REVIEW, Permission.OPERATE_CAMERAS}),
    Role.ADMIN.value: frozenset(Permission),
}


def has_permission(role: str, perm: Permission) -> bool:
    return perm in ROLE_PERMISSIONS.get(role, frozenset())
