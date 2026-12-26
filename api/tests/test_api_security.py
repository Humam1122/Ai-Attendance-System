import inspect

import pytest
from fastapi import HTTPException

from app.main import app, require_role


def test_role_dependency_allows_matching_role_and_rejects_other_role():
    dependency = require_role("teacher")
    teacher = {"id": "t1", "role": "teacher"}
    student = {"id": "s1", "role": "student"}
    assert dependency(user=teacher) is teacher
    with pytest.raises(HTTPException) as error:
        dependency(user=student)
    assert error.value.status_code == 403


def test_every_protected_api_route_has_a_user_dependency():
    public_paths = {"/api/health", "/api/auth/register", "/api/auth/login"}
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path in public_paths:
            continue
        assert "user" in inspect.signature(route.endpoint).parameters, path
