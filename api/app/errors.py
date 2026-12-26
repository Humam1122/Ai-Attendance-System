class AppError(Exception):
    """Base class for errors that can be shown safely through the API."""

    status_code = 400


class ValidationError(AppError):
    status_code = 400


class NotFoundError(AppError):
    status_code = 404


class PermissionDenied(AppError):
    status_code = 403


class InvalidCredentials(AppError):
    status_code = 401


class DatabaseError(AppError):
    status_code = 502
