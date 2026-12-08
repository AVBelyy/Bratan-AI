class AppError(Exception):
    """An error with a message safe to show in the app."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status
