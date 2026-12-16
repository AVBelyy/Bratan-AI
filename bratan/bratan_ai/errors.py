class AppError(Exception):
    """An error with a message safe to show in the app.

    code names the kind of error for a client that acts on it, such as spending_cap; Home
    Assistant's own error codes pass through the same way."""

    def __init__(self, message: str, status: int = 400, *, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code

    @property
    def details(self) -> dict:
        """What a client can act on besides the message."""
        return {"code": self.code} if self.code else {}

    def payload(self) -> dict:
        return {"error": str(self), **self.details}
