"""Exceptions shared by the shell and the command emulators."""


class CommandError(Exception):
    """Raised by a command to print ``message`` and exit with a non-zero ``code``."""

    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


class InputCancelled(Exception):
    """The person abandoned input a command was waiting for: Ctrl-C at a continuation prompt, or an exam clock that ran out.

    Whatever raised it mid-command is undone, so a command abandoned this way has no effect.
    """
