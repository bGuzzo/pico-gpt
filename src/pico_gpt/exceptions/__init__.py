class PicoGptError(Exception):
    pass


class ConfigurationError(PicoGptError):
    pass


class DataError(PicoGptError):
    pass


class CheckpointError(PicoGptError):
    pass


class ChatError(PicoGptError):
    pass
