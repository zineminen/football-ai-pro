from dataclasses import dataclass

@dataclass
class ProviderStatus:
    name: str
    configured: bool
    note: str

class ProviderNotConfigured(RuntimeError):
    pass
