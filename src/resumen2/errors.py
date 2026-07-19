class Resumen2Error(RuntimeError):
    """Error esperado y presentable al usuario."""


class ConfigurationError(Resumen2Error):
    """La configuracion es invalida o incompleta."""


class ExternalToolError(Resumen2Error):
    """Una herramienta externa termino con error."""


class ApiError(Resumen2Error):
    """Un proveedor remoto devolvio un error."""
