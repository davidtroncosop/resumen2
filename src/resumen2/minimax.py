from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

from .config import Settings
from .errors import ApiError, ConfigurationError

TOKEN_PLAN_REMAINS_URL = "https://www.minimax.io/v1/token_plan/remains"
ACTIVE_QUOTA_STATUS = 1


def _integer(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True, slots=True)
class MiniMaxModelQuota:
    name: str
    interval_status: int
    weekly_status: int
    interval_total: int
    interval_used: int
    interval_remaining_percent: int
    weekly_remaining_percent: int

    @property
    def included(self) -> bool:
        return (
            self.interval_status == ACTIVE_QUOTA_STATUS
            and self.weekly_status == ACTIVE_QUOTA_STATUS
        )


@dataclass(frozen=True, slots=True)
class MiniMaxPlanStatus:
    models: tuple[MiniMaxModelQuota, ...]

    def model(self, name: str) -> MiniMaxModelQuota | None:
        normalized = name.strip().lower()
        return next((item for item in self.models if item.name.lower() == normalized), None)

    @property
    def video_included(self) -> bool:
        video = self.model("video")
        return bool(video and video.included)


def _model_quota(item: dict[str, Any]) -> MiniMaxModelQuota:
    return MiniMaxModelQuota(
        name=str(item.get("model_name") or "unknown"),
        interval_status=_integer(item.get("current_interval_status"), -1),
        weekly_status=_integer(item.get("current_weekly_status"), -1),
        interval_total=_integer(item.get("current_interval_total_count")),
        interval_used=_integer(item.get("current_interval_usage_count")),
        interval_remaining_percent=_integer(
            item.get("current_interval_remaining_percent")
        ),
        weekly_remaining_percent=_integer(item.get("current_weekly_remaining_percent")),
    )


def fetch_token_plan_status(
    settings: Settings,
    *,
    session: requests.Session | None = None,
) -> MiniMaxPlanStatus:
    """Read Token Plan quota without creating media or consuming generation credits."""
    if not settings.minimax_api_key:
        raise ConfigurationError("Falta MINIMAX_API_KEY")

    client = session or requests.Session()
    try:
        response = client.get(
            TOKEN_PLAN_REMAINS_URL,
            headers={
                "Authorization": f"Bearer {settings.minimax_api_key}",
                "Content-Type": "application/json",
            },
            timeout=settings.minimax_timeout_seconds,
        )
    except requests.RequestException as error:
        raise ApiError(f"No se pudo consultar la cuota de MiniMax: {error}") from error
    finally:
        if session is None:
            client.close()

    if response.status_code != 200:
        raise ApiError(f"MiniMax devolvio HTTP {response.status_code} al consultar la cuota")
    try:
        payload = response.json()
    except ValueError as error:
        raise ApiError("MiniMax devolvio una respuesta de cuota invalida") from error
    if not isinstance(payload, dict):
        raise ApiError("MiniMax devolvio una respuesta de cuota inesperada")

    base_response = payload.get("base_resp")
    if isinstance(base_response, dict) and _integer(base_response.get("status_code")) != 0:
        message = str(base_response.get("status_msg") or "error desconocido")
        raise ApiError(f"MiniMax rechazo la consulta de cuota: {message}")

    raw_models = payload.get("model_remains")
    if not isinstance(raw_models, list):
        raise ApiError("MiniMax no informo cuotas por modelo")
    models = tuple(_model_quota(item) for item in raw_models if isinstance(item, dict))
    if not models:
        raise ApiError("MiniMax no devolvio modelos en la consulta de cuota")
    return MiniMaxPlanStatus(models=models)
