"""Cliente extendido para Responses API con control de salida, límites y evaluación."""

from __future__ import annotations
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)


@dataclass(frozen=True)
class GenerationConfig:
    """Configuración de ejecución y control para llamadas al modelo.

    Attributes:
        model: Nombre del modelo de OpenAI a utilizar.
        temperature: Temperatura de muestreo para la generación o None si no se especifica.
        max_output_tokens: Número máximo de tokens permitidos en la salida.
        max_retries: Número máximo de reintentos ante fallos recuperables.
        base_backoff_seconds: Tiempo base en segundos para el cálculo de retroceso exponencial.
        min_interval_seconds: Intervalo mínimo en segundos entre peticiones consecutivas.
        store: Indica si se debe almacenar la interacción en el servicio de OpenAI.
    """

    model: str = "gpt-6-luna"
    temperature: float | None = None
    max_output_tokens: int = 600
    max_retries: int = 4
    base_backoff_seconds: float = 1.0
    min_interval_seconds: float = 0.5
    store: bool = True


class RateLimiter:
    """Limitador simple de cadencia entre peticiones en un mismo proceso."""

    def __init__(self, min_interval_seconds: float) -> None:
        """Inicializa el limitador de velocidad.

        Args:
            min_interval_seconds: Tiempo mínimo requerido en segundos entre solicitudes.
        """
        self._min_interval = max(0.0, min_interval_seconds)
        self._last_request_at: float = 0.0

    def wait(self) -> None:
        """Espera lo necesario para respetar el intervalo mínimo configurado."""
        if self._min_interval == 0.0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_at
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_at = time.monotonic()


def evaluate_output(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Evalúa calidad estructural y completitud básica de la respuesta JSON.

    Args:
        payload: Diccionario deserializado obtenido de la respuesta del modelo.

    Returns:
        Una tupla donde el primer elemento es un booleano indicando si la
        respuesta es válida, y el segundo es una lista con los problemas detectados.
    """
    issues: list[str] = []

    required_keys = ("summary", "confidence", "assumptions")
    for key in required_keys:
        if key not in payload:
            issues.append(f"Falta la clave obligatoria: {key}")

    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        issues.append("El campo 'summary' debe ser un texto no vacío.")

    confidence = payload.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        issues.append("El campo 'confidence' debe ser numérico.")
    elif not (0.0 <= float(confidence) <= 1.0):
        issues.append("El campo 'confidence' debe estar entre 0.0 y 1.0.")

    assumptions = payload.get("assumptions")
    if not isinstance(assumptions, list) or not all(isinstance(x, str) for x in assumptions):
        issues.append("El campo 'assumptions' debe ser una lista de cadenas.")

    return len(issues) == 0, issues


def _parse_optional_temperature(raw_value: str | None) -> float | None:
    """Convierte una variable de entorno de temperatura a float o None.

    Args:
        raw_value: Valor en cadena obtenido de las variables de entorno, o None.

    Returns:
        El valor numérico como float, o None si no está definido o está vacío.

    Raises:
        ValueError: Si el valor proporcionado no puede convertirse a float.
    """
    if raw_value is None:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ValueError(f"OPENAI_TEMPERATURE inválida: '{raw_value}'.") from exc


def generate_structured_response(
    client: OpenAI,
    prompt: str,
    config: GenerationConfig,
    limiter: RateLimiter,
) -> dict[str, Any]:
    """Ejecuta la llamada con reintentos, límite de salida y validación JSON.

    Args:
        client: Cliente de la API de OpenAI inicializado.
        prompt: Texto de la solicitud enviada al modelo.
        config: Configuración de ejecución con parámetros y límites.
        limiter: Instancia de RateLimiter para controlar la cadencia.

    Returns:
        Un diccionario con los datos estructurados y validados devueltos por el modelo.

    Raises:
        RuntimeError: Si ocurre un error no recuperable de API o se agotan los reintentos.
    """
    json_schema: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "summary": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "assumptions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "confidence", "assumptions"],
    }

    last_error: Exception | None = None
    include_temperature = config.temperature is not None

    for attempt in range(config.max_retries + 1):
        limiter.wait()
        request_kwargs: dict[str, Any] = {
            "model": config.model,
            "input": [
                {
                    "role": "system",
                    "content": (
                        "Responde únicamente con JSON válido conforme al esquema. "
                        "No inventes datos ni métricas no presentes en el prompt."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "max_output_tokens": config.max_output_tokens,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "task_output",
                    "schema": json_schema,
                    "strict": True,
                }
            },
            "store": config.store,
        }
        if include_temperature:
            request_kwargs["temperature"] = config.temperature

        try:
            response = client.responses.create(**request_kwargs)

            raw_text = (response.output_text or "").strip()
            if not raw_text:
                raise ValueError("La respuesta del modelo llegó vacía.")

            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("El JSON devuelto no es un objeto.")

            is_valid, issues = evaluate_output(parsed)
            if not is_valid:
                raise ValueError(f"Evaluación de calidad fallida: {'; '.join(issues)}")

            return parsed

        except RateLimitError as exc:
            last_error = exc
            sleep_for = config.base_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.5)
        except (APITimeoutError, APIConnectionError) as exc:
            last_error = exc
            sleep_for = config.base_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.5)
        except APIStatusError as exc:
            last_error = exc
            message = str(exc).lower()
            if exc.status_code == 400 and "temperature" in message and include_temperature:
                include_temperature = False
                continue
            if exc.status_code < 500:
                raise RuntimeError(f"Error HTTP no reintentable ({exc.status_code}): {exc}") from exc
            sleep_for = config.base_backoff_seconds * (2**attempt) + random.uniform(0.0, 0.5)
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            sleep_for = 0.25 * (attempt + 1)
        except APIError as exc:
            raise RuntimeError(f"Error de API de OpenAI: {exc}") from exc

        if attempt < config.max_retries:
            time.sleep(sleep_for)

    raise RuntimeError(f"Fallo tras {config.max_retries + 1} intentos.") from last_error


def main() -> None:
    """Punto de entrada de ejemplo para la ejecución de la aplicación.

    Carga las variables de entorno, configura el cliente de OpenAI y realiza
    una llamada estructurada de prueba imprimiendo el resultado por consola.

    Raises:
        RuntimeError: Si falta la clave de API `OPENAI_API_KEY` en el entorno.
    """
    project_root_env = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(dotenv_path=project_root_env if project_root_env.is_file() else None)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta OPENAI_API_KEY en el entorno o en el archivo .env.")

    client = OpenAI(api_key=api_key)

    temperature = _parse_optional_temperature(os.getenv("OPENAI_TEMPERATURE"))
    config = GenerationConfig(
        model=os.getenv("OPENAI_MODEL").strip() or "gpt-6-luna",
        temperature=temperature,
        max_output_tokens=500,
        max_retries=3,
        min_interval_seconds=0.5,
        store=True,
    )
    limiter = RateLimiter(config.min_interval_seconds)

    result = generate_structured_response(
        client=client,
        prompt="Resume en una frase qué es un haiku sobre IA y lista supuestos.",
        config=config,
        limiter=limiter,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()