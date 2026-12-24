"""Ejemplo sencillo para consumir la Responses API de OpenAI con JSON Schema.

Carga variables de entorno desde un archivo ``.env`` si existe, envía una
solicitud estructurada a la API de OpenAI, maneja el caso en que el modelo
no admita ``temperature`` y valida la estructura básica del JSON devuelto.

Se consume la API de OpenAI con JSON Schema, esto significa pedirle al
modelo que no responda con texto libre, sino que devuelva un JSON que
respete un contrato estricto (claves exactas, tipos de datos y rangos)
definido por nosotros. Sin JSON Schema: el modelo puede responder algo como:
"Claro, un haiku sobre IA es... Creo que mi confianza es alta, como un 0.8",
lo cual sería un dolor de cabeza para leerlo. Con JSON Schema (strict: True):
la API fuerza a que la salida sea un objeto JSON con exactamente:
1. summary (string)
2. confidence (number entre 0 y 1)
3. assumptions (array de string)
"""

import json
import os
from dotenv import load_dotenv
from openai import APIError, OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip() or "gpt-6-luna"  # Modelo a invocar
raw_temp = os.getenv("OPENAI_TEMPERATURE").strip()      # Valor crudo de temperatura
TEMPERATURE = float(raw_temp) if raw_temp else None     # Valor final de temperatura
MAX_OUTPUT_TOKENS = 500                                 # Límite máximo de tokens permitidos en la respuesta generada

# Contrato JSON Schema estricto que debe cumplir la salida del modelo
#   type                    Indica el tipo de dato esperado
#   additionalProperties    Controla si se permiten claves extra que no estén declaradas en properties. Con False, el modelo no puede inventar campos adicionales
#   properties              Es el mapa donde declaras cada campo permitido del objeto
#        summary      Es la respuesta al prompt
#        confidence   Qué tan seguro está el modelo de haber cumplido el prompt
#        assumptions  Lista supuestos (lo que supone el modelo para dar respuesta al prompt)
#   required                Lista de nombres de campos que tienen que aparecer sí o sí en el JSON resultante
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {
            "type": "string",
            "description": (
                "Resumen en una sola oración basado estrictamente en el prompt; "
                "no incluyas datos externos no mencionados."
            ),
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": (
                "Cobertura y respaldo en el contexto dado: 0.0 = sin evidencia o "
                "ambiguo, 0.5 = parcialmente inferido, 1.0 = cubierto directamente "
                "sin supuestos fuertes."
            ),
        },
        "assumptions": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Lista breve de supuestos o vacíos detectados al responder; "
                "lista vacía si no hubo supuestos."
            ),
        },
    },
    "required": ["summary", "confidence", "assumptions"],
}


def main() -> None:
    """Ejecuta una consulta estructurada de ejemplo contra la Responses API.

    Valida la presencia de ``OPENAI_API_KEY``, arma los parámetros de la
    solicitud, si el modelo rechaza el param temperature reintenta una vez
    sin ``temperature`` y muestra en consola el resultado de calidad estructural y el JSON.
    """
    api_key = os.getenv("OPENAI_API_KEY").strip()
    if not api_key:
        raise RuntimeError("Falta OPENAI_API_KEY en .env o en el entorno.")

    client = OpenAI(api_key=api_key)  # Cliente oficial de OpenAI configurado con la API key.
    prompt = "Resume en una frase qué es un haiku sobre IA y lista supuestos."  # Instrucción principal enviada al usuario/modelo.


    # La variable params contiene los argumentos base para la llamada a client.responses.create():
    #    model      Identifica qué modelo va a ejecutar la solicitud
    #    input      Contiene el contenido de entrada de la conversación o tarea. Es una lista de mensajes con roles
    #                   1. system para fijar la regla general
    #                   2. user con el prompt
    #    max_output_tokens  Pone un tope máximo a los tokens que puede generar la respuesta
    #    text               Con format.type = "json_schema" y strict: True le exiges a la API que se ajuste al contrato definido en SCHEMA
    #    store              Indica si OpenAI debe persistir/almacenar la respuesta
    params = {
        "model": MODEL,
        "input": [
            {"role": "system", "content": "Responde solo con JSON válido según el esquema."},
            {"role": "user", "content": prompt},
        ],
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "text": {"format": {"type": "json_schema", "name": "task_output", "schema": SCHEMA, "strict": True}},
        "store": True,
    }
    if TEMPERATURE is not None:
        params["temperature"] = TEMPERATURE

    try:
        response = client.responses.create(**params)  # Respuesta devuelta por la API.
    except APIError as exc:
        # Si el modelo no acepta temperature, reintenta una vez sin ese parámetro.
        if "temperature" in params and "temperature" in str(exc).lower():
            params.pop("temperature")
            response = client.responses.create(**params)
        else:
            raise

    data = json.loads(response.output_text or "{}")  # Objeto JSON deserializado a partir del texto de salida.

    # Evaluación rápida de calidad estructural
    missing = [k for k in ("summary", "confidence", "assumptions") if k not in data]  # Claves obligatorias ausentes en data.
    ok = (  # Indicador booleano de que el JSON cumple tipos, rangos y campos requeridos.
        not missing
        and isinstance(data.get("summary"), str)
        and bool(data["summary"].strip())
        and isinstance(data.get("confidence"), (int, float))
        and 0 <= data["confidence"] <= 1
        and isinstance(data.get("assumptions"), list)
    )
    print("Calidad OK:", ok, ("| Faltan:" + ",".join(missing)) if missing else "")
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()