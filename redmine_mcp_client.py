"""
MCP Client para Redmine con LMStudio (OpenAI-compatible)
---------------------------------------------------------
Conecta el servidor MCP de Redmine con un LLM local via LMStudio/ngrok.
El modelo debe tener soporte de tool calling (ej: Qwen3-14B-Instruct).

Dependencias:
    pip install mcp openai python-dotenv

Variables de entorno (.env):
    LMSTUDIO_BASE_URL   URL de LMStudio (local o ngrok)
    LMSTUDIO_MODEL      Nombre exacto del modelo cargado en LMStudio
    REDMINE_URL         URL de tu instancia Redmine
    REDMINE_API_KEY     API key de Redmine
"""

import asyncio
import json
import os
import re
import uuid
from datetime import date
from urllib.parse import parse_qsl
from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()

# ── Configuración ────────────────────────────────────────────────────────────

LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "https://57d4-92-186-0-95.ngrok-free.app/v1")
LMSTUDIO_MODEL    = os.getenv("LMSTUDIO_MODEL", "qwen3.6-35b-a3b")  # nombre exacto en LMStudio
LMSTUDIO_API_KEY  = "lm-studio"  # LMStudio no requiere key real

REDMINE_URL       = os.getenv("REDMINE_URL", "https://gestion.canariastecnologica.es/")
REDMINE_API_KEY   = os.getenv("REDMINE_API_KEY", "tu-api-key-aqui")

MAX_TOOL_ITERATIONS = 10  # límite de rondas agenticas para evitar bucles infinitos

# ── Cliente OpenAI apuntando a LMStudio ─────────────────────────────────────

llm = OpenAI(
    base_url=LMSTUDIO_BASE_URL,
    api_key=LMSTUDIO_API_KEY,
)

# ── Helpers ──────────────────────────────────────────────────────────────────

def mcp_tools_to_openai(tools) -> list[dict]:
    """Convierte tools MCP al formato de tools de OpenAI/LMStudio."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
            },
        }
        for tool in tools
    ]


def extract_tool_calls(response) -> list:
    """Extrae tool_calls del response de LMStudio (si las hay)."""
    choice = response.choices[0]
    return choice.message.tool_calls or []


def build_assistant_message(response) -> dict:
    """Construye el mensaje del asistente para añadir al historial."""
    msg = response.choices[0].message
    result = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        result["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return result


def build_tool_result_message(tool_call_id: str, content: str) -> dict:
    """Construye el mensaje de resultado de una tool call."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": content,
    }


def parse_content_tool_calls(content: str) -> list[dict]:
    """
    Fallback para Qwen3: cuando el modelo emite tool calls como XML dentro
    del content en lugar de usar el campo estructurado tool_calls.
    Formato esperado:
        <tool_call>
        <function=nombre>
        <parameter=clave>valor</parameter>
        </function>
        </tool_call>
    """
    tool_calls = []
    block_re = re.compile(r'<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>', re.DOTALL)
    param_re = re.compile(r'<parameter=(\w+)>\s*(.*?)\s*</parameter>', re.DOTALL)
    for block in block_re.finditer(content):
        func_name = block.group(1)
        params = {m.group(1): m.group(2).strip() for m in param_re.finditer(block.group(2))}
        tool_calls.append({
            "id": f"tc-{uuid.uuid4().hex[:8]}",
            "name": func_name,
            "arguments": params,
        })
    return tool_calls


def normalize_tool_args(tool_name: str, tool_args: dict) -> dict:
    """Normaliza variantes de argumentos que devuelve el modelo."""
    normalized = dict(tool_args or {})

    # Algunos modelos emiten query como string en lugar de params dict.
    if tool_name == "redmine_request" and "query" in normalized and "params" not in normalized:
        query = normalized.get("query")
        if isinstance(query, str):
            normalized["params"] = dict(parse_qsl(query, keep_blank_values=True))
        normalized.pop("query", None)

    return normalized

# ── Bucle agentico principal ─────────────────────────────────────────────────

async def run_agent(session: ClientSession, user_query: str) -> str:
    """
    Ejecuta el bucle agentico completo:
    1. Envía query al LLM con las tools disponibles
    2. Si el LLM llama a una tool, la ejecuta en el MCP server
    3. Devuelve el resultado al LLM
    4. Repite hasta que el LLM responda sin tool calls
    """
    # Obtener tools del MCP server
    tools_result = await session.list_tools()
    openai_tools = mcp_tools_to_openai(tools_result.tools)

    print(f"\n[MCP] Tools disponibles: {[t.name for t in tools_result.tools]}")
    print(f"[LLM] Modelo: {LMSTUDIO_MODEL} @ {LMSTUDIO_BASE_URL}\n")

    today = date.today().isoformat()

    messages = [
        {
            "role": "system",
            "content": (
                "Eres un asistente experto en gestión de proyectos con acceso completo a Redmine. "
                f"La URL de Redmine es {REDMINE_URL} y ya tienes la API key configurada. "
                f"La fecha de hoy es {today}. "
                "IMPORTANTE: Nunca pidas al usuario su ID, API key ni ningún dato que puedas obtener tú mismo. "
                "Para saber el usuario actual, llama primero a GET /users/current.json y extrae su 'id'. "
                "Para consultar horas de un usuario filtra siempre con: /time_entries.json?user_id=ID&spent_on=FECHA (formato YYYY-MM-DD). "
                "Ante cualquier consulta, usa las tools disponibles de inmediato para obtener la información real de Redmine. "
                "No respondas con suposiciones ni pidas aclaraciones si puedes resolver la duda consultando la API. "
                "Tras obtener los datos, SIEMPRE redacta una respuesta clara en texto para el usuario. "
                "Responde siempre en español."
            ),
        },
        {"role": "user", "content": user_query},
    ]
    asked_for_summary = False

    for iteration in range(MAX_TOOL_ITERATIONS):
        print(f"[Iteración {iteration + 1}] Llamando al LLM...")

        response = llm.chat.completions.create(
            model=LMSTUDIO_MODEL,
            messages=messages,
            tools=openai_tools if openai_tools else None,
            tool_choice="auto" if openai_tools else None,
        )

        tool_calls = extract_tool_calls(response)
        content = response.choices[0].message.content or ""

        # Fallback Qwen3: tool calls emitidas como XML dentro del content
        if not tool_calls and content:
            fallback_calls = parse_content_tool_calls(content)
            if fallback_calls:
                print(f"  [Fallback XML] {len(fallback_calls)} tool call(s) detectada(s) en content")
                # Reconstruir el mensaje del asistente con tool_calls estructuradas
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"]),
                            },
                        }
                        for tc in fallback_calls
                    ],
                })
                for tc in fallback_calls:
                    tool_name = tc["name"]
                    tool_args = normalize_tool_args(tool_name, tc["arguments"])
                    print(f"  → Tool: {tool_name}({tool_args})")
                    try:
                        mcp_result = await session.call_tool(tool_name, arguments=tool_args)
                        result_content = ""
                        for block in mcp_result.content:
                            if hasattr(block, "text"):
                                result_content += block.text
                            else:
                                result_content += str(block)
                    except Exception as e:
                        result_content = f"Error ejecutando tool '{tool_name}': {e}"
                        print(f"  [ERROR] {result_content}")
                    print(f"  ← Resultado: {result_content[:200]}{'...' if len(result_content) > 200 else ''}")
                    messages.append(build_tool_result_message(tc["id"], result_content))
                continue  # siguiente iteración del bucle agéntico

        # Sin tool calls → respuesta final
        if not tool_calls:
            # Si el modelo devuelve respuesta vacía, pedirle resumen y seguir el bucle
            if not content.strip() and len(messages) > 2 and not asked_for_summary:
                print("[LLM] Respuesta vacía, solicitando resumen...")
                messages.append({"role": "user", "content": "Resume los resultados obtenidos y responde a mi pregunta original en español."})
                asked_for_summary = True
                continue
            if not content.strip():
                content = "[Sin respuesta del modelo]"
            print(f"[LLM] Respuesta final recibida ({len(content)} chars)\n")
            return content

        # Con tool calls estructuradas → ejecutar cada una en el MCP server
        messages.append(build_assistant_message(response))

        for tc in tool_calls:
            tool_name = tc.function.name
            try:
                tool_args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                tool_args = {}
            tool_args = normalize_tool_args(tool_name, tool_args)

            print(f"  → Tool: {tool_name}({tool_args})")

            try:
                mcp_result = await session.call_tool(tool_name, arguments=tool_args)
                # Serializar el contenido del resultado
                result_content = ""
                for block in mcp_result.content:
                    if hasattr(block, "text"):
                        result_content += block.text
                    else:
                        result_content += str(block)
            except Exception as e:
                result_content = f"Error ejecutando tool '{tool_name}': {e}"
                print(f"  [ERROR] {result_content}")

            print(f"  ← Resultado: {result_content[:200]}{'...' if len(result_content) > 200 else ''}")

            messages.append(build_tool_result_message(tc.id, result_content))

    return "[Aviso] Se alcanzó el límite de iteraciones agenticas sin respuesta final."

# ── Entry point ──────────────────────────────────────────────────────────────

async def main():
    server_params = StdioServerParameters(
        command="uvx",
        args=["mcp-redmine"],
        env={
            "REDMINE_URL": REDMINE_URL,
            "REDMINE_API_KEY": REDMINE_API_KEY,
        },
    )

    print("Iniciando MCP server (mcp-redmine)...")

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("MCP server conectado.\n")

            # ── Modo interactivo ─────────────────────────────────────────
            print("=" * 60)
            print("Redmine Agent — LMStudio + MCP")
            print("Escribe 'salir' para terminar.")
            print("=" * 60)

            while True:
                try:
                    query = input("\n¿Qué quieres consultar en Redmine? > ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nSaliendo...")
                    break

                if query.lower() in ("salir", "exit", "quit"):
                    break

                if not query:
                    continue

                result = await run_agent(session, query)
                print("\n" + "─" * 60)
                print(result)
                print("─" * 60)


if __name__ == "__main__":
    asyncio.run(main())
