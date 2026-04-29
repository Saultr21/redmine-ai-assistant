# Redmine Agent — LMStudio + MCP

Agente conversacional en español que conecta un LLM local (via LMStudio) con una instancia de Redmine usando el protocolo MCP (Model Context Protocol). Permite consultar proyectos, tareas, horas registradas y más mediante lenguaje natural.

## Arquitectura

```
Usuario → CLI → LLM (LMStudio) → MCP Client → mcp-redmine → Redmine API
```

1. El usuario escribe una pregunta en español.
2. El LLM recibe las tools disponibles de Redmine y decide qué llamadas hacer.
3. El cliente MCP ejecuta las llamadas contra la API de Redmine.
4. Los resultados vuelven al LLM, que redacta una respuesta final en español.

## Requisitos

- Python 3.11+
- [LMStudio](https://lmstudio.ai/) con un modelo compatible con tool calling (ej: Qwen3-14B-Instruct, Qwen3.5-9B)
- Acceso a una instancia de Redmine con API habilitada
- [`uvx`](https://docs.astral.sh/uv/) instalado (para lanzar `mcp-redmine`)

## Instalación

```bash
# Clonar el repositorio
git clone <url-del-repo>
cd prueba-redmine

# Crear entorno virtual e instalar dependencias
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install mcp openai python-dotenv
```

## Configuración

Copia el archivo de ejemplo y rellena tus valores:

```bash
cp .env.example .env
```

Edita `.env` con tus datos (ver sección de variables más abajo).

## Variables de entorno

| Variable | Descripción | Ejemplo |
|---|---|---|
| `LMSTUDIO_BASE_URL` | URL base de la API de LMStudio | `http://localhost:1234/v1` |
| `LMSTUDIO_MODEL` | Nombre exacto del modelo cargado en LMStudio | `qwen/qwen3.5-9b` |
| `REDMINE_URL` | URL de tu instancia Redmine (con `/` al final) | `https://tu-redmine.ejemplo.com/` |
| `REDMINE_API_KEY` | API key de tu usuario en Redmine | `abc123...` |

> **Cómo obtener la API key de Redmine:** Mi cuenta → API access key (requiere que el administrador haya habilitado la API REST en la configuración de Redmine).

## Uso

Asegúrate de que LMStudio está corriendo y el modelo está cargado, luego:

```bash
python redmine_mcp_client.py
```

El agente arrancará en modo interactivo:

```
Iniciando MCP server (mcp-redmine)...
MCP server conectado.

============================================================
Redmine Agent — LMStudio + MCP
Escribe 'salir' para terminar.
============================================================

¿Qué quieres consultar en Redmine? > ¿Cuántas horas he registrado hoy?
```

Escribe `salir`, `exit` o `quit` para terminar.

## Modelos recomendados

El agente requiere un modelo con soporte nativo de **tool calling**. Los probados:

- `Qwen3.6-35b-a3b ` (recomendado)
- `Qwen3.5-9b` 
- Cualquier modelo compatible con la API de OpenAI que soporte `tool_choice`

> El script incluye un parser de fallback para modelos Qwen3 que emiten tool calls en formato XML dentro del `content` en lugar del campo estructurado estándar.

## Servidor LLM

El código está construido sobre LMStudio, pero funciona con cualquier servidor que exponga una API compatible con OpenAI. Basta con ajustar `LMSTUDIO_BASE_URL` y `LMSTUDIO_MODEL` en el `.env`.

**Uso local (por defecto):**
```bash
LMSTUDIO_BASE_URL=http://localhost:1234/v1
```

**Alternativas compatibles:**

| Servidor | URL por defecto |
|---|---|
| [LMStudio](https://lmstudio.ai/) | `http://localhost:1234/v1` |
| [Ollama](https://ollama.com/) | `http://localhost:11434/v1` |


## Dependencias clave

| Paquete | Uso |
|---|---|
| `mcp` | Cliente del protocolo MCP |
| `openai` | Cliente compatible con la API de LMStudio |
| `python-dotenv` | Carga de variables desde `.env` |
| `mcp-redmine` (uvx) | Servidor MCP que expone la API de Redmine como tools |

## Licencia

MIT
