# ComfyUI Multi Provider Prompt

Custom node para usar un solo prompt con proveedores cloud y modelos locales.

## Nodos

- **Multi Provider Prompt**: genera texto desde Gemini, Anthropic, OpenAI, DeepSeek, OpenRouter, Groq, Mistral, Ollama o un servidor local compatible con OpenAI.
- **Local ComfyUI Asset Checkpoint**: modo local real de ComfyUI. Carga checkpoints `.safetensors` / `.ckpt` desde `models/checkpoints` y devuelve `MODEL`, `CLIP`, `VAE`, `positive_prompt` y `negative_prompt` para crear assets, sprites y animaciones de videojuegos.
- **Multi Provider Model Info**: muestra el catalogo local del nodo y, opcionalmente, intenta consultar modelos en vivo del proveedor.

## API keys

Puedes pegar la key en `api_key`, pero es mejor usar variables de entorno:

- `OPENAI_API_KEY`
- `GEMINI_API_KEY`
- `ANTHROPIC_API_KEY`
- `DEEPSEEK_API_KEY`
- `OPENROUTER_API_KEY`
- `GROQ_API_KEY`
- `MISTRAL_API_KEY`

Tambien puedes escribir otro nombre en `api_key_env`, por ejemplo `MI_KEY_OPENROUTER`.

## Local gratis

- **ComfyUI checkpoint local**: usa el nodo **Local ComfyUI Asset Checkpoint**. Selecciona un checkpoint real de `models/checkpoints`, por ejemplo SDXL, RevAnimated, DreamShaper, Flux si tu workflow lo soporta, etc. Este modo no usa API key ni servidor externo.
- **Ollama**: usa `provider = ollama`, `base_url = http://127.0.0.1:11434` y el nombre del modelo instalado, por ejemplo `llama3.1`.
- **LM Studio / llama.cpp server / vLLM / Text Generation WebUI compatible con OpenAI**: usa `provider = local_openai_compatible`, `base_url = http://127.0.0.1:1234/v1` y el nombre exacto del modelo servido.

## Workflow recomendado para videojuegos

1. Agrega **Local ComfyUI Asset Checkpoint**.
2. Elige `asset_type`: `single sprite`, `sprite sheet`, `walk cycle frames`, `item icon`, `tileset`, etc.
3. Conecta `model`, `clip` y `vae` a tu sampler/workflow como si fuera un `Load Checkpoint`.
4. Conecta `positive_prompt` y `negative_prompt` a tus nodos `CLIP Text Encode`.
5. Para cloud, usa **Multi Provider Prompt** y manda su salida `text` al flujo de prompts.

## Modelos personalizados

Si el modelo que quieres no aparece en la lista, escribe el nombre exacto en `custom_model`. Ese campo tiene prioridad sobre el desplegable `model`.

Tambien puedes editar `models.json` para agregar proveedores, cambiar URLs base o ampliar el catalogo que aparece en el dropdown. Reinicia ComfyUI despues de editarlo.

## Salidas

- `text`: respuesta limpia para conectar a otros nodos.
- `provider`: proveedor usado.
- `model`: modelo resuelto.
- `raw_json`: respuesta completa del API para depuracion.
