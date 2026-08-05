# resumen2

Pipeline de linea de comandos para localizar videos de resumen. Acepta un archivo local o una URL,
extrae y divide el audio, lo traduce al ingles con Groq Whisper, genera una locucion con Fish Audio,
elimina silencios largos, ajusta el video a la duracion exacta de la nueva voz, compone miniaturas
con fotogramas reales y, de forma opcional, publica el resultado en YouTube.

## Instalacion

Requiere Python 3.11 o posterior y FFmpeg. Deno o Node 22+ es necesario para obtener soporte completo
de YouTube mediante yt-dlp. Si ya usas Homebrew puedes instalar ambos binarios en el sistema:

```bash
brew install ffmpeg deno
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

Si no tienes Homebrew o FFmpeg, descarga una copia local compatible con tu plataforma:

```bash
resumen2 setup-tools
```

El `.env` real ya puede contener tus claves. Si partes desde cero:

```bash
cp .env.example .env
```

Completa `GROQ_API_KEY`, `FISH_AUDIO_API_KEY`, `FISH_AUDIO_VOICE_ID` y `OPENAI_API_KEY`. El archivo
`.env` esta ignorado por Git y no se debe subir.

MiniMax es opcional. Su clave Token Plan puede diagnosticarse sin generar contenido ni consumir
clips:

```bash
resumen2 minimax-status
```

La generacion Hailuo esta apagada de forma predeterminada con
`MINIMAX_VIDEO_ENABLED=false` y `MINIMAX_MAX_VIDEO_CLIPS_PER_JOB=0`. El sincronizador usa primero
escenas reales del video: las recorta, retima o repite brevemente. Un plan MiniMax sin cuota de
video no afecta ese flujo.

## Uso

### Flujo automatico completo

El comando recomendado une descarga, traduccion al ingles, locucion, edicion base, sincronizacion
por escenas, miniatura y publicacion. Antes de consumir APIs puedes comprobar el disco externo,
credenciales, espacio y dependencias:

```bash
resumen2 auto "https://www.youtube.com/watch?v=..." --visibility public --dry-run
```

Para ejecutar todo el flujo y publicar al finalizar:

```bash
resumen2 auto "https://www.youtube.com/watch?v=..." --visibility public
```

Tambien existe un script Python directo, util aunque no hayas instalado el comando global:

```bash
python auto_pipeline.py "https://www.youtube.com/watch?v=..." --visibility public
```

La subida siempre se crea primero como `private`. El automatizador espera que YouTube informe
`processed / succeeded`, aplica despues `private`, `unlisted` o `public` segun `--visibility` y
verifica el enlace final sin autenticacion cuando corresponde. `private` es el valor predeterminado.

Cada etapa queda registrada bajo `automation` en `manifest.json`. Si se interrumpe una API, el
render o el procesamiento de YouTube, reanuda la misma carpeta; las etapas completas y el ID de una
carga existente se reutilizan:

```bash
resumen2 auto "https://www.youtube.com/watch?v=..." \
  --resume "/ruta/al/trabajo" \
  --visibility public
```

La sincronizacion usa bloques de 60 segundos y tres workers de voz de forma predeterminada. Se
pueden ajustar dentro de limites seguros:

```bash
resumen2 auto "URL" --visibility unlisted --target-seconds 55 --workers 2
```

### Flujo por etapas

Primero revisa el entorno sin consumir ninguna API:

```bash
resumen2 doctor
```

Procesa un archivo o URL. `translate` es el modo predeterminado y genera texto en ingles:

```bash
resumen2 /ruta/video.mp4
resumen2 "https://www.youtube.com/watch?v=..."
```

Para conservar el idioma original:

```bash
resumen2 video.mp4 --mode transcribe --language es
```

Las miniaturas pueden omitirse y la subida a YouTube nunca ocurre de forma implícita:

```bash
resumen2 video.mp4 --no-thumbnail
resumen2 video.mp4 --upload  # subida directa del video base; para el flujo completo usa auto
```

Para subir un trabajo ya procesado, se prefiere automáticamente `final-synced.mp4` sobre
`final.mp4`. El ID queda guardado en `manifest.json`, por lo que ejecutar el comando nuevamente no
crea un duplicado:

```bash
resumen2 upload output/20260715-120000-video
```

Si el canal todavía no permitía miniaturas personalizadas, habilita esa función en YouTube Studio y
reintenta solo la miniatura del mismo video:

```bash
resumen2 upload output/20260715-120000-video --retry-thumbnail
```

El titulo puede cambiarse sin volver a subir el archivo. Para conservar el estilo del original,
proporciona su traduccion inglesa:

```bash
resumen2 upload output/20260715-120000-video \
  --title "His CURSED EYES Copied Any Magic, But Losing Control Destroyed EVERYTHING | Anime Recap"
```

Las nuevas ejecuciones piden al generador de metadata una traduccion fiel del titulo fuente en vez
de inventar un titulo distinto.

Para mejorar solo las miniaturas de un trabajo existente, muestrea 72 fotogramas, busca un primer
plano limpio del protagonista y un fondo de poder o amenaza, y genera tres conceptos para revisar:

```bash
resumen2 thumbnails "/ruta/al/trabajo" --frame-count 72
```

La composicion usa siempre un protagonista masculino y una protagonista femenina. Para fijar
fotogramas o comparar dos textos cortos:

```bash
resumen2 thumbnails "/ruta/al/trabajo" --frame-count 72 \
  --boy-frame 36 --girl-frame 2 --background-frame 39 \
  --boy-box 0,0,66,100 --girl-box 45,0,100,100 \
  --text "LEVEL F" --alternate-text "WEAK?"
```

Los resultados quedan en `thumbnail-review-v7/`, junto con `review-sheet.jpg` y
`recommended.jpg`. Este comando no cambia la miniatura publicada ni llama a la API de YouTube.

Para integrar los personajes de forma mas natural y exagerar sus expresiones con GPT Image 2,
activa el modo hibrido:

```dotenv
THUMBNAIL_MODE=hybrid
OPENAI_IMAGE_MODEL=gpt-image-2
THUMBNAIL_INTEGRATION_PROMPT_FILE=prompts/gpt_image2_thumbnail_integration.txt
```

Este modo conserva la regla chico + chica, utiliza fotogramas reales como referencias, realiza una
sola edicion de imagen por trabajo y despues agrega texto y flecha de forma local. El texto no queda
fijado en `WEAK?`: se elige desde el titulo y el hook (`LEVEL F`, `F-RANK`, `AWAKENED`, `SYSTEM`,
etc.). Si la API de imagen falla, el pipeline conserva las composiciones locales. La revision queda
en `thumbnail-review-v8/` y no cambia YouTube.

Con `--upload` o `auto`, el primer uso abre OAuth de Google. Debes proporcionar
`client_secrets.json`; el token se guarda en `.youtube_token.json`, ambos ignorados por Git. La
privacidad predeterminada es `private`.

Cada ejecucion crea una carpeta en `output/` con `manifest.json`, transcripcion, audio, video y
miniaturas. Si una API falla, reanuda el mismo trabajo y reutiliza transcripciones y voces ya creadas:

```bash
resumen2 video.mp4 --resume output/20260715-120000-video
```

### Cola de URLs en Google Sheets

Puedes usar una hoja como cola para que cada URL se procese una sola vez. En la fila 1 crea estas
cabeceras:

```text
url | status | started_at | finished_at | job_dir | youtube_url | error | attempts
```

Agrega las URLs desde la fila 2 y deja `status` vacio o usa `pending`. El comando marca cada fila como
`processing`, y al terminar como `done` o `error`. Las filas `done` se omiten en ejecuciones futuras;
para reintentar una fila fallida cambia manualmente su estado a `retry`.

Configura el ID o URL de la hoja en `.env`:

```dotenv
GOOGLE_SHEETS_SPREADSHEET_ID=1abc...xyz
GOOGLE_SHEETS_WORKSHEET=Sheet1
```

Comprueba primero qué filas tomaría sin consumir APIs:

```bash
resumen2 sheet-auto --dry-run
```

Procesa una fila por ejecución y publica inicialmente como privada:

```bash
resumen2 sheet-auto --limit 1 --visibility private
```

Para procesar todas las pendientes en una sola ejecución:

```bash
resumen2 sheet-auto --limit 0 --visibility private
```

En Google Colab, `sheet-auto` solicita autorización de Google Sheets en la sesión. Los videos y las
salidas siguen dependiendo de `OUTPUT_DIR`; Google Sheets solo guarda el estado y los enlaces.

El notebook `Resumen2_Colab.ipynb` incluye una celda para importar un canal de YouTube ordenado por
visitas actuales. La celda agrega las URLs como `pending`, conserva el orden y evita duplicados; luego
la celda `sheet-auto` las procesa de arriba hacia abajo.

### GitHub Actions

El repositorio incluye dos workflows:

- `Importar canal a Google Sheets`: ejecútalo manualmente desde **Actions** para llenar la hoja con las
  URLs del canal ordenadas por visitas.
- `Procesar cola de videos`: se ejecuta manualmente o cada 30 minutos y procesa una sola fila pendiente.

Configura estos Secrets en el repositorio. Nunca subas los JSON al código:

```text
GROQ_API_KEY
FISH_AUDIO_API_KEY
FISH_AUDIO_VOICE_ID
OPENAI_API_KEY
GOOGLE_SHEETS_SPREADSHEET_ID
GOOGLE_SHEETS_WORKSHEET       (opcional; por defecto Sheet1)
GOOGLE_SHEETS_SERVICE_ACCOUNT_JSON
GCP_CLIENT_SECRETS_JSON
YOUTUBE_TOKEN_JSON
```

La cuenta de servicio debe tener acceso de editor a la hoja. `YOUTUBE_TOKEN_JSON` debe ser el token OAuth
ya autorizado para YouTube; GitHub Actions no puede abrir el navegador para autorizarlo por primera vez.
Los archivos JSON se crean únicamente durante la ejecución y el runner se elimina al terminar.

### Sincronizacion por escenas

Despues del primer render puedes reconstruir un trabajo con bloques de narracion timestamped. Este
modo limita la velocidad, repite brevemente planos reales cuando falta imagen y evita que el desfase
se acumule durante todo el video:

```bash
resumen2-sync output/20260715-120000-video --target-seconds 60 --workers 3
```

El resultado se guarda como `video/final-synced.mp4`; `video/final.mp4` permanece intacto. Los
timestamps y bloques de voz se guardan bajo `sync/`, por lo que un reintento los reutiliza.

## Flujo

1. Comprueba disco, credenciales, dependencias y espacio libre.
2. Descarga con yt-dlp o copia el archivo local.
3. Convierte el audio a FLAC mono de 16 kHz y lo divide bajo el limite configurado.
4. Traduce o transcribe con Groq Whisper.
5. Genera y concatena la voz con Fish Audio.
6. Detecta silencios con FFmpeg y aplica un limite de seguridad al material eliminado.
7. Retima el video base y luego alinea escenas y voz en bloques reanudables.
8. Muestrea fotogramas reales, recorta personajes con `isnet-anime`, compone variantes tipo revista
   con glow y texto de curiosidad, y selecciona una visualmente.
9. Sube `final-synced.mp4` como privado, aplica la miniatura y espera el procesamiento de YouTube.
10. Aplica la visibilidad final solicitada y verifica el enlace.

Opcionalmente, `resumen2-sync` vuelve a traducir con timestamps y alinea voz e imagen en bloques de
30 a 90 segundos, aplicando velocidad moderada o repeticiones cortas de planos.

Usa solamente videos y voces que tengas derecho a descargar, transformar y publicar.
