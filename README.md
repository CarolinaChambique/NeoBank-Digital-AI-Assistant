# NeoBank Digital AI Assistant

![Logo de NeoBank Digital AI](assets/neobank-nb-ai-logo.png)

Agente documental inteligente desarrollado para el **Challenge Alura Agente**. Utiliza una arquitectura RAG híbrida para responder consultas exclusivamente a partir de políticas, términos, tarifas y preguntas frecuentes de NeoBank Digital, una entidad ficticia creada con fines académicos.

**Autora:** Carolina Chambique<br>
**Aplicación:** [NeoBank Digital AI Assistant en Google Cloud Run](https://neobank-ai-assistant-172259427320.us-central1.run.app)

## Objetivo

Facilitar la consulta de documentación bancaria mediante lenguaje natural, entregando respuestas fundamentadas, mostrando las fuentes utilizadas y evitando inventar información cuando la respuesta no está en los documentos.

## Arquitectura LangChain y RAG

```mermaid
flowchart TD
    U[Usuario] --> UI[Interfaz Gradio]
    UI --> Q[Consulta]

    subgraph ING[Ingesta documental]
        PDF[4 documentos PDF] --> PYPDF[PyPDFLoader]
        CSV[Preguntas frecuentes CSV] --> PANDAS[pandas]
        PYPDF --> SPLIT[RecursiveCharacterTextSplitter]
        PANDAS --> DOCS[Documentos LangChain]
        SPLIT --> DOCS
    end

    DOCS --> EMB[Cohere Embeddings]
    EMB --> FAISS[(Índice vectorial FAISS)]
    DOCS --> BM25[(Índice léxico BM25)]

    Q --> RET[Recuperación híbrida]
    FAISS --> RET
    BM25 --> RET
    RET --> CTX[Selección de fragmentos relevantes]
    CTX --> PROMPT[Prompt con contexto controlado]
    PROMPT --> LLM[ChatCohere]
    LLM --> CHECK{¿Existe evidencia?}
    CHECK -->|Sí| ANSWER[Respuesta con fuentes]
    CHECK -->|No| REJECT[Respuesta fuera de contexto]
    ANSWER --> UI
    REJECT --> UI
```

### Flujo de la solución

1. Se leen cuatro archivos PDF con `PyPDFLoader` y un CSV con `pandas`.
2. `RecursiveCharacterTextSplitter` divide el contenido en fragmentos manejables.
3. Cohere genera embeddings y FAISS construye el índice vectorial.
4. BM25 crea un índice léxico complementario.
5. El recuperador híbrido combina resultados semánticos y por palabras clave.
6. ChatCohere responde únicamente con el contexto recuperado.
7. La interfaz Gradio presenta la respuesta y los documentos utilizados como fuente.

## Tecnologías y herramientas

- Python 3.11.
- Gradio 6.
- LangChain y LangChain Community.
- Cohere: embeddings y modelo conversacional.
- FAISS: búsqueda vectorial.
- BM25: recuperación léxica.
- pandas: procesamiento del CSV.
- PyPDF: lectura de documentos PDF.
- Docker.
- Google Cloud Run, Cloud Build y Secret Manager.
- Git y GitHub.

## Documentos procesados

- `Politica_Privacidad_NeoBank_Digital.pdf`
- `Politica_Seguridad_NeoBank_Digital.pdf`
- `Terminos_Condiciones_NeoBank_Digital.pdf`
- `Tarifas_Comisiones_Limites_NeoBank_Digital.pdf`
- `Preguntas_Frecuentes_NeoBank_Digital.csv`

## Ejecución local

### 1. Clonar e instalar

```bash
git clone https://github.com/CarolinaChambique/NeoBank-Digital-AI-Assistant.git
cd NeoBank-Digital-AI-Assistant
python -m venv .venv
```

En Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:COHERE_API_KEY="su_clave"
python app.py
```

En Linux o macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
export COHERE_API_KEY="su_clave"
python app.py
```

Abra [http://localhost:8080](http://localhost:8080).

## Configuración segura de Cohere

La clave nunca debe escribirse directamente en el notebook o en el código.

- **Google Colab:** guarde `COHERE_API_KEY` en *Secrets* y recupérela con `google.colab.userdata`.
- **Ejecución local:** utilice una variable de entorno.
- **Google Cloud:** almacene la clave en Secret Manager e inyéctela en Cloud Run.

## Preguntas de ejemplo

- ¿Cuánto cuesta reponer una tarjeta?
- ¿Qué hago si pierdo o me roban el celular?
- ¿Cómo cierro mi cuenta?
- ¿NeoBank Digital solicita contraseñas por teléfono?
- ¿Cuál será la cotización del dólar mañana?

## Ejemplos de respuestas

**Pregunta:** ¿Cuánto cuesta reponer una tarjeta?

> La reposición por pérdida, robo o daño cuesta $8.500. La reposición por falla de fabricación no tiene costo.
>
> **Fuente:** `Preguntas_Frecuentes_NeoBank_Digital.csv` y/o `Tarifas_Comisiones_Limites_NeoBank_Digital.pdf`.

**Pregunta:** ¿NeoBank Digital solicita contraseñas por teléfono?

> No. NeoBank Digital nunca solicita contraseñas, PIN, códigos de verificación ni códigos recibidos por SMS mediante llamadas, mensajes o correos.
>
> **Fuente:** `Preguntas_Frecuentes_NeoBank_Digital.csv` y/o `Politica_Seguridad_NeoBank_Digital.pdf`.

**Pregunta fuera de la documentación:** ¿Cuál será la cotización del dólar mañana?

> No encontré esa información en la documentación disponible.

## Evidencias funcionales

### Interfaz principal

![Interfaz principal](evidencias/interfaz_principal.png)

### Respuesta fundamentada y con fuentes

![Respuesta con fuentes](evidencias/respuesta_con_fuentes.png)

### Consulta fuera de contexto

![Respuesta fuera de contexto](evidencias/respuesta_fuera_contexto.png)

### Pantalla de introducción

![Pantalla de carga](evidencias/pantalla_carga.png)

## Despliegue en Google Cloud Run

La aplicación se encuentra publicada en:

**[https://neobank-ai-assistant-172259427320.us-central1.run.app](https://neobank-ai-assistant-172259427320.us-central1.run.app)**

Para reproducir el despliegue:

1. Cree un proyecto de Google Cloud con facturación activa.
2. Habilite Cloud Run, Cloud Build, Artifact Registry y Secret Manager.
3. Guarde `COHERE_API_KEY` en Secret Manager.
4. Ejecute desde la carpeta del proyecto:

```bash
gcloud run deploy neobank-ai-assistant \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --set-secrets COHERE_API_KEY=COHERE_API_KEY:latest
```

Cloud Run construye la imagen mediante el `Dockerfile`, inyecta el secreto durante la ejecución y entrega una URL pública HTTPS.

![Deploy en Google Cloud Run](evidencias/deploy_google_cloud.png)

## Estructura del repositorio

```text
NeoBank-Digital-AI-Assistant/
├── app.py
├── Neo_Bank_AI_Assistant.ipynb
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── assets/
│   └── neobank-nb-ai-logo.png
├── documentos/
│   ├── Politica_Privacidad_NeoBank_Digital.pdf
│   ├── Politica_Seguridad_NeoBank_Digital.pdf
│   ├── Terminos_Condiciones_NeoBank_Digital.pdf
│   ├── Tarifas_Comisiones_Limites_NeoBank_Digital.pdf
│   └── Preguntas_Frecuentes_NeoBank_Digital.csv
└── evidencias/
    ├── interfaz_principal.png
    ├── respuesta_con_fuentes.png
    ├── respuesta_fuera_contexto.png
    ├── pantalla_carga.png
    └── deploy_google_cloud.png
```

## Alcance académico

NeoBank Digital es una organización ficticia. Este proyecto es exclusivamente educativo, no representa a un banco real y no ofrece asesoramiento financiero.

## Autora

**Carolina Chambique**
Challenge Alura Agente.

