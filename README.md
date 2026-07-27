# NeoBank Digital AI Assistant

Agente documental RAG desarrollado para el Challenge Alura Agente. Responde exclusivamente a partir de las políticas, términos, tarifas y preguntas frecuentes de NeoBank Digital, una entidad ficticia académica.

Autora: Carolina Chambique

## Objetivo y arquitectura

El sistema lee cuatro PDF y un CSV con PyPDF y pandas, divide los textos, crea embeddings Cohere e índices FAISS y BM25, recupera los fragmentos relevantes y entrega contexto a ChatCohere. Gradio muestra la respuesta con sus fuentes o un rechazo explícito cuando la información no existe.

Flujo: PDF/CSV → fragmentación → FAISS + BM25 → recuperación híbrida → Cohere → respuesta con fuentes → Gradio.

## Tecnologías

Python, Gradio, LangChain, Cohere, FAISS, BM25, pandas, PyPDF, Docker y Google Cloud Run.

## Documentos procesados

- Política de Privacidad.
- Política de Seguridad.
- Términos y Condiciones.
- Tarifas, Comisiones y Límites.
- Preguntas Frecuentes (CSV).

## Ejecución local

Requiere Python 3.11. Cree un entorno virtual, instale las dependencias y configure la clave sin escribirla en el código:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    $env:COHERE_API_KEY="su_clave"
    python app.py

Abra http://localhost:8080.

En Google Colab, guarde COHERE_API_KEY en Secrets y recupérela con google.colab.userdata. Nunca publique la clave.

## Preguntas de ejemplo

- ¿Cuánto cuesta reponer una tarjeta?
- ¿Qué hago si pierdo o me roban el celular?
- ¿Cómo cierro mi cuenta?
- ¿NeoBank Digital solicita contraseñas por teléfono?
- ¿Cuál será la cotización del dólar mañana?

Las primeras cuatro se responden con información y fuentes. La última devuelve: “No encontré esa información en la documentación disponible.”

## Evidencias

![Interfaz principal](evidencias/interfaz_principal.png)

![Respuesta con fuentes](evidencias/respuesta_con_fuentes.png)

![Respuesta fuera de contexto](evidencias/respuesta_fuera_contexto.png)

![Pantalla de carga](evidencias/pantalla_carga.png)

## Despliegue en Google Cloud Run

Cree un proyecto con facturación activa, habilite Cloud Run, Cloud Build, Artifact Registry y Secret Manager, y guarde COHERE_API_KEY en Secret Manager. Después ejecute desde esta carpeta:

    gcloud run deploy neobank-ai-assistant --source . --region us-central1 --allow-unauthenticated --set-secrets COHERE_API_KEY=COHERE_API_KEY:latest

Cloud Run construye el Dockerfile, inyecta el secreto en ejecución y entrega una URL HTTPS pública.

## Estructura

    NeoBank-Digital-AI-Assistant/
    ├── app.py
    ├── Neo_Bank_AI_Assistant.ipynb
    ├── README.md
    ├── requirements.txt
    ├── Dockerfile
    ├── .gitignore
    ├── documentos/
    └── evidencias/

## Alcance académico

NeoBank Digital es una organización ficticia. El proyecto es educativo, no representa a un banco real ni ofrece asesoramiento financiero.

## Aplicación desplegada

URL pública: https://neobank-ai-assistant-172259427320.us-central1.run.app

![Deploy en Google Cloud Run](evidencias/deploy_google_cloud.png)

