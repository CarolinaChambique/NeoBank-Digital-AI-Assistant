import os, re
from pathlib import Path
import gradio as gr
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOC_DIR = Path(__file__).parent / "documentos"
OUT = "No encontré esa información en la documentación disponible."

def cargar_documentos():
    docs = []
    for path in sorted(DOC_DIR.glob("*.pdf")):
        for d in PyPDFLoader(str(path)).load():
            d.metadata["archivo"] = path.name
            docs.append(d)
    for path in sorted(DOC_DIR.glob("*.csv")):
        df = pd.read_csv(path)
        for i, row in df.fillna("").iterrows():
            text = " | ".join(f"{c}: {row[c]}" for c in df.columns)
            docs.append(Document(page_content=text, metadata={"archivo": path.name, "fila": int(i)+2}))
    return RecursiveCharacterTextSplitter(chunk_size=850, chunk_overlap=140).split_documents(docs)

CHUNKS = cargar_documentos()
EMBED = CohereEmbeddings(model="embed-multilingual-v3.0")
VECTOR = FAISS.from_documents(CHUNKS, EMBED)
BM25 = BM25Retriever.from_documents(CHUNKS, k=5)
LLM = ChatCohere(model="command-a-03-2025", temperature=0.1)

def recuperar(pregunta):
    dense = VECTOR.similarity_search_with_relevance_scores(pregunta, k=5)
    seleccion = [d for d, score in dense if score >= 0.28] + BM25.invoke(pregunta)
    vistos, final = set(), []
    for d in seleccion:
        key = (d.page_content[:160], d.metadata.get("archivo"))
        if key not in vistos:
            vistos.add(key); final.append(d)
    return final[:7], (max([s for _, s in dense], default=0))

def fuente(d):
    nombre = d.metadata.get("archivo", "documento")
    if "page" in d.metadata: return f"{nombre}, pág. {int(d.metadata['page'])+1}"
    if "fila" in d.metadata: return f"{nombre}, fila {d.metadata['fila']}"
    return nombre

def responder(pregunta, history):
    pregunta = (pregunta or "").strip()
    if not pregunta: return history, ""
    docs, score = recuperar(pregunta)
    contexto = "\n\n".join(f"[{fuente(d)}]\n{d.page_content}" for d in docs)
    prompt = f"""Sos el asistente documental de NeoBank Digital. Respondé solamente con el CONTEXTO.
Si el contexto no contiene la respuesta, respondé exactamente: {OUT}
No predigas, no inventes y no uses conocimiento externo. Sé claro y breve.

PREGUNTA: {pregunta}
CONTEXTO:
{contexto}"""
    answer = OUT if not docs or score < 0.18 else LLM.invoke(prompt).content.strip()
    if answer != OUT and OUT.lower() not in answer.lower():
        fuentes = list(dict.fromkeys(fuente(d) for d in docs[:4]))
        answer += "\n\n**Fuentes:**\n" + "\n".join(f"- {x}" for x in fuentes)
    history = (history or []) + [{"role":"user","content":pregunta},{"role":"assistant","content":answer}]
    return history, ""

CSS = """
:root{--violet:#7c3aed;--orange:#ff8a1f;--ink:#100719}
.gradio-container{max-width:1040px!important;margin:auto!important;background:transparent!important}
body{background:radial-gradient(circle at 75% 0,#34133b 0,#13071e 46%,#09030f 100%)!important;color:#fff}
#hero{background:linear-gradient(135deg,rgba(85,29,122,.92),rgba(88,36,58,.82));border:1px solid #a54d54;border-radius:26px;padding:28px;box-shadow:0 20px 70px #0008}
#hero h1{font-size:clamp(28px,4vw,46px);margin:0}.accent{color:#ff8a1f}
#chat{border:1px solid #694879;border-radius:22px;background:#111c34!important}
#composer{position:sticky;bottom:10px;z-index:5;background:#170923e8;padding:10px;border-radius:18px}
.icon{position:fixed;z-index:-1;opacity:.2;font-size:25px;animation:float 12s ease-in-out infinite}
.i1{left:5%;top:20%}.i2{right:8%;top:40%;animation-delay:-3s}.i3{left:12%;bottom:10%;animation-delay:-6s}.i4{right:20%;bottom:8%;animation-delay:-9s}
@keyframes float{0%,100%{transform:translateY(0) rotate(0)}50%{transform:translateY(-45px) rotate(18deg)}}
"""
HEADER = """<div class='icon i1'>🏦</div><div class='icon i2'>💳</div><div class='icon i3'>🔐</div><div class='icon i4'>📊</div>
<section id='hero'><h1>🏦 NeoBank Digital <span class='accent'>AI Assistant</span></h1>
<p>Asistente documental con inteligencia artificial para seguridad, privacidad, cuentas, tarjetas, transferencias, límites y comisiones.</p>
<strong style='color:#ffad5e'>● Sistema documental activo</strong></section>"""

with gr.Blocks(css=CSS, title="NeoBank Digital AI Assistant") as demo:
    gr.HTML(HEADER)
    chatbot = gr.Chatbot(height=320, elem_id="chat", label=$null, show_label=False, placeholder="Escribí tu consulta o elegí una pregunta sugerida.")
    with gr.Row(elem_id="composer"):
        question = gr.Textbox(placeholder="Consultá sobre cuentas, tarjetas, seguridad o políticas…", show_label=False, scale=7)
        send = gr.Button("Enviar ➜", variant="primary", scale=1)
        clear = gr.Button("↻ Nueva", scale=1)
    gr.Markdown("**Preguntas sugeridas**")
    with gr.Row():
        examples = [
            gr.Button("¿Cuánto cuesta reponer una tarjeta?"),
            gr.Button("¿Qué hago si pierdo o me roban el celular?"),
            gr.Button("¿Cómo cierro mi cuenta?"),
            gr.Button("¿NeoBank solicita contraseñas por teléfono?"),
        ]
    send.click(responder,[question,chatbot],[chatbot,question])
    question.submit(responder,[question,chatbot],[chatbot,question])
    clear.click(lambda:([], ""),None,[chatbot,question])
    for b in examples:
        b.click(lambda x=b.value:x,None,question).then(responder,[question,chatbot],[chatbot,question])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT","8080")))

