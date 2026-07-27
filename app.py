import os, re, base64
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
LOGO_PATH = Path(__file__).parent / "assets" / "neobank-nb-ai-logo.png"
LOGO_DATA = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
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
:root{--violet:#8b5cf6;--orange:#ff8126;--ink:#100719;--panel:rgba(24,13,38,.88)}
html,body{min-height:100%;background:radial-gradient(circle at 15% 0,#32164f 0,transparent 38%),radial-gradient(circle at 90% 10%,#46202e 0,transparent 34%),linear-gradient(160deg,#100719 0%,#08040d 100%)!important;color:#fff}
.gradio-container{position:relative;z-index:2;max-width:1120px!important;margin:auto!important;padding:26px!important;background:transparent!important}
#hero{background:linear-gradient(135deg,rgba(82,31,121,.94),rgba(92,37,61,.9));border:1px solid rgba(255,129,38,.48);border-radius:26px;padding:30px 34px;box-shadow:0 24px 80px #0009,0 0 45px rgba(139,92,246,.15);backdrop-filter:blur(18px)}
#hero h1{font-size:clamp(30px,4vw,48px);margin:0 0 8px}.accent{color:var(--orange)}
.brand-title{display:flex;align-items:center;gap:16px}.brand-logo{width:clamp(58px,7vw,82px);height:clamp(58px,7vw,82px);object-fit:contain;filter:drop-shadow(0 10px 18px rgba(0,0,0,.35))}
.quick-title{display:flex;align-items:center;gap:10px;margin:14px 4px 9px;color:#f7eaff;font-size:15px;font-weight:750;letter-spacing:.02em}.quick-title .spark{display:grid;place-items:center;width:28px;height:28px;border-radius:9px;background:linear-gradient(135deg,#8b5cf6,#ff7a18);box-shadow:0 7px 20px rgba(255,122,24,.24)}
#chat{border:1px solid rgba(139,92,246,.48)!important;border-radius:22px!important;background:linear-gradient(160deg,rgba(18,29,52,.95),rgba(17,10,28,.95))!important;box-shadow:0 18px 55px #0007}
#composer{position:sticky;bottom:10px;z-index:6;background:rgba(25,9,38,.94);border:1px solid rgba(139,92,246,.3);padding:11px;border-radius:18px;box-shadow:0 14px 40px #0008;backdrop-filter:blur(16px)}
#composer button.primary{background:linear-gradient(135deg,#ff8a1f,#f05a0c)!important;border:none!important;color:white!important}
button{border-radius:12px!important;border-color:rgba(139,92,246,.42)!important;background:linear-gradient(145deg,rgba(67,43,86,.95),rgba(37,26,53,.95))!important;color:#fff!important}
button:hover{border-color:var(--orange)!important;transform:translateY(-1px)}
#intro-screen{position:fixed;inset:0;z-index:50;display:grid;place-items:center;overflow:hidden;background:radial-gradient(circle at 22% 18%,#3d1764 0,transparent 35%),radial-gradient(circle at 82% 28%,#5c253d 0,transparent 32%),linear-gradient(145deg,#100719,#08040d);opacity:1;visibility:visible}
#intro-screen.intro-active{animation:introExit .75s ease 4.8s forwards}
.intro-content{position:relative;z-index:2;width:min(620px,86vw);padding:42px;text-align:center;border:1px solid rgba(255,129,38,.4);border-radius:30px;background:linear-gradient(145deg,rgba(73,28,109,.8),rgba(34,15,48,.88));box-shadow:0 30px 90px #000b;backdrop-filter:blur(18px)}
.intro-logo{width:112px;height:112px;object-fit:contain;filter:drop-shadow(0 14px 28px #0008);animation:introPulse 1.7s ease-in-out infinite}.intro-content h2{margin:10px 0 8px;font-size:clamp(30px,5vw,48px)}.intro-content h2 span{color:var(--orange)}.intro-content p{margin:0 0 24px;color:#eadff3;font-size:18px}.intro-content small{display:block;margin-top:14px;color:#d4c2df}.loadbar{height:7px;overflow:hidden;border-radius:99px;background:#170b22}.loadbar span{display:block;width:42%;height:100%;border-radius:99px;background:linear-gradient(90deg,#4da3ff,#8b5cf6,#ff8126);animation:loadMove 1.25s ease-in-out infinite}.intro-orbit{position:absolute;opacity:.38;font-size:30px;animation:float 6s ease-in-out infinite}.o1{left:9%;top:20%}.o2{right:12%;top:24%;animation-delay:-2s}.o3{left:16%;bottom:17%;animation-delay:-4s}.o4{right:15%;bottom:14%;animation-delay:-1s}
@keyframes introPulse{50%{transform:scale(1.06);filter:drop-shadow(0 16px 32px rgba(77,163,255,.45))}}@keyframes loadMove{0%{transform:translateX(-110%)}100%{transform:translateX(260%)}}@keyframes introExit{to{opacity:0;visibility:hidden;pointer-events:none}}
.icon{position:fixed;z-index:1;pointer-events:none;opacity:.28;font-size:clamp(18px,2vw,30px);filter:drop-shadow(0 6px 10px #0009);animation:float 16s ease-in-out infinite}
.i1{left:4%;top:18%}.i2{right:7%;top:28%;animation-delay:-3s}.i3{left:10%;bottom:12%;animation-delay:-6s}.i4{right:18%;bottom:10%;animation-delay:-9s}.i5{left:42%;top:8%;animation-delay:-11s}.i6{right:38%;bottom:4%;animation-delay:-13s}.i7{left:2%;top:58%;animation-delay:-5s}.i8{right:3%;top:64%;animation-delay:-8s}
@keyframes float{0%,100%{transform:translate3d(0,0,0) rotate(0)}35%{transform:translate3d(38px,-55px,0) rotate(14deg)}70%{transform:translate3d(-22px,-22px,0) rotate(-10deg)}}
"""
HEADER = f"""<div id='intro-screen'><span class='intro-orbit o1'>💳</span><span class='intro-orbit o2'>🔐</span><span class='intro-orbit o3'>📊</span><span class='intro-orbit o4'>💎</span><div class='intro-content'><img class='intro-logo' src='data:image/png;base64,{LOGO_DATA}' alt='Logo NB AI'><h2>NeoBank Digital <span>AI</span></h2><p>Preparando el asistente documental inteligente</p><div class='loadbar'><span></span></div><small>Cargando documentos · Inicializando RAG · Verificando seguridad</small></div></div>
<div class='icon i1'>🏦</div><div class='icon i2'>💳</div><div class='icon i3'>🔐</div><div class='icon i4'>📊</div><div class='icon i5'>💰</div><div class='icon i6'>💸</div><div class='icon i7'>🪙</div><div class='icon i8'>💎</div>
<section id='hero'><div class='brand-title'><img class='brand-logo' src='data:image/png;base64,{LOGO_DATA}' alt='Logo NB AI'><h1>NeoBank Digital <span class='accent'>AI Assistant</span></h1></div>
<p>Asistente documental con inteligencia artificial para seguridad, privacidad, cuentas, tarjetas, transferencias, límites y comisiones.</p>
<strong style='color:#ffad5e'>● Sistema documental activo</strong></section>"""

with gr.Blocks(css=CSS, theme=gr.themes.Soft(primary_hue="orange", secondary_hue="violet", neutral_hue="slate"), title="NeoBank Digital AI Assistant") as demo:
    gr.HTML(HEADER)
    chatbot = gr.Chatbot(height=320, elem_id="chat", label=None, show_label=False, placeholder="Escribí tu consulta o elegí una pregunta sugerida.")
    with gr.Row(elem_id="composer"):
        question = gr.Textbox(placeholder="Consultá sobre cuentas, tarjetas, seguridad o políticas…", show_label=False, scale=7)
        send = gr.Button("Enviar ➜", variant="primary", scale=1)
        clear = gr.Button("↻ Nueva", scale=1)
    gr.HTML("<div class='quick-title'><span class='spark'>✦</span><span>Consultas rápidas</span></div>")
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

    demo.load(fn=None, js="""() => { const intro = document.getElementById('intro-screen'); if (intro) { intro.classList.remove('intro-active'); requestAnimationFrame(() => intro.classList.add('intro-active')); } }""")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT","8080")))









