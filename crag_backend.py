from langgraph.graph import StateGraph , START , END
from langchain_openai import ChatOpenAI , OpenAIEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults
from typing import TypedDict , List , Literal , Annotated
from langchain_core.documents import Document
from pydantic import Field , BaseModel
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langgraph.graph.message import add_messages 
from langchain_core.messages import BaseMessage , HumanMessage
import re
import uuid
import base64 
import asyncio
from pathlib import Path
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
load_dotenv()
model = ChatOpenAI(model = "gpt-4o-mini", temperature = 0.2)
image_model = ChatOpenAI(model = "gpt-4o-mini"  , temperature = 0)
GLOBAL_VECTOR_STORE = None
STORE_FILENAMES = []
GLOBAL_IMAGE_STORE = {}

class cragstate(TypedDict):
    query : str 

    messages : Annotated[List[BaseMessage] , add_messages]

    specific_file : str 

    route_node : Literal["Retriever" , "Direct_Chat" , "Research"]

    rel_docs : List[Document] =Field(description="Documents relevant to the query")
    correct_docs : List[Document] = []
    ambigous_docs : List[Document] = []
    incorrect_docs : List[Document] = [] 
    research_docs : List[Document] = []
    refined_list_sentences : list = []
    ans : str 

    rel_images : List[str] = []
    correct_images : List[str] = []

async def process_pdf(filepath : str , filename : str):
    global GLOBAL_VECTOR_STORE , STORE_FILENAMES
    if(filename in STORE_FILENAMES):
        return 
    
    loader = PyMuPDFLoader(filepath)
    docs = await asyncio.to_thread(loader.load)
    for doc in docs:
        doc.metadata = {"source" : filename}
    splitter = RecursiveCharacterTextSplitter(separators = ["\n\n" , "\n" , " " , ""] , chunk_size = 1000, chunk_overlap = 200)
    chunks = splitter.split_documents(docs)
    if(not GLOBAL_VECTOR_STORE):
        GLOBAL_VECTOR_STORE = await FAISS.afrom_documents(
            embedding = OpenAIEmbeddings(),
            documents = chunks
        )
    else:
        await GLOBAL_VECTOR_STORE.aadd_documents(chunks)

    # GLOBAL_RETRIEVER = GLOBAL_VECTOR_STORE.as_retriever(search_type = "similarity" , search_kwargs = {"k" : 5})
    STORE_FILENAMES.append(filename)
    return 

async def process_image(filepath : str , filename : str):
    global GLOBAL_VECTOR_STORE , STORE_FILENAMES
    if(filename in STORE_FILENAMES):
        return 
    def read_image():
        with open(filepath , "rb") as image_file:
            return  base64.b64encode(image_file.read()).decode("utf-8")
    
    encoded_string = await asyncio.to_thread(read_image)
    prompt = (
        f"Analyze this image comprehensively. "
        f"1. Identify the primary subject. If it is a known public figure, celebrity, historical person, religious deity, mythological figure, or cultural icon, state their specific name explicitly (e.g., 'Lord Hanuman'). "
        f"2. Describe the scene, objects, and visual context in detail. "
        f"3. Extract any visible text perfectly. Format tables using Markdown. "
        f"This content is from the file: {filename}"
    )
    extension = Path(filename).suffix.lower().lstrip('.')   # lstrip('.') used for removing left/start/leading '.'
    clean_extension = "jpeg" if extension == "jpg" else extension
    message = HumanMessage(
        content = [
            {"type" : "text" , "text" : prompt},
            {"type" : "image_url" , "image_url" : {"url" : f"data:image/{clean_extension};base64,{encoded_string}"} } 
        ]
    )
    extracted_image_response = await image_model.ainvoke([message])
    extracted_image_text = extracted_image_response.content

    doc_id = str(uuid.uuid4())
    GLOBAL_IMAGE_STORE[doc_id]  = f"data:image/{clean_extension};base64,{encoded_string}"
    doc = [Document(page_content=extracted_image_text , metadata = {"source" : filename , "doc_id" : doc_id , "type" : "image"})]

    splitter = RecursiveCharacterTextSplitter(separators=["\n\n" , "\n" , " ", ""] ,chunk_size = 1000, chunk_overlap = 200)
    chunks = splitter.split_documents(doc)

    if(not GLOBAL_VECTOR_STORE):
        GLOBAL_VECTOR_STORE = await FAISS.afrom_documents(
            embedding=OpenAIEmbeddings(),
            documents=chunks
        )
    else:
        await GLOBAL_VECTOR_STORE.aadd_documents(chunks)
    STORE_FILENAMES.append(filename)
    return 
        

class route_schema(BaseModel):
    route_node : Literal["Retriever" , "Direct_Chat" , "Research"] = Field(description = "The destination node to route the query to.")
    specific_file : str = Field(description = "The specific file name mentioned or implied in the query. Output 'all' if no specific file is meant." )

route_model = model.with_structured_output(schema = route_schema)
async def route_node(state : cragstate)->dict:
    global STORE_FILENAMES
    query = state["query"]
    history = state["messages"]
    recent_history = "\n".join([f"{msg.type} : {msg.content}" for msg in history[-12:]] if history else None)
    if STORE_FILENAMES:
        filenames = "\n".join([f"{i+1}. {filename}" for i  , filename in enumerate(STORE_FILENAMES)])
    else:
        filenames = "None"
    template = PromptTemplate(
        template="""<system_role>
        You are an elite Intent Classification Agent for a Multi-Document RAG system.
        </system_role>

        <uploaded_files>
        {uploaded_files}
        </uploaded_files>

        <chat_history>
        {chat_context}
        </chat_history>

        <instructions>
        1. Analyze the <user_query>.
        2. Determine if the answer is likely within the <uploaded_files> (Retriever), requires live internet (Research), or is a general greeting/theory (Direct_Chat).
        3. Extract the exact filename from the list if the user targets one.
        4. CRITICAL: If the user says "the image" or "the document" but does not name it, AND there are multiple files uploaded, output "all" to be safe.
        </instructions>

        <examples>
        User Query: "How does the cooling system work in the PDF I just gave you?"
        Thought: User mentions 'the PDF', refers to uploaded content.
        Result: {{"route_node": "Retriever", "specific_file": "all"}}

        User Query: "What is the stock price of Nvidia right now?"
        Thought: Requires real-time data not in static PDFs.
        Result: {{"route_node": "Research", "specific_file": "all"}}
        </examples>

        <user_query>
        {query}
        </user_query>""",
        input_variables=["query", "uploaded_files", "chat_context"]
    )
    prompt = await template.ainvoke({"query" : query , "uploaded_files" : filenames , "chat_context" : recent_history})
    output = await route_model.ainvoke(prompt)
    state["specific_file"] = output.specific_file
    # print(f"🧭 ROUTER DECISION: Route to '{output.route_node}' for file '{output.specific_file}'") 
    return {"route_node" : output.route_node}

def routing_condition(state : cragstate)->Literal["Retriever" , "Direct_Chat" , "Research"]:
    return state["route_node"]

async def retriever_node(state : cragstate )->dict:
    query = state["query"]
    specific_file = state.get("specific_file" , "all")
    if(not GLOBAL_VECTOR_STORE):
        return {"rel_docs"  : []}
    if specific_file not in STORE_FILENAMES and specific_file.lower().strip() != "all":
        print(f"⚠️ Router hallucinated file '{specific_file}'. Defaulting to 'all'.")
        specific_file = 'all'

    if(specific_file.lower().strip() != "all"):
        rel_docs = await GLOBAL_VECTOR_STORE.asimilarity_search(query ,k = 10,  filter = {"source" : specific_file})
    else:
        rel_docs = await GLOBAL_VECTOR_STORE.asimilarity_search(query ,  k = 10)

    retrieved_images = []
    for doc in rel_docs:
        if doc.metadata.get("type") == "image" and "doc_id" in doc.metadata:
            image = GLOBAL_IMAGE_STORE.get(doc.metadata["doc_id"])
            if image and image not in retrieved_images:
                retrieved_images.append(image)
    return {"rel_docs" : rel_docs , "rel_images" : retrieved_images}

    
class evaluator_schema(BaseModel):
    reasoning: str = Field(description="Step-by-step analysis of why this document matches or fails the query.") 
    Confidence_Score : float = Field(description="Score the document's utility based on the Grading Scale provided in the prompt.")
evaluator_model = model.with_structured_output(schema = evaluator_schema)

class image_evaluator_schema(BaseModel):
    Grade : Literal["CORRECT" , "INCORRECT"] = Field(description="Grading of the document relative to the user's query")
img_eval_model = model.with_structured_output(schema = image_evaluator_schema)

async def evaluator(state : cragstate)->dict:
    rel_docs = state.get("rel_docs" , [])
    query = state["query"]
    rel_images = state.get("rel_images" , [])

    template = PromptTemplate(
        template = """<system>
        You are an expert Retrieval Evaluator for a Corrective RAG (CRAG) system.
        Your only job is to evaluate if a retrieved document contains useful information to answer the user's query.
        </system>

        <objective>
        Analyze the document against the query. Explain your reasoning step-by-step, then assign a Confidence Score.
        </objective>

        <grading_scale>
        - 0.8 to 1.0 (CORRECT): The document contains a direct answer, a core definition, OR specific examples that ground the answer.
        - 0.3 to 0.79 (AMBIGUOUS): The document mentions relevant terms or concepts, but lacks actionable details to fully answer the query.
        - 0.0 to 0.29 (INCORRECT): The document is entirely unrelated, consists only of metadata, or is actively unhelpful.
        </grading_scale>

        <special_rules>
        - SUMMARY EXCEPTION: If the user query is broad (e.g., "summarize", "what is this report about"), ANY document containing actual file content is highly relevant. Score it >= 0.8.
        - PARTIAL MATCH: If a document answers even a small part of a multi-part question, it is at least AMBIGUOUS (>= 0.3), NOT INCORRECT.
        - IGNORE FORMATTING: Do not penalize documents for cut-off sentences or poor markdown parsing. Evaluate the underlying facts.
        </special_rules>

        <data_to_evaluate>
        [User_Query]: {query}

        [Document]: 
        {document}
        </data_to_evaluate>""",
        input_variables=["query", "document"]
    )

    evaluator_chain = template | evaluator_model
    batch_input = [{"query" : query , "document" : f"[Source File : {doc.metadata.get('source' , 'unknown')}] \n{doc.page_content}"} for doc in rel_docs]
    output = await evaluator_chain.abatch(batch_input)

    correct_docs = []
    ambigous_docs = []
    incorrect_docs = []
    for document , score in zip(rel_docs , output):
        if(score.Confidence_Score<0.3):
            incorrect_docs.append(document)
        elif(score.Confidence_Score>=0.3  and score.Confidence_Score<0.8):
            ambigous_docs.append(document)
        else:
            correct_docs.append(document)
    

    correct_images = []

    img_template_text = """<system>
        You are an expert Visual Retrieval Evaluator. 
        Look at the provided image.
        </system>
        
        <grading_scale>
        - CORRECT: The image depicts the primary subject of the user's query (e.g., it is a photo of the person/object they are asking about) OR it contains charts/text that help answer the query.
        - INCORRECT: The image is entirely unrelated noise.
        </grading_scale>
        
        <rules>
        You MUST respond with exactly one word: CORRECT or INCORRECT.
        </rules>"""
    batch_messages = []
    for img in rel_images:
        batch_messages.append([HumanMessage(
            content = [{
                "type" : "text",
                "text" : img_template_text + f"\n\n[User Query]: {query}"
            },
            {"type" : "image_url", "image_url" : {"url" : img}}]
        )])
    if(batch_messages):
        img_output = await img_eval_model.abatch(batch_messages)

        for img , grade in zip(rel_images , img_output):
            if grade.Grade.strip().upper() == "CORRECT":
                correct_images.append(img)
    return {"correct_images" : correct_images , "correct_docs" : correct_docs  , "ambigous_docs" : ambigous_docs , "incorrect_docs" : incorrect_docs}


def check_condition(state: cragstate)->Literal["Research" , "Refine"]:
    correct_docs = state.get("correct_docs" , [])
    # ambigous_docs = state.get("ambigous_docs" , [])
    correct_images = state.get("correct_images" ,[])

    if correct_docs or correct_images:
        return "Refine"
    
    return "Research"
    # if(not state.get("correct_docs" , []) and not state.get("ambigous_docs" , []) and not state.get("correct_images" ,[])):
    #     return "Research"
    # elif(not state.get("correct_docs" , []) and state.get("ambigous_docs" , [])):
    #     return "Research"
    # elif(state.get("correct_docs" , []) and not state.get("ambigous_docs" , [])):
    #     return "Refine"
    # else:
    #     return "Refine"


tool = TavilySearchResults(max_results = 5)
async def tavily_search(query : str):
    output = await tool.ainvoke({"query" : query})
    output_list = [Document(page_content = el.get("content" , "")) for el in output]
    return output_list



async def research(state : cragstate)->dict:
    query = state["query"]
    history = state["messages"]
    recent_history = "\n".join([f"{msg.type} : {msg.content}" for msg in history[-5 : ]] if history else "No previous history") 
    template = PromptTemplate(
    template="""<task>
    Convert the user's conversational intent into a 'Search Cluster' of 3 distinct queries to ensure 100% coverage.
    </task>

    User Topic: {query}
    Context: {chat_context}

    Output format:
    1. [Broad Search]
    2. [Technical/Deep-Dive Search]
    3. [Recent/News Search]

    Queries:""",
        input_variables=["chat_context" , "query"]
    )
    prompt = await template.ainvoke({"query" : query , "chat_context" : recent_history})
    output_res = await model.ainvoke(prompt)
    output = output_res.content.strip()
    web_results = await tavily_search(output)
    return {"research_docs" : web_results}


class refine_schema(BaseModel):
    keep : bool 
refine_model = model.with_structured_output(schema = refine_schema)


def break_into_sentences(text : str)->List[str]:
    text = re.sub(r"\s+" , " " ,text).strip()
    sentences = re.split(r"(?<=[.!?])\s+" , text)
    return sentences

async def refine(state : cragstate)->dict:
    query = state["query"]
    # correct_string = " ".join(doc.page_content for doc in state["correct_docs"]).strip()
    ambigous_string = " ".join(doc.page_content for doc in state.get("ambigous_docs" , [])).strip()
    research_string = " ".join(doc.page_content for doc in state.get("research_docs" , [])).strip()
    finalstring = ambigous_string + "\n" + research_string
    sentences = break_into_sentences(finalstring)
    batch_input = [{"query" : query , "sentence" : sentence} for sentence in sentences ]
    template = PromptTemplate(
        template = """You are a strict but helpful relevance filter.\n"
        "Your goal is to evaluate if a given sentence is useful for answering the specific question provided.\n\n"
        "RELEVANCE CRITERIA:\n"
        "1. Direct Answer: The sentence contains a partial or full answer.\n"
        "2. Context/Definition: The sentence defines a term or provides necessary background for the topic.\n"
        "3. Supporting Detail: The sentence provides examples, data, or evidence related to the question.\n\n"
        "Be generous: If the sentence has even a small chance of being useful, set keep=true.\n"
        "If the sentence is completely unrelated (e.g., page numbers, headers, or unrelated topics), set keep=false.\n"
        "Output ONLY JSON.\n
        Here is the query -> {query}\n
        Here is the Sentence -> {sentence}.""",
        input_variables=["query" , "sentence"]
    )
    refine_chain = template | refine_model
    output = await refine_chain.abatch(batch_input)
    refined_list = []
    for sentence , to_keep in zip(sentences , output):
        if(to_keep.keep):
            refined_list.append(sentence)
    return {"refined_list_sentences" : refined_list}


async def generate(state : cragstate)->dict:
    global GLOBAL_VECTOR_STORE
    history = state.get("messages" , [])

    if(len(history)>1):
        history = history[:-1]

    history = "\n".join([f"{el.type} : {el.content}" for el in history])
    query = state["query"]
    
    file_list_str = "\n".join([f"{i+1}. {filename}" for i,filename in enumerate(STORE_FILENAMES)]) if STORE_FILENAMES else "None"


    refined_sentences = state.get("refined_list_sentences" ,[])
    correct_docs = state.get("correct_docs" , [])
    correct_texts = [f"[From File: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}" for doc in correct_docs]
    correct_images = state.get("correct_images" , [])
    correct_string = "\n\n".join(correct_texts).strip()
    refined_string = " ".join(sentence for sentence in refined_sentences).strip()

    final_string = correct_string + "\n\n" + refined_string
    if not final_string.strip() and not correct_images:
        ans = "I couldn't find relevant information in the uploaded documents or through web search."
        return {
            "ans": ans,
            "messages": [("ai", ans)]
        }
    system_text = f"""<persona>
    You are a Senior Research Assistant.
    Your responses must be objective and grounded in the provided context and images.
    Do not claim that information has been verified when the available context does not support it.
    </persona>
    
    <uploaded_file_directory>
    {file_list_str}
    </uploaded_file_directory>

    <context>
    {final_string}
    </context>

    <rules>
    - If the user asks about a specific file (e.g., "the second file"), use the <uploaded_file_directory> to map it to the correct context.
    - If the <context> and images are insufficient, say "I cannot confirm this from your documents."
    - Never mention "According to the context". Just provide the answer.
    </rules>

    <user_query>
    {query}
    </user_query>"""
    content_payload = [{"type" : "text" , "text" : system_text}]
    for img in correct_images:
        content_payload.append({"type" : "image_url" , "image_url" : {"url" : img}})

    ans = await model.ainvoke([HumanMessage(content = content_payload)])
    return {"ans" : ans.content.strip() , "messages" : [ans]}

async def Direct_Chat(state: cragstate)->dict:
    output =await model.ainvoke(state["messages"])
    return {"messages" : [output]  , "ans" : output.content.strip()}

checkpoint = InMemorySaver()
graph = StateGraph(cragstate)
graph.add_node("Route_Node" , route_node)
graph.add_node("Retriever" , retriever_node)
graph.add_node("Evaluator" , evaluator)
graph.add_node("Research" , research)
graph.add_node("Refine" , refine)
graph.add_node("Generate" , generate)
graph.add_node("Direct_Chat" , Direct_Chat)
graph.add_edge(START , "Route_Node")
graph.add_conditional_edges("Route_Node" , routing_condition)
graph.add_edge("Retriever" , "Evaluator")
graph.add_conditional_edges("Evaluator" , check_condition)
graph.add_edge("Research" , "Refine")
graph.add_edge("Refine" , "Generate")
graph.add_edge("Generate" , END)
graph.add_edge("Direct_Chat" , END)
chatbot = graph.compile(checkpointer=checkpoint)

from fastapi import FastAPI, UploadFile, File
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
import tempfile
import os
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  #10 MB
app = FastAPI()

class ChatRequest(BaseModel):
    query : str = Field(description="The User's query")
    thread_id : str = Field(default = "session_1" , description="The thread_id of the current chat")

@app.post("/chat")
async def chat(request : ChatRequest):
    query = request.query
    thread_id = request.thread_id
    async def event_generator():
        async for event in chatbot.astream_events({"query" : query , "messages" : [("user" , query)]} , config = {"configurable" : {"thread_id" : thread_id}} ,version = "v2"):
            kind = event["event"]
            curr_node = event.get("metadata" , {}).get("langgraph_node")
            allowed_nodes = ["Generate", "Direct_Chat"]
            if kind == "on_chat_model_stream" and curr_node in allowed_nodes:
                content = event["data"]["chunk"].content
                if(content):
                    yield content
    return StreamingResponse(event_generator() , media_type="text/event-stream")

@app.post("/upload")
async def upload_documents(file : UploadFile = File(...)):
    filename = file.filename
    file_extension = Path(filename).suffix.lower() # .pdf
    filename = file.filename or ""
    file_extension = Path(filename).suffix.lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and image files are supported."
        )
    file_contents = await file.read(MAX_UPLOAD_SIZE + 1)
    if len(file_contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB limit."
        )
    clean_file_extension = "jpeg" if file_extension.lstrip('.') == "jpg" else file_extension.lstrip('.')
    with tempfile.NamedTemporaryFile(delete = False , suffix=file_extension) as tmp_file:
        tmp_file.write(file_contents)
        tmp_path = tmp_file.name
    try:
        if(clean_file_extension == "pdf"):
            await process_pdf(filepath = tmp_path , filename = filename)
        else:
            await process_image(filepath = tmp_path , filename = filename)
        return {"message" : f"Successfully Processed {filename}"}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        
    
 


