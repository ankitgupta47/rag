import os
import re
import uuid
import json
import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from transformers import AutoTokenizer, AutoModel
from splitter import split_ieee_structure
from sentence_transformers import CrossEncoder
from ollama import chat

file_path_doc_store = "vector_based/database/doc_store.json"
file_path_mapped_doc_store = "vector_based/database/mapped_doc_store.json"

def create_prompt(query: str, retrieved_contexts: List[Dict[str, Any]]) -> str:
    """Create a prompt for the LLM based on the query and retrieved contexts."""
    context = " ".join(con['text'] for con in retrieved_contexts)
    return f"""
    You are a helpful teacher who answers students questions only based on retrieved context.

    Question:
    {query}

    Context:
    {context}

    Answer clearly using only the context above. Do not try to alter the facts by imagining things.
    Do not mention it was based on provided context.
    """

def _chunk_text_tokens(text: str, tokenizer, chunk_size: int, overlap_tokens: int = 50) -> List[str]:
    """Token-length based chunking with overlap."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    words = text.split(" ")
    chunks = []
    current = ""

    def flush_current():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        if overlap_tokens > 0 and current.strip():
            toks = tokenizer.tokenize(current.strip())[-overlap_tokens:]
            current = tokenizer.convert_tokens_to_string(toks).strip()
        else:
            current = ""

    for w in words:
        candidate = f"{current} {w}".strip() if current else w
        if len(tokenizer.tokenize(candidate)) <= chunk_size:
            current = candidate
        else:
            flush_current()
            if len(tokenizer.tokenize(w)) <= chunk_size:
                current = w
            else:
                toks = tokenizer.tokenize(w)
                start = 0
                while start < len(toks):
                    end = min(start + chunk_size, len(toks))
                    piece = tokenizer.convert_tokens_to_string(toks[start:end]).strip()
                    if piece:
                        chunks.append(piece)
                    start = end
                current = ""

    if current.strip():
        chunks.append(current.strip())

    return chunks

def chunking_ieee_blocks(directory_path: str, tokenizer, chunk_size: int, overlap_tokens: int = 50) -> Dict[str, Dict[str, Any]]:
    """IEEE structure-aware chunking of text."""
    documents = {}

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if not os.path.isfile(file_path):
            continue

        sku = os.path.splitext(os.path.basename(file_path))[0]
        print(filename)

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        doc_id = str(uuid.uuid4())
        all_chunks = {}

        blocks = split_ieee_structure(text)

        for block in blocks:
            chunk_index = 0
            chunk_texts = _chunk_text_tokens(block["content"], tokenizer, chunk_size, overlap_tokens)
            for ct in chunk_texts:
                chunk_id = str(uuid.uuid4())
                all_chunks[chunk_id] = {
                    "text": ct,
                    "metadata": {
                        "file_name": sku,
                        "path": block["path"],
                        "section_roman": block["section_roman"],
                        "section_title": block["section_title"],
                        "subsection_letter": block["subsection_letter"],
                        "subsection_title": block["subsection_title"],
                        "subsub_num": block["subsub_num"],
                        "subsub_title": block["subsub_title"],
                        "chunk_index": chunk_index,
                    },
                }
                chunk_index += 1

        documents[doc_id] = all_chunks

    return documents

def map_document_embeddings(documents: Dict[str, Dict[str, Any]], tokenizer, model) -> Dict[str, Dict[str, List[float]]]:
    """Map document embeddings."""
    mapped_document_db = {}
    for doc_id, dict_content in documents.items():
        mapped_embeddings = {}
        for content_id, text_content in dict_content.items():
            text = text_content.get("text")
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                embeddings = model(**inputs).last_hidden_state.mean(dim=1).squeeze().tolist()
            mapped_embeddings[content_id] = embeddings
        mapped_document_db[doc_id] = mapped_embeddings
    return mapped_document_db

def save_json(path: str, data: Any):
    """Save data to a JSON file."""
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

def compute_embeddings(query: str, tokenizer, model) -> List[float]:
    """Compute embeddings for the query."""
    query_inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)
    query_embeddings = model(**query_inputs).last_hidden_state.mean(dim=1).squeeze().tolist()
    return query_embeddings

def calculate_cosine_similarity_score(query_embeddings: List[float], chunk_embeddings: List[float]) -> float:
    """Calculate cosine similarity score between query and chunk embeddings."""
    normalized_query = np.linalg.norm(query_embeddings)
    normalized_chunk = np.linalg.norm(chunk_embeddings)
    if normalized_chunk == 0 or normalized_query == 0:
        return 0.0
    return np.dot(chunk_embeddings, query_embeddings) / (normalized_chunk * normalized_query)

def keyword_overlap_score(query: str, text: str) -> float:
    """Calculate keyword overlap score between query and text."""
    q = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
    t = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    if not q:
        return 0.0
    return len(q & t) / len(q)

def retrieve_top_k_scores(query: str, query_embeddings: List[float], documents: Dict[str, Dict[str, Any]], mapped_document_db: Dict[str, Dict[str, List[float]]], top_k: int) -> List[Tuple[Tuple[str, str], float]]:
    """Retrieve top k scores based on similarity and keyword overlap."""
    scores = {}
    for doc_id, chunk_dict in mapped_document_db.items():
        for chunk_id, chunk_embeddings in chunk_dict.items():
            chunk_embeddings = np.array(chunk_embeddings)
            similarity_score = calculate_cosine_similarity_score(query_embeddings, chunk_embeddings)
            text = documents[doc_id][chunk_id]["text"]
            overlap_score = keyword_overlap_score(query, text)
            combined_score = 0.8 * similarity_score + 0.2 * overlap_score
            scores[(doc_id, chunk_id)] = combined_score
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return sorted_scores

def retrieve_top_results(sorted_scores: List[Tuple[Tuple[str, str], float]]) -> List[Tuple[str, str, float]]:
    """Retrieve top results from sorted scores."""
    top_results = [(doc_id, chunk_id, score) for (doc_id, chunk_id), score in sorted_scores]
    return top_results

def read_json(path: str) -> Any:
    """Read JSON data from a file."""
    with open(path, 'r') as f:
        data = json.load(f)
    return data

def retrieve_text(top_results: List[Tuple[str, str, float]], documents: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Retrieve text based on top results."""
    results = [documents[doc_id][chunk_id] for doc_id, chunk_id, _ in top_results]
    return results

def rerank_cross_encoder(query: str, candidates: List[Dict[str, Any]], top_n: int = 8) -> List[Dict[str, Any]]:
    """Rerank candidates based on cross-encoder scores."""
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_n]

if __name__ == "__main__":
    directory_path = "vector_based/documents"
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    chunk_size = 400
    top_k = 10

    documents = chunking_ieee_blocks(directory_path, tokenizer, chunk_size, overlap_tokens=50)
    save_json(file_path_doc_store, documents) 
    print("Chunking completed and saved to JSON.")

    mapped_document_db = map_document_embeddings(documents, tokenizer, model)
    save_json(file_path_mapped_doc_store, mapped_document_db)

    query = "Which strategy is recommended in the paper and why?"
    query_embeddings = compute_embeddings(query, tokenizer, model)
    sorted_scores = retrieve_top_k_scores(query, query_embeddings, documents, mapped_document_db, top_k)

    top_results = retrieve_top_results(sorted_scores)
    document_data = read_json("vector_based/database/doc_store.json") #read document store
    
    relavent_text = retrieve_text(top_results, document_data)

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranked_results = rerank_cross_encoder(query, relavent_text, top_n=5)

    prompt = create_prompt(query, reranked_results)
    response = chat(
        model="qwen3:8b",
        messages=[{"role": "user", "content": prompt}],
        options={
                "num_gpu": 1,
                "num_ctx": 4096,
                "temperature": 0.2
                })

    print("\n--------------------------------------------------------------------------\n")
    print(response.message.content)
    print("----------------------------------------------------------------------------\n")