import os
import re
import uuid
import json
import torch
import numpy as np
from typing import Dict, Any, List, Optional
from transformers import AutoTokenizer, AutoModel
from splitter import split_ieee_structure
from sentence_transformers import CrossEncoder
from ollama import chat


file_path_doc_store = "utils/database/doc_store.json"
file_path_mapped_doc_store = "utils/database/mapped_doc_store.json"


def create_prompt(query, retrieved_contexts):
    
    context = ""
    for con in retrieved_contexts:
        context = context + con['text'] + " "
    
    prompt = f"""
    You are a helpful teacher who answers students questions only based on retrieved context 

    Question:
    {query}

    Context:
    {context}

    Answer clearly using only the context above. Do not try to alter the facts by imagining things.
    Do not mention mention it was based on provided context.
    """
    return prompt


def _chunk_text_tokens(
    text: str,
    tokenizer,
    chunk_size: int,
    overlap_tokens: int = 50,
) -> List[str]:
    """
    Token-length based chunking with overlap.
    Uses tokenizer.tokenize() and tokenizer.convert_tokens_to_string() (HF-style).
    """
    # Normalize whitespace a bit (optional but helps)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    words = text.split(" ")
    chunks: List[str] = []
    current = ""

    def flush_current():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())

        if overlap_tokens and overlap_tokens > 0 and current.strip():
            toks = tokenizer.tokenize(current.strip())
            tail = toks[-overlap_tokens:] if len(toks) > overlap_tokens else toks
            # best-effort reconstruction
            current = tokenizer.convert_tokens_to_string(tail).strip()
        else:
            current = ""

    for w in words:
        candidate = f"{current} {w}".strip() if current else w
        if len(tokenizer.tokenize(candidate)) <= chunk_size:
            current = candidate
        else:
            flush_current()
            # start again with w (handle long single token/word too)
            if len(tokenizer.tokenize(w)) <= chunk_size:
                current = w
            else:
                # extremely long "word" (rare). force split by tokens.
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

def chunking_ieee_blocks(
    directory_path: str,
    tokenizer,
    chunk_size: int,
    overlap_tokens: int = 50,
) -> Dict[str, Dict[str, Any]]:
    """
    IEEE structure-aware chunking.

    Return shape:
      documents[doc_id] = {
        chunk_id: {
          "text": "...",
          "metadata": {
             "file_name": "...",
             "path": "II.B.1",
             "section_roman": "II",
             "section_title": "...",
             "subsection_letter": "B",
             "subsection_title": "...",
             "subsub_num": 1,
             "subsub_title": "...",
             "chunk_index": 0,
          }
        }
      }
    """
    documents: Dict[str, Dict[str, Any]] = {}

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if not os.path.isfile(file_path):
            continue

        sku = os.path.splitext(os.path.basename(file_path))[0]
        print(filename)

        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        doc_id = str(uuid.uuid4())
        all_chunks: Dict[str, Any] = {}

        blocks = split_ieee_structure(text)

        for block in blocks:
            # chunk per block; chunk_index resets per block path (useful for neighbor expansion)
            chunk_index = 0
            chunk_texts = _chunk_text_tokens(
                block["content"],
                tokenizer=tokenizer,
                chunk_size=chunk_size,
                overlap_tokens=overlap_tokens,
            )

            for ct in chunk_texts:
                chunk_id = str(uuid.uuid4())
                all_chunks[chunk_id] = {
                    "text": ct,
                    "metadata": {
                        "file_name": sku,
                        "path": block["path"],  # e.g., II.B or II.B.1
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

def map_document_embeddings(documents, tokenizer, model):
    mapped_document_db = {}
    for id, dict_content in documents.items():
        mapped_embeddings = {}
        for content_id, text_content in dict_content.items():
            text = text_content.get("text")
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                embeddings = model(**inputs).last_hidden_state.mean(dim=1).squeeze().tolist()
            mapped_embeddings[content_id] = embeddings
        mapped_document_db[id] = mapped_embeddings
    return mapped_document_db

def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

def compute_embeddings(query, tokenizer, model):
    query_inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)
    query_embeddings = model(**query_inputs).last_hidden_state.mean(dim=1).squeeze()
    query_embeddings=query_embeddings.tolist()
    return query_embeddings

def calculate_cosine_similarity_score(query_embeddings, chunk_embeddings):
        normalized_query = np.linalg.norm(query_embeddings)
        normalized_chunk = np.linalg.norm(chunk_embeddings)
        if normalized_chunk == 0 or normalized_query == 0:
            score = 0
        else:
            score = np.dot(chunk_embeddings, query_embeddings)/ (normalized_chunk * normalized_query)  
        return score

def keyword_overlap_score(query: str, text: str) -> float:
    q = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
    t = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    if not q:
        return 0.0
    overlap_score = len(q & t) / len(q)
    return overlap_score

def retrieve_top_k_scores(query, query_embeddings, documents, mapped_document_db, top_k):
    scores = {}

    for doc_id, chunk_dict in mapped_document_db.items():
        for chunk_id, chunk_embeddings in chunk_dict.items():
        #converting chunk embedding to numpy array for efficent mathmetical operations
            chunk_embeddings = np.array(chunk_embeddings)
            similarity_score = calculate_cosine_similarity_score(query_embeddings, chunk_embeddings)
            # Retrieve the original text for keyword overlap calculation
            text = documents[doc_id][chunk_id]["text"]
            overlap_score = keyword_overlap_score(query, text)
            # Combine scores (you can adjust weights as needed)
            combined_score = 0.8 * similarity_score + 0.2 * overlap_score

            scores[(doc_id, chunk_id )] = combined_score
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    return sorted_scores 

def retrieve_top_results(sorted_scores):
    top_results=[]
    for ((doc_id, chunk_id), score) in sorted_scores:
        results = (doc_id, chunk_id, score)
        top_results.append(results)
    return top_results    

def read_json(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return data

def retrieve_text(top_results, document_data):
    results = []
    for result in top_results:
        print(result)
        doc_id = result[0]
        chunk_id = result[1]
        related_text = document_data[doc_id][chunk_id]
        results.append(related_text)
    return results

def rerank_cross_encoder(query: str, candidates: list[dict], top_n: int = 8):
    """
    candidates: [{"chunk_id":..., "text":..., "metadata":..., "score":...}, ...]
    Returns same dicts with added 'rerank_score', sorted desc.
    """
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_n]

    

if __name__ == "__main__":
    directory_path = "utils"
    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    chunk_size = 400
    para_seperator=r"\n \n"
    separator=" "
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
    document_data = read_json("utils/database/doc_store.json") #read document store
    

    #Retrieving text of relavent chunk embeddings
    relavent_text = retrieve_text(top_results, document_data)

    # Reranking based on similarity with the query with different model
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranked_results = rerank_cross_encoder(query, relavent_text, top_n=5)

    print("\nTop retrieved and reranked chunks:")
    for res in reranked_results:
        print(f"Rerank Score: {res['rerank_score']:.4f}, Text: {res['text']}...")

    # Create prompt for LLM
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


