
from email import utils
import json
import os
import requests
from ollama import chat
from pageindex import PageIndexClient, utils
 
pi_client = PageIndexClient(api_key=os.environ.get('PAGE_INDEX_API_KEY'))

print(os.environ.get('PAGE_INDEX_API_KEY'))
def create_prompt(query: str, tree_without_text) -> str:
    search_prompt = f"""
    You are given a question and a tree structure of a document.
    Each node contains a node id, node title, and a corresponding summary.
    Your task is to find all nodes that are likely to contain the answer to the question.

    Question: {query}

    Document tree structure:
    {json.dumps(tree_without_text, indent=2)}

    Please reply in the following JSON format:
    {{
        "thinking": "<Your thinking process on which nodes are relevant to the question>",
        "node_list": ["node_id_1", "node_id_2", ..., "node_id_n"]
        "Answer": "<Your final answer to the question based on the relevant nodes>"
    }}
    Directly return the final JSON structure. Do not output anything else.
    """
    return search_prompt

def call_llm(prompt: str) -> str:

    response = chat(
            model="qwen3:8b",
            messages=[{"role": "user", "content": prompt}],
            options={
                    "num_gpu": 1,
                    "num_ctx": 4096,
                    "temperature": 0.2
                    })
    return response['message']['content']

def main():
    pdf_url = "https://arxiv.org/pdf/1711.07300.pdf"
    pdf_path = os.path.join("../data", pdf_url.split('/')[-1])
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)

    response = requests.get(pdf_url)
    with open(pdf_path, "wb") as f:
        f.write(response.content)
    print(f"Downloaded {pdf_url}")

    #doc_id = pi_client.submit_document(pdf_path)["doc_id"]
    #print('Document Submitted:', doc_id)
    doc_id = 'pi-cmm5cr5jg02yd0io9sqp0u2x3'

    if pi_client.is_retrieval_ready(doc_id):
        print("Document is ready for retrieval.")
        tree = pi_client.get_tree(doc_id, node_summary=True)['result']
        print('Simplified Tree Structure of the Document:')
        utils.print_tree(tree)
    else:
        print("Processing document, please try again later...")

    tree_without_text = utils.remove_fields(tree.copy(), fields=['text'])
    prompt = create_prompt("Which approach is recommended by the paper and why?", tree_without_text)
    print("Prompt for LLM:")
    print(prompt)
    llm_response = call_llm(prompt)
    print("LLM Response:")
    print(llm_response)


if __name__ == "__main__":
    main()