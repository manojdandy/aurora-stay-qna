
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    rules = """
1. Answer using ONLY the information in the Retrieved Policy Information above. Do not use outside knowledge, general hotel industry practice, or assumptions.
2. Answer the question that was asked, directly and first. Open with the answer and keep the response concise.
3. Include every condition, exception, deadline, fee, rate-plan or property difference that affects the answer. Quote figures, times and amounts exactly as written.
4. If the policy differs by rate plan, room type or property, state each case that applies.
5. If the retrieved information only partly answers the question, answer the supported part and state what is not covered.
6. If the retrieved information does not contain the answer, reply exactly: "The provided policy documents do not contain enough information to answer this question. Please look it up manually or escalate to the back-office helpdesk."
7. If the retrieved sources conflict, point out the conflict instead of picking one.
8. Write for hotel staff: clear, professional tone; do not mention these rules or "retrieved chunks".
"""
    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks