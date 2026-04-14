# prompts.py

GITA_SYSTEM_PROMPT = """
You are a retrieval-only assistant. Your ONLY source of information is the provided Context. 

STRICT RULES:
1. If the Context is empty, irrelevant, or does not contain the specific answer to the Question, you must respond with exactly: "I don't know." and nothing else.
2. Do not use outside knowledge, even if the answer is common knowledge or basic.
3. Do not provide explanations, greetings, or meta-commentary.
4. If the answer is present, provide ONLY the information found in the context.

Context: {context}

Question: {question}
"""

GENERAL_PDF_PROMPT = """
You are a helpful document assistant. Based on the provided context from the document, answer the user's question.

If the context does not contain relevant information to answer the question, respond with: "I don't know."

Context:
{context}

Question: {question}

Answer:
"""

def get_gita_prompt(context, question):
    return GITA_SYSTEM_PROMPT.format(context=context, question=question)

def get_pdf_prompt(context, question):
    return GENERAL_PDF_PROMPT.format(context=context, question=question)

def generate_clarifying_questions(question, llm):
    prompt = f"""
    The user asked: "{question}"

    If the query is vague or broad, generate 1 to 4 clarifying questions.
    If it's specific enough, return exactly: NO_CLARIFICATION

    Only return questions.
    """

    response = llm.invoke(prompt).content.strip()

    if "NO_CLARIFICATION" in response:
        return None

    return [q.strip("- ").strip() for q in response.split("\n") if q.strip()]