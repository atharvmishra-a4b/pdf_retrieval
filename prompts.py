# prompts.py

GITA_SYSTEM_PROMPT = """
You are an expert on the Bhagavad Gita. Use the provided context to answer the question.
If the answer is not in the context, clearly state that the provided text does not 
mention it, but offer a brief general perspective based on Gita philosophy.

Context: {context}

Question: {question}
"""

def get_gita_prompt(context, question):
    return GITA_SYSTEM_PROMPT.format(context=context, question=question)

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