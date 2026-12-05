import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Verify that the API key exists
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from the .env file")

# Initialize the Groq chat model
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# Send a test question
question = "What is Retrieval-Augmented Generation (RAG)? Explain in three sentences."

response = llm.invoke(question)

# Display the response
print("Question:")
print(question)

print("\nModel Response:")
print(response.content)

print("\nGroq API connection successful!")