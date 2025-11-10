from setuptools import setup, find_packages

setup(
    name="medical_chatbot",
    version="0.1.0",
    author="Ikrame TAGGAA",
    author_email="taggaaikrame@gmail.com",
    description="A medical chatbot using LLM and FAISS",
    packages=find_packages(),
    python_requires='>=3.9',
    install_requires=[
        "langchain==0.3.26",
        "flask==3.1.1",
        "sentence-transformers==4.1.0",
        "pypdf==5.6.1",
        "python-dotenv==1.1.0",
        "faiss-cpu==1.7.4",
        "langchain-openai==0.3.24",
        "langchain-community==0.3.26"
    ],
)
