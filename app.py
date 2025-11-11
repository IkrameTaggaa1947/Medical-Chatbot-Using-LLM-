import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# Initialize the RAG system components
try:
    # Load API key
    openai_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openai_api_key:
        print("Warning: OPENROUTER_API_KEY not found in environment variables")
    
    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Load vector database
    vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    
    # Initialize retriever
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    
    # Initialize LLM
    llm = ChatOpenAI(
        model="deepseek/deepseek-chat",
        openai_api_key=openai_api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
        max_tokens=1000
    )
    
    # Create prompt template
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", """You are a knowledgeable medical assistant. Use the provided context to answer medical questions accurately and helpfully.

Context: {context}

Guidelines:
- Provide clear, evidence-based medical information
- Always recommend consulting healthcare professionals for diagnosis
- Be empathetic and professional
- If unsure, clearly state limitations
- Do not provide specific medical diagnoses or prescriptions"""),
        ("human", "{question}")
    ])
    
    # Create RAG chain
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    
    print("✅ Medical RAG system initialized successfully!")
    
except Exception as e:
    print(f" Error initializing RAG system: {e}")
    rag_chain = None

@app.route('/')
def index():
    """Render the main chat interface"""
    return render_template('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    try:
        if not rag_chain:
            return jsonify({
                'response': 'Sorry, the medical assistant is currently unavailable. Please try again later.',
                'success': False
            })
        
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({
                'response': 'Please enter a valid medical question.',
                'success': False
            })
        
        # Get response from RAG chain
        result = rag_chain.invoke({"query": user_message})
        
        return jsonify({
            'response': result["result"],
            'sources': len(result.get("source_documents", [])),
            'success': True
        })
        
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        return jsonify({
            'response': 'Sorry, I encountered an error processing your request. Please try again.',
            'success': False
        })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy' if rag_chain else 'degraded',
        'service': 'Medical Chatbot API',
        'version': '1.0.0',
        'rag_system': 'available' if rag_chain else 'unavailable'
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Page not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Ensure required directories exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)
    
    print(" Starting Medical Chatbot Flask Application...")
    print(" Access the application at: http://localhost:5000")
    
    # Run the Flask app
    app.run(host="0.0.0.0", port=5000, debug=True)
