# DocuMind AI – Intelligent Document RAG Assistant

DocuMind AI is an AI-powered document intelligence application that enables users to upload documents, automatically process their content, and interact with them through a conversational interface.

The system uses Retrieval-Augmented Generation (RAG) to retrieve relevant document context and generate context-aware answers to user questions. 

## Features

- Upload and process documents through a web interface
- Automatic document summarization
- Conversational question answering
- Retrieval-Augmented Generation (RAG)
- Semantic document retrieval
- Context-aware responses based on uploaded documents
- Source references for generated answers
- ChatGPT-style conversational interface
- Document processing and management using Databricks
- Web application deployment using Databricks Apps

## Tech Stack

- Python
- Databricks
- Retrieval-Augmented Generation (RAG)
- Streamlit

## Project Architecture

1. Users upload documents through the Streamlit web interface.
2. The application extracts and processes document content.
3. Documents are divided into smaller chunks for retrieval.
4. Relevant document context is retrieved based on the user's question.
5. The retrieved context is provided to the language model.
6. The application generates a context-aware response.
7. The answer and relevant source references are displayed in the conversational interface.

## Project Structure

    documind_ai_app/
    ├── app.py
    ├── backend.py
    ├── app.yaml
    ├── requirements.txt
    └── README.md

## Running the Application

Install the required dependencies:

    pip install -r requirements.txt

Run the Streamlit application:

    streamlit run app.py
    
## Deployment

The application is deployed using Databricks Apps.

The project uses Databricks for document processing, application deployment, and backend integration.

## Future Improvements

- Support additional document formats
- Improve retrieval and answer quality
- Add multi-document conversations
- Add user authentication and document history
- Improve document citation and source highlighting

## Author

K. S. Mithilesh

B.Tech Artificial Intelligence and Machine Learning  
R.M.D. Engineering College
