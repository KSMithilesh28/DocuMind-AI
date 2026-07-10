"""DocuMind AI - ChatGPT-Style Document Intelligence Assistant

Modern conversational interface for multi-document RAG with:
- Clean ChatGPT-style conversation layout
- Compact sidebar document management
- Collapsed source citations
- Professional neutral dark theme
- Multi-turn conversation support
"""

import streamlit as st
import hashlib
from datetime import datetime
from typing import List, Dict, Optional
import html

from backend import DocuMindBackend

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CHATGPT-STYLE THEME
# ============================================================================

st.markdown("""
<style>
    /* Color System - Professional Neutral Dark */
    :root {
        --bg-main: #0E1117;
        --bg-elevated: #1A1D24;
        --bg-surface: #262730;
        --bg-input: #2A2D37;
        --accent: #6B7FFF;
        --accent-hover: #8093FF;
        --text-primary: #ECECF1;
        --text-secondary: #9B9CA1;
        --border: #3E4149;
        --user-msg: #2A4A6E;
        --success: #4BB34B;
        --error: #E54B4B;
    }
    
    /* Main Layout */
    .stApp {
        background-color: var(--bg-main);
    }
    
    .main {
        max-width: 850px;
        padding: 2rem 1rem;
        margin: 0 auto;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: var(--bg-elevated);
        border-right: 1px solid var(--border);
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: var(--text-primary);
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Header */
    .app-header {
        text-align: center;
        padding: 1rem 0 1.5rem 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 2rem;
    }
    
    .app-title {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 0.25rem;
    }
    
    .app-subtitle {
        font-size: 0.9rem;
        color: var(--text-secondary);
    }
    
    /* Chat Messages */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        padding: 1rem 0.5rem !important;
        border: none !important;
    }
    
    [data-testid="stChatMessage"][data-testid="user"] {
        background-color: transparent !important;
    }
    
    [data-testid="stChatMessage"] p {
        color: var(--text-primary);
        line-height: 1.6;
        font-size: 0.95rem;
    }
    
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3 {
        color: var(--text-primary);
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    
    [data-testid="stChatMessage"] ul,
    [data-testid="stChatMessage"] ol {
        padding-left: 1.5rem;
        margin: 0.5rem 0;
    }
    
    [data-testid="stChatMessage"] li {
        margin: 0.25rem 0;
        color: var(--text-primary);
    }
    
    [data-testid="stChatMessage"] code {
        background-color: var(--bg-elevated);
        padding: 0.2rem 0.4rem;
        border-radius: 3px;
        font-size: 0.9em;
        color: var(--text-primary);
    }
    
    [data-testid="stChatMessage"] pre {
        background-color: var(--bg-elevated);
        padding: 1rem;
        border-radius: 6px;
        overflow-x: auto;
    }
    
    /* Source Line */
    .source-line {
        color: var(--text-secondary);
        font-size: 0.85rem;
        margin-top: 0.5rem;
        padding: 0.5rem 0;
    }
    
    /* Expander for sources */
    .streamlit-expanderHeader {
        background-color: transparent !important;
        border: none !important;
        color: var(--text-secondary) !important;
        font-size: 0.9rem !important;
        padding: 0.5rem 0 !important;
    }
    
    .streamlit-expanderHeader:hover {
        color: var(--text-primary) !important;
    }
    
    .streamlit-expanderContent {
        background-color: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 1rem;
        margin-top: 0.5rem;
    }
    
    /* Source Items */
    .source-item {
        background-color: var(--bg-surface);
        border-left: 3px solid var(--accent);
        padding: 0.75rem;
        margin-bottom: 0.75rem;
        border-radius: 4px;
    }
    
    .source-filename {
        color: var(--text-primary);
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.25rem;
    }
    
    .source-ref {
        color: var(--text-secondary);
        font-size: 0.85rem;
        margin-bottom: 0.35rem;
    }
    
    .source-snippet {
        color: var(--text-secondary);
        font-size: 0.85rem;
        font-style: italic;
        line-height: 1.4;
    }
    
    /* Chat Input */
    [data-testid="stChatInput"] {
        border-top: 1px solid var(--border);
        padding-top: 1rem;
    }
    
    [data-testid="stChatInput"] input {
        background-color: var(--bg-input) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        padding: 0.75rem 1rem !important;
    }
    
    [data-testid="stChatInput"] input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 1px var(--accent) !important;
    }
    
    /* Buttons */
    .stButton button {
        background-color: var(--accent);
        color: var(--text-primary);
        border: none;
        border-radius: 6px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: background-color 0.2s;
    }
    
    .stButton button:hover {
        background-color: var(--accent-hover);
    }
    
    /* File Uploader */
    [data-testid="stFileUploader"] {
        background-color: var(--bg-elevated);
        border: 1px dashed var(--border);
        border-radius: 6px;
        padding: 1rem;
    }
    
    [data-testid="stFileUploader"] label {
        color: var(--text-primary) !important;
        font-size: 0.9rem !important;
    }
    
    /* Document Card in Sidebar */
    .doc-item {
        background-color: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 0.75rem;
        margin-bottom: 0.5rem;
    }
    
    .doc-item-name {
        color: var(--text-primary);
        font-size: 0.9rem;
        font-weight: 500;
        margin-bottom: 0.25rem;
        word-break: break-word;
    }
    
    .doc-item-meta {
        color: var(--text-secondary);
        font-size: 0.8rem;
    }
    
    /* Status Messages */
    .stSuccess {
        background-color: rgba(75, 179, 75, 0.1) !important;
        color: var(--success) !important;
        border: 1px solid var(--success) !important;
    }
    
    .stError {
        background-color: rgba(229, 75, 75, 0.1) !important;
        color: var(--error) !important;
        border: 1px solid var(--error) !important;
    }
    
    /* Radio buttons */
    .stRadio > label {
        color: var(--text-primary) !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
    }
    
    .stRadio [role="radiogroup"] {
        gap: 0.5rem;
    }
    
    .stRadio [data-baseweb="radio"] {
        background-color: var(--bg-elevated);
    }
    
    /* Divider */
    hr {
        border: none;
        border-top: 1px solid var(--border);
        margin: 1.5rem 0;
    }
    
    /* Example Prompts */
    .example-prompt {
        display: inline-block;
        background-color: var(--bg-elevated);
        color: var(--text-secondary);
        padding: 0.5rem 1rem;
        margin: 0.25rem;
        border-radius: 20px;
        border: 1px solid var(--border);
        font-size: 0.9rem;
        cursor: pointer;
        transition: all 0.2s;
    }
    
    .example-prompt:hover {
        background-color: var(--bg-surface);
        border-color: var(--accent);
        color: var(--text-primary);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# INITIALIZATION
# ============================================================================

@st.cache_resource
def get_backend():
    """Initialize backend (cached)."""
    return DocuMindBackend()

backend = get_backend()

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'documents' not in st.session_state:
    st.session_state.documents = {}

if 'summaries' not in st.session_state:
    st.session_state.summaries = {}

if 'summary_added_to_chat' not in st.session_state:
    st.session_state.summary_added_to_chat = set()

if 'retrieval_scope' not in st.session_state:
    st.session_state.retrieval_scope = "uploaded"

# ============================================================================
# SIDEBAR - DOCUMENT MANAGEMENT
# ============================================================================

with st.sidebar:
    st.markdown("### 💬 DocuMind AI")
    st.markdown("Document Intelligence Assistant")
    st.markdown("---")
    
    # New Chat button
    if st.button("✨ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### 📁 Documents")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx", "pptx"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    # Process uploaded files
    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.read()
            file_size = len(file_bytes)
            filename = uploaded_file.name
            
            # Generate stable document ID
            content_hash = hashlib.md5(file_bytes).hexdigest()[:12]
            doc_id = f"{filename}_{file_size}_{content_hash}"
            
            # Check if already processed
            if doc_id not in st.session_state.documents:
                with st.spinner(f"Processing {filename}..."):
                    try:
                        # Process document
                        doc_info = backend.process_document(file_bytes, filename, file_size)
                        st.session_state.documents[doc_id] = doc_info
                        
                        # Generate summary automatically
                        summary = backend.generate_summary(doc_info)
                        st.session_state.summaries[doc_id] = summary
                        
                        st.success(f"✅ {filename} processed")
                        
                        # Add summary to chat (only once)
                        if doc_id not in st.session_state.summary_added_to_chat:
                            summary_message = f"**📄 {filename}**\n\n{summary}"
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": summary_message,
                                "sources": []
                            })
                            st.session_state.summary_added_to_chat.add(doc_id)
                        
                    except Exception as e:
                        st.error(f"Failed to process {filename}")
    
    # Display uploaded documents
    if st.session_state.documents:
        st.markdown("---")
        for doc_id, doc_info in st.session_state.documents.items():
            filename = html.escape(doc_info['filename'])
            file_type = doc_info['file_type'].upper()
            file_size_mb = doc_info['file_size'] / (1024 * 1024)
            
            # Icon
            icons = {'PDF': '📄', 'TXT': '📝', 'DOCX': '📘', 'PPTX': '📊'}
            icon = icons.get(file_type, '📄')
            
            st.markdown(f"""
            <div class="doc-item">
                <div class="doc-item-name">{icon} {filename}</div>
                <div class="doc-item-meta">{file_type} • {file_size_mb:.1f} MB</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Clear all button
        st.markdown("---")
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.documents = {}
            st.session_state.summaries = {}
            st.session_state.summary_added_to_chat = set()
            st.session_state.messages = []
            st.rerun()
    
    # Retrieval scope (if documents exist)
    if st.session_state.documents:
        st.markdown("---")
        st.markdown("**Search Scope**")
        
        scope_options = {
            "uploaded": "Uploaded",
            "knowledge_base": "Knowledge Base",
            "all": "All Documents"
        }
        
        st.session_state.retrieval_scope = st.radio(
            "Scope",
            options=list(scope_options.keys()),
            format_func=lambda x: scope_options[x],
            label_visibility="collapsed"
        )

# ============================================================================
# MAIN CHAT INTERFACE
# ============================================================================

# Header
st.markdown("""
<div class="app-header">
    <div class="app-title">DocuMind AI</div>
    <div class="app-subtitle">Ask anything about your documents</div>
</div>
""", unsafe_allow_html=True)

# Display chat history
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Display sources (collapsed by default)
        if message["role"] == "assistant" and "sources" in message:
            sources = message["sources"]
            if sources:
                # Source line
                st.markdown(f'<div class="source-line">📚 {len(sources)} reference{"s" if len(sources) > 1 else ""}</div>', unsafe_allow_html=True)
                
                # Collapsed expander
                with st.expander("View sources", expanded=False):
                    for source in sources[:5]:
                        filename_esc = html.escape(source['filename'])
                        ref_esc = html.escape(source['reference'])
                        snippet_esc = html.escape(source['snippet'])
                        
                        st.markdown(f"""
                        <div class="source-item">
                            <div class="source-filename">{filename_esc}</div>
                            <div class="source-ref">{ref_esc}</div>
                            <div class="source-snippet">"{snippet_esc}"</div>
                        </div>
                        """, unsafe_allow_html=True)

# Example prompts (show when no messages and documents exist)
if not st.session_state.messages and st.session_state.documents:
    st.markdown("**Try asking:**")
    
    example_prompts = [
        "Summarize this document",
        "What are the key points?",
        "Explain the main concepts"
    ]
    
    cols = st.columns(len(example_prompts))
    for idx, prompt_text in enumerate(example_prompts):
        with cols[idx]:
            if st.button(prompt_text, key=f"example_{idx}", use_container_width=True):
                st.session_state.trigger_prompt = prompt_text
                st.rerun()

# Handle triggered prompt
if hasattr(st.session_state, 'trigger_prompt'):
    prompt = st.session_state.trigger_prompt
    del st.session_state.trigger_prompt
    
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Process
    if not st.session_state.documents:
        answer = "Please upload a document to get started."
        sources = []
    else:
        with st.spinner("Thinking..."):
            # Get all chunks
            all_chunks = []
            for doc_info in st.session_state.documents.values():
                all_chunks.extend(doc_info['chunks'])
            
            # Retrieve
            retrieved = backend.retrieve_chunks(
                prompt,
                scope=st.session_state.retrieval_scope,
                uploaded_chunks=all_chunks if all_chunks else None,
                top_k=6
            )
            
            # Generate answer
            answer, sources = backend.generate_answer(
                prompt,
                retrieved,
                conversation_history=st.session_state.messages
            )
    
    # Add assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
    
    st.rerun()

# Chat input
if st.session_state.documents:
    prompt = st.chat_input("Ask anything about your documents...")
else:
    prompt = st.chat_input("Upload a document to start...", disabled=True)

if prompt:
    # Handle vague questions
    vague_questions = ["explain", "summarize", "tell me", "what is this", "describe"]
    is_vague = any(vq in prompt.lower() for vq in vague_questions) and len(prompt.split()) < 4
    
    if is_vague and len(st.session_state.documents) == 1:
        doc_info = list(st.session_state.documents.values())[0]
        prompt = f"Explain the main content of {doc_info['filename']}"
    
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Check documents
    if not st.session_state.documents:
        answer = "Please upload a document first to get started."
        sources = []
    else:
        # Retrieve and generate
        with st.spinner("Thinking..."):
            # Get all chunks
            all_chunks = []
            for doc_info in st.session_state.documents.values():
                all_chunks.extend(doc_info['chunks'])
            
            # Retrieve
            retrieved = backend.retrieve_chunks(
                prompt,
                scope=st.session_state.retrieval_scope,
                uploaded_chunks=all_chunks if all_chunks else None,
                top_k=6
            )
            
            # Generate answer
            answer, sources = backend.generate_answer(
                prompt,
                retrieved,
                conversation_history=st.session_state.messages
            )
    
    # Add assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
    
    st.rerun()
