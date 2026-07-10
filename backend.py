"""DocuMind AI - Enhanced Backend for Document Intelligence RAG

Professional document assistant with:
- Multi-format parsing (PDF, TXT, DOCX, PPTX)
- Automatic document summarization
- Smart chunking with overlap
- Intelligent retrieval with scope controls
- Multi-turn conversation support
"""

import os
import re
import hashlib
from typing import List, Dict, Optional, Tuple
from io import BytesIO
import warnings

# Core dependencies
import pandas as pd
import numpy as np
from databricks import sql
from databricks.sdk.core import Config
import mlflow.deployments

# Suppress warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DOCUMENT PARSING
# ============================================================================

def parse_pdf(pdf_bytes: bytes, filename: str) -> Tuple[str, List[Dict]]:
    """
    Parse PDF and extract text with page metadata.
    
    Returns:
        Tuple of (full_text, page_metadata_list)
    """
    try:
        import fitz  # PyMuPDF
        
        pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        
        full_text = []
        page_metadata = []
        
        for page_num in range(len(pdf_document)):
            page = pdf_document[page_num]
            page_text = page.get_text().strip()
            
            if page_text:
                full_text.append(page_text)
                page_metadata.append({
                    "page_number": page_num + 1,
                    "text": page_text
                })
        
        pdf_document.close()
        
        return "\n\n".join(full_text), page_metadata
        
    except Exception as e:
        raise Exception(f"PDF parsing failed: {str(e)}")


def parse_txt(txt_bytes: bytes, filename: str) -> Tuple[str, List[Dict]]:
    """
    Parse TXT file safely.
    
    Returns:
        Tuple of (full_text, section_metadata_list)
    """
    try:
        # Try UTF-8 first, fallback to latin-1
        try:
            text = txt_bytes.decode('utf-8')
        except:
            text = txt_bytes.decode('latin-1', errors='ignore')
        
        text = text.strip()
        
        # Split into sections (by double newline or more)
        sections = [s.strip() for s in re.split(r'\n\s*\n', text) if s.strip()]
        
        section_metadata = []
        for idx, section in enumerate(sections, 1):
            section_metadata.append({
                "section_number": idx,
                "text": section
            })
        
        return text, section_metadata
        
    except Exception as e:
        raise Exception(f"TXT parsing failed: {str(e)}")


def parse_docx(docx_bytes: bytes, filename: str) -> Tuple[str, List[Dict]]:
    """
    Parse DOCX and extract paragraphs and tables.
    
    Returns:
        Tuple of (full_text, paragraph_metadata_list)
    """
    try:
        from docx import Document
        
        doc = Document(BytesIO(docx_bytes))
        
        full_text = []
        para_metadata = []
        para_num = 0
        
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                para_num += 1
                full_text.append(text)
                para_metadata.append({
                    "paragraph_number": para_num,
                    "text": text
                })
        
        # Extract tables
        for table_idx, table in enumerate(doc.tables, 1):
            table_text = []
            for row in table.rows:
                row_text = " | ".join([cell.text.strip() for cell in row.cells])
                if row_text:
                    table_text.append(row_text)
            
            if table_text:
                para_num += 1
                table_content = "\n".join(table_text)
                full_text.append(f"[Table {table_idx}]\n{table_content}")
                para_metadata.append({
                    "paragraph_number": para_num,
                    "text": table_content,
                    "is_table": True,
                    "table_number": table_idx
                })
        
        return "\n\n".join(full_text), para_metadata
        
    except Exception as e:
        raise Exception(f"DOCX parsing failed: {str(e)}")


def parse_pptx(pptx_bytes: bytes, filename: str) -> Tuple[str, List[Dict]]:
    """
    Parse PPTX and extract text from slides.
    
    Returns:
        Tuple of (full_text, slide_metadata_list)
    """
    try:
        from pptx import Presentation
        
        prs = Presentation(BytesIO(pptx_bytes))
        
        full_text = []
        slide_metadata = []
        
        for slide_num, slide in enumerate(prs.slides, 1):
            slide_text = []
            
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text.strip())
            
            if slide_text:
                slide_content = "\n".join(slide_text)
                full_text.append(f"[Slide {slide_num}]\n{slide_content}")
                slide_metadata.append({
                    "slide_number": slide_num,
                    "text": slide_content
                })
        
        return "\n\n".join(full_text), slide_metadata
        
    except Exception as e:
        raise Exception(f"PPTX parsing failed: {str(e)}")


def parse_document(file_bytes: bytes, filename: str, file_type: str) -> Tuple[str, List[Dict], int]:
    """
    Parse document based on file type.
    
    Returns:
        Tuple of (full_text, metadata_list, page_count)
    """
    file_type = file_type.lower()
    
    if file_type == 'pdf':
        full_text, metadata = parse_pdf(file_bytes, filename)
        page_count = len(metadata)
    elif file_type == 'txt':
        full_text, metadata = parse_txt(file_bytes, filename)
        page_count = len(metadata)  # Sections count
    elif file_type == 'docx':
        full_text, metadata = parse_docx(file_bytes, filename)
        page_count = len(metadata)  # Paragraph count
    elif file_type == 'pptx':
        full_text, metadata = parse_pptx(file_bytes, filename)
        page_count = len(metadata)  # Slide count
    else:
        raise ValueError(f"Unsupported file type: {file_type}")
    
    return full_text, metadata, page_count


# ============================================================================
# SMART CHUNKING
# ============================================================================

def create_chunks_with_overlap(
    text: str,
    metadata_list: List[Dict],
    file_type: str,
    chunk_size: int = 1000,
    overlap: int = 200
) -> List[Dict]:
    """
    Create chunks with overlap, preserving metadata.
    
    Args:
        text: Full document text
        metadata_list: List of metadata (pages/sections/paragraphs/slides)
        file_type: Type of file (pdf/txt/docx/pptx)
        chunk_size: Target chunk size in characters
        overlap: Overlap size in characters
    
    Returns:
        List of chunk dictionaries
    """
    chunks = []
    chunk_id = 0
    
    # Determine metadata key based on file type
    if file_type == 'pdf':
        meta_key = 'page_number'
    elif file_type == 'txt':
        meta_key = 'section_number'
    elif file_type == 'docx':
        meta_key = 'paragraph_number'
    elif file_type == 'pptx':
        meta_key = 'slide_number'
    else:
        meta_key = 'section_number'
    
    # Process each metadata item
    for meta in metadata_list:
        item_text = meta['text']
        meta_value = meta.get(meta_key, 0)
        
        # If item is small enough, keep as single chunk
        if len(item_text) <= chunk_size:
            chunks.append({
                'chunk_id': chunk_id,
                'chunk_text': item_text,
                'source_metadata': {
                    meta_key: meta_value,
                    'is_table': meta.get('is_table', False)
                }
            })
            chunk_id += 1
        else:
            # Split large item into overlapping chunks
            start = 0
            while start < len(item_text):
                end = start + chunk_size
                chunk_text = item_text[start:end]
                
                # Try to break at paragraph or sentence boundary
                if end < len(item_text):
                    # Look for paragraph break
                    last_para = chunk_text.rfind('\n\n')
                    if last_para > chunk_size // 2:
                        chunk_text = chunk_text[:last_para]
                    else:
                        # Look for sentence break
                        last_period = chunk_text.rfind('. ')
                        if last_period > chunk_size // 2:
                            chunk_text = chunk_text[:last_period + 1]
                
                chunks.append({
                    'chunk_id': chunk_id,
                    'chunk_text': chunk_text.strip(),
                    'source_metadata': {
                        meta_key: meta_value,
                        'is_table': meta.get('is_table', False)
                    }
                })
                chunk_id += 1
                
                # Move start forward by (chunk_size - overlap)
                start = start + chunk_size - overlap
    
    return chunks


# ============================================================================
# DOCUMENT INTELLIGENCE BACKEND
# ============================================================================

class DocuMindBackend:
    """Enhanced backend for DocuMind AI Document Intelligence Assistant."""
    
    def __init__(
        self,
        warehouse_id: str = "132e6db9304eeebf",
        catalog: str = "workspace",
        schema: str = "documind_ai",
        model_endpoint: str = "databricks-meta-llama-3-3-70b-instruct"
    ):
        self.warehouse_id = warehouse_id
        self.catalog = catalog
        self.schema = schema
        self.model_endpoint = model_endpoint
        
        self.config = Config()
        self.llm_client = mlflow.deployments.get_deploy_client("databricks")
        self._connection = None
    
    def get_sql_connection(self):
        """Get or create SQL connection."""
        if self._connection is None:
            self._connection = sql.connect(
                server_hostname=os.environ.get("DATABRICKS_HOST"),
                http_path=f"/sql/1.0/warehouses/{self.warehouse_id}",
                credentials_provider=lambda: {
                    "Authorization": f"Bearer {os.environ.get('DATABRICKS_TOKEN')}"
                }
            )
        return self._connection
    
    def process_document(
        self, file_bytes: bytes, filename: str, file_size: int
    ) -> Dict:
        """
        Process uploaded document: parse, chunk, and prepare for RAG.
        
        Returns:
            Document info dictionary with chunks
        """
        try:
            # Determine file type
            file_type = filename.split('.')[-1].lower()
            
            # Generate document ID
            content_hash = hashlib.md5(file_bytes).hexdigest()[:12]
            doc_id = f"{filename}_{file_size}_{content_hash}"
            
            # Parse document
            full_text, metadata_list, page_count = parse_document(
                file_bytes, filename, file_type
            )
            
            # Create chunks
            chunks = create_chunks_with_overlap(
                full_text, metadata_list, file_type
            )
            
            # Add document-level metadata to each chunk
            for chunk in chunks:
                chunk['document_id'] = doc_id
                chunk['filename'] = filename
                chunk['file_type'] = file_type
            
            return {
                'document_id': doc_id,
                'filename': filename,
                'file_type': file_type,
                'file_size': file_size,
                'page_count': page_count,
                'chunk_count': len(chunks),
                'chunks': chunks,
                'full_text': full_text[:5000]  # Store first 5000 chars for summary
            }
            
        except Exception as e:
            raise Exception(f"Document processing failed: {str(e)}")
    
    def generate_summary(self, document_info: Dict) -> str:
        """
        Generate automatic document summary using hierarchical approach.
        
        Args:
            document_info: Document dictionary with chunks
        
        Returns:
            Formatted summary string
        """
        try:
            chunks = document_info['chunks']
            filename = document_info['filename']
            
            # For short documents (< 10 chunks), summarize directly
            if len(chunks) <= 10:
                context = "\n\n".join([c['chunk_text'] for c in chunks[:10]])
                return self._generate_final_summary(context, filename)
            
            # For long documents, use hierarchical summarization
            # Step 1: Summarize groups of chunks
            group_size = 8
            intermediate_summaries = []
            
            for i in range(0, len(chunks), group_size):
                group = chunks[i:i + group_size]
                group_text = "\n\n".join([c['chunk_text'] for c in group])
                
                # Limit group text size
                if len(group_text) > 4000:
                    group_text = group_text[:4000] + "..."
                
                summary = self._summarize_chunk_group(group_text)
                intermediate_summaries.append(summary)
            
            # Step 2: Combine intermediate summaries
            combined = "\n\n".join(intermediate_summaries)
            
            # Step 3: Generate final structured summary
            return self._generate_final_summary(combined, filename)
            
        except Exception as e:
            return f"Summary generation failed: {str(e)[:100]}"
    
    def _summarize_chunk_group(self, text: str) -> str:
        """Summarize a group of chunks."""
        prompt = f"""Summarize the key information from this document section concisely:

{text}

Provide a brief summary (2-3 sentences) of the main points."""
        
        try:
            response = self.llm_client.predict(
                endpoint=self.model_endpoint,
                inputs={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 200,
                    "temperature": 0.3
                }
            )
            
            if isinstance(response, dict) and 'choices' in response:
                return response['choices'][0]['message']['content'].strip()
            return str(response)
            
        except:
            return text[:500] + "..."  # Fallback to truncation
    
    def _generate_final_summary(self, content: str, filename: str) -> str:
        """Generate final structured summary."""
        prompt = f"""You are analyzing a document titled "{filename}".

Based on the following content, create a comprehensive structured summary:

{content}

Provide a summary with these sections:
1. **Document Overview**: Brief description of what this document is about (2-3 sentences)
2. **Main Topics**: List 3-5 key topics or themes
3. **Key Points**: List 4-6 important facts or takeaways
4. **Key Terms**: List 5-8 important terms or concepts mentioned
5. **Suggested Questions**: List 3-4 questions that could be answered from this document

Format your response clearly with section headers."""
        
        try:
            response = self.llm_client.predict(
                endpoint=self.model_endpoint,
                inputs={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 600,
                    "temperature": 0.3
                }
            )
            
            if isinstance(response, dict) and 'choices' in response:
                return response['choices'][0]['message']['content'].strip()
            return str(response)
            
        except Exception as e:
            return f"📄 Document: {filename}\n\nSummary generation encountered an error. Please try asking specific questions about the document."
    
    def retrieve_chunks(
        self,
        question: str,
        scope: str = "uploaded",
        uploaded_chunks: Optional[List[Dict]] = None,
        top_k: int = 6
    ) -> List[Dict]:
        """
        Retrieve relevant chunks with scope control.
        
        Args:
            question: User question
            scope: "uploaded", "knowledge_base", or "all"
            uploaded_chunks: Session-uploaded document chunks
            top_k: Number of chunks to retrieve
        
        Returns:
            List of relevant chunks with metadata
        """
        results = []
        
        if scope in ["uploaded", "all"] and uploaded_chunks:
            results.extend(self._retrieve_from_uploaded(question, uploaded_chunks, top_k))
        
        if scope in ["knowledge_base", "all"]:
            results.extend(self._retrieve_from_uc(question, top_k))
        
        # Deduplicate and rank
        results = self._rank_and_deduplicate(results, top_k)
        
        return results
    
    def _retrieve_from_uploaded(
        self, question: str, uploaded_chunks: List[Dict], top_k: int
    ) -> List[Dict]:
        """Retrieve from uploaded documents using BM25-style scoring."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        if not uploaded_chunks:
            return []
        
        try:
            # Extract chunk texts
            chunk_texts = [c['chunk_text'] for c in uploaded_chunks]
            
            # TF-IDF vectorization
            vectorizer = TfidfVectorizer(
                max_features=500,
                stop_words='english',
                ngram_range=(1, 2)
            )
            
            # Fit and transform
            tfidf_matrix = vectorizer.fit_transform(chunk_texts + [question])
            
            # Calculate cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            similarities = cosine_similarity(tfidf_matrix[-1:], tfidf_matrix[:-1]).flatten()
            
            # Get top indices
            top_indices = similarities.argsort()[-top_k:][::-1]
            
            results = []
            for idx in top_indices:
                if similarities[idx] > 0:
                    chunk = uploaded_chunks[idx].copy()
                    chunk['relevance_score'] = float(similarities[idx])
                    chunk['source'] = 'uploaded'
                    results.append(chunk)
            
            return results
            
        except:
            # Fallback to keyword matching
            return self._keyword_retrieve(question, uploaded_chunks, top_k)
    
    def _keyword_retrieve(
        self, question: str, chunks: List[Dict], top_k: int
    ) -> List[Dict]:
        """Fallback keyword-based retrieval."""
        keywords = self._extract_keywords(question)
        
        scored_chunks = []
        for chunk in chunks:
            text = chunk['chunk_text'].lower()
            score = sum(1 for kw in keywords if kw in text)
            if score > 0:
                chunk_copy = chunk.copy()
                chunk_copy['relevance_score'] = score
                chunk_copy['source'] = 'uploaded'
                scored_chunks.append(chunk_copy)
        
        scored_chunks.sort(key=lambda x: x['relevance_score'], reverse=True)
        return scored_chunks[:top_k]
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        words = text.split()
        
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'should', 'could', 'can', 'may', 'might', 'must', 'what',
            'when', 'where', 'who', 'which', 'how', 'why', 'this', 'that', 'these',
            'those', 'it', 'its', 'about', 'explain', 'tell', 'me', 'you'
        }
        
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        return keywords[:15]
    
    def _retrieve_from_uc(self, question: str, top_k: int) -> List[Dict]:
        """Retrieve from Unity Catalog knowledge base."""
        keywords = self._extract_keywords(question)
        
        if not keywords:
            return []
        
        keyword_conditions = " OR ".join(
            [f"LOWER(c.chunk_text) LIKE '%{kw}%'" for kw in keywords[:5]]
        )
        
        query = f"""
        SELECT 
            c.chunk_text,
            d.filename,
            p.page_number,
            c.chunk_index
        FROM {self.catalog}.{self.schema}.chunks c
        JOIN {self.catalog}.{self.schema}.silver_pages p ON c.page_id = p.page_id
        JOIN {self.catalog}.{self.schema}.bronze_documents d ON p.doc_id = d.doc_id
        WHERE {keyword_conditions}
        LIMIT {top_k * 2}
        """
        
        try:
            conn = self.get_sql_connection()
            cursor = conn.cursor()
            cursor.execute(query)
            results = cursor.fetchall()
            cursor.close()
            
            chunks = []
            for row in results:
                score = sum(1 for kw in keywords if kw in row[0].lower())
                if score > 0:
                    chunks.append({
                        'chunk_text': row[0],
                        'filename': row[1],
                        'source_metadata': {'page_number': row[2]},
                        'chunk_index': row[3],
                        'relevance_score': score,
                        'source': 'knowledge_base'
                    })
            
            chunks.sort(key=lambda x: x['relevance_score'], reverse=True)
            return chunks[:top_k]
            
        except Exception as e:
            print(f"UC retrieval error: {str(e)}")
            return []
    
    def _rank_and_deduplicate(self, chunks: List[Dict], top_k: int) -> List[Dict]:
        """Rank and deduplicate retrieved chunks."""
        # Sort by relevance score
        chunks.sort(key=lambda x: x.get('relevance_score', 0), reverse=True)
        
        # Deduplicate by text similarity
        unique_chunks = []
        seen_texts = set()
        
        for chunk in chunks:
            text = chunk['chunk_text'][:100].lower()
            if text not in seen_texts:
                unique_chunks.append(chunk)
                seen_texts.add(text)
                
                if len(unique_chunks) >= top_k:
                    break
        
        return unique_chunks
    
    def generate_answer(
        self,
        question: str,
        retrieved_chunks: List[Dict],
        conversation_history: Optional[List[Dict]] = None
    ) -> Tuple[str, List[Dict]]:
        """
        Generate grounded answer with conversation context.
        
        Args:
            question: User question
            retrieved_chunks: Retrieved chunks
            conversation_history: Recent conversation messages
        
        Returns:
            Tuple of (answer, sources)
        """
        if not retrieved_chunks:
            return (
                "I don't have any documents to search. Please upload a document to get started.",
                []
            )
        
        # Build context
        context_parts = []
        sources = []
        
        for i, chunk in enumerate(retrieved_chunks, 1):
            filename = chunk.get('filename', 'Unknown')
            
            # Get source reference
            if 'source_metadata' in chunk:
                meta = chunk['source_metadata']
                if 'page_number' in meta:
                    ref = f"Page {meta['page_number']}"
                elif 'slide_number' in meta:
                    ref = f"Slide {meta['slide_number']}"
                elif 'section_number' in meta:
                    ref = f"Section {meta['section_number']}"
                elif 'paragraph_number' in meta:
                    ref = f"Paragraph {meta['paragraph_number']}"
                else:
                    ref = "Section"
            else:
                ref = "Section"
            
            context_parts.append(
                f"[Source {i}] {filename} - {ref}\n{chunk['chunk_text']}\n"
            )
            
            # Track sources
            source_key = f"{filename}__{ref}"
            if not any(s.get('key') == source_key for s in sources):
                sources.append({
                    'key': source_key,
                    'filename': filename,
                    'reference': ref,
                    'snippet': chunk['chunk_text'][:150] + "..."
                })
        
        context = "\n".join(context_parts)
        
        # Build conversation context
        conv_context = ""
        if conversation_history and len(conversation_history) > 1:
            recent = conversation_history[-6:]  # Last 3 exchanges
            conv_parts = []
            for msg in recent:
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                if role == 'user':
                    conv_parts.append(f"User: {content}")
                else:
                    conv_parts.append(f"Assistant: {content[:200]}")
            conv_context = "\n".join(conv_parts)
        
        # Build prompt
        system_prompt = """You are DocuMind AI, an intelligent document assistant.

Your role:
- Answer questions based ONLY on the provided document context
- Provide clear, well-structured, educational answers
- If the user asks for explanation, explain the content from the documents
- Use conversation history to understand follow-up questions
- If the context doesn't contain the answer, say: "I couldn't find enough information in the selected documents to answer that question."

Rules:
- Do not fabricate facts
- Do not use outside knowledge
- Quote relevant passages when helpful
- Be concise but thorough for educational questions
"""
        
        user_prompt = f"""Document Context:
{context}"""
        
        if conv_context:
            user_prompt += f"""

Recent Conversation:
{conv_context}"""
        
        user_prompt += f"""

User Question:
{question}

Provide a clear, grounded answer based on the document context above."""
        
        try:
            response = self.llm_client.predict(
                endpoint=self.model_endpoint,
                inputs={
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "max_tokens": 700,
                    "temperature": 0.1
                }
            )
            
            if isinstance(response, dict) and 'choices' in response:
                answer = response['choices'][0]['message']['content']
            else:
                answer = str(response)
            
            return answer.strip(), sources
            
        except Exception as e:
            error_msg = str(e)
            if "rate limit" in error_msg.lower():
                return "The model is currently rate limited. Please try again in a moment.", []
            elif "permission" in error_msg.lower():
                return "I don't have permission to access the language model. Please check the configuration.", []
            else:
                return f"I encountered an error while generating the answer: {error_msg[:100]}", []
    
    def close(self):
        """Close SQL connection."""
        if self._connection:
            self._connection.close()
            self._connection = None
