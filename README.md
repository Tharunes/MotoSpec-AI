# MotoSpec AI

## Demo Video  
[![MotoSpec AI Demo](https://github.com/Tharunes/MotoSpec-AI/blob/main/Moto_SpecAI_Demo.mp4)



---

## Overview

MotoSpec AI is an intelligent PDF based question answering system.  
It extracts content from PDF files, generates embeddings, stores them in FAISS, and uses an Ollama local model to answer user queries with high accuracy.

This project is designed for mechanics, bike specifications, and technical documentation analysis, but it can be adapted for any PDF domain.

---

## Features

* Upload and process PDF files  
* Extract text using PyMuPDF  
* Clean and split content into chunks  
* Generate embeddings using Sentence Transformers  
* Store embeddings in FAISS  
* Query the system using a question  
* Retrieve and use relevant chunks through RAG  
* Generate final answer using an Ollama model

---


---

## Full System Workflow

1. User uploads a PDF  
2. System extracts text page by page  
3. Text is cleaned and chunked  
4. Embeddings are generated using a HuggingFace model  
5. FAISS index stores the embeddings  
6. User enters a question  
7. Query is converted to embedding  
8. FAISS retrieves the most relevant chunks  
9. Retrieved chunks are passed to Ollama LLM  
10. Final answer is returned to the frontend

---

## Project Directory Structure

MotoSpec-AI/
│─ app.py
│─ embeddings/
│─ pdfs/
│─ utils/
│─ templates/
│─ static/
│─ requirements.txt
│─ README.md



---

## Installation

### Step 1: Clone the repository
git clone https://github.com/Tharunes/MotoSpec-AI

cd MotoSpec-AI


### Step 2: Create a virtual environment
python -m venv venv
source venv/bin/activate # Mac or Linux
venv\Scripts\activate # Windows



### Step 3: Install Dependencies

### Step 4: Install Ollama and pull a model
Download from: https://ollama.com/download

Then run:ollama pull phi4:latest





Below is a simple diagram that will not break inside GitHub.

