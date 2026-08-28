# 🎓 RAG Deep Learning AI Tutor Web App

A production-ready RAG-based AI Tutor Web App designed to help students master deep learning and large language model concepts. 

The application parses the textbook **Foundations of Large Language Models** (provided in the root directory), segments it into optimized chunks, embeds them using `models/gemini-embedding-2`, indexes them in a persistent **ChromaDB** instance, and utilizes **gemini-3.5-flash** for answering questions.

---

## 🚀 Key Features

* **Authentic Tutor persona:** Follows customized instructions (Definition → Intuition → How it works → Example → Key takeaway).
* **Deterministic context extraction:** Similarity search utilizing HNSW cosine distance with Matryoshka Representation Learning (truncated dimension: 768) and custom task-types (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`).
* **Dynamic Chunker:** Automatically splits pages into blocks of 300–600 tokens with 10% overlap, preserving original page citations.
* **Portability & Efficiency:** Generates embeddings and database only **once**. The resulting `chroma_db/` folder is fully portable and can be committed to Git or packaged in Docker containers.
* **Secure Access:** Custom UI login authentication guarding entry.
* **Premium Client Design:** Glassmorphic modern interface styled with Outfit and Inter fonts.

---

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **LLM Engine:** Gemini 3.5 Flash (`gemini-3.5-flash`)
* **Embedding Model:** Gemini Embedding 2 (`models/gemini-embedding-2`)
* **Vector Store:** ChromaDB
* **PDF Parser:** PyMuPDF (`fitz`)
* **Language/SDK:** Python, Google GenAI SDK (`google-genai`)

---

## 📦 Directory Structure

```
├── .streamlit/
│   └── secrets.toml          # Streamlit Community Cloud secrets template
├── chroma_db/                # Persistent ChromaDB vector index (Created once)
├── foundations-of-large-language-models.pdf  # Course PDF source
├── .env                      # Docker / Local run env configuration template
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── preprocess.py             # Parser & Index Builder script
├── db_helper.py              # ChromaDB query client interface
├── auth.py                   # User authentication UI controller
└── app.py                    # Streamlit core client dashboard
```

---

## ⚙️ Quick Start

### 1. Prerequisites
Make sure you have **Python 3.10+** and a **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/).

### 2. Installation (Local Run)
Clone the repository and install the dependencies:

```bash
# Create a virtual environment
python -m venv myenv
source myenv/bin/activate  # On Windows: .\myenv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 3. Configure Secrets

Create a `.env` file in the root directory (or edit the existing `.env`):
```env
GEMINI_API_KEY=AIzaSyYourGeminiApiKeyHere
TUTOR_USERNAME=admin
TUTOR_PASSWORD=tutorpassword123
GEMINI_LLM_MODEL=gemini-3.5-flash
```

For Streamlit local run, configure `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "AIzaSyYourGeminiApiKeyHere"
TUTOR_USERNAME = "admin"
TUTOR_PASSWORD = "tutorpassword123"
```

---

## 💾 Ingesting PDF & Pre-generating Embeddings

To ensure that embeddings and chunks are **made only once** and are completely portable, run the ingestion script locally:

```bash
python preprocess.py
```

* **What this does:** It reads the PDF book, dynamically slices it into overlapping token chunks, requests 768-dimensional embeddings, and saves the database into `./chroma_db`.
* **Subsequent starts:** Once `./chroma_db` is populated, the Streamlit app loads it instantly without making embedding calls at startup.
* **Auto-build Fallback:** If you skip this command, the app will detect the missing DB at startup and prompt you to initialize it directly through the UI.

---

## 🖥️ Running the Application

### Option A: Local Run
Ensure you have run `preprocess.py` (or initialize it inside the browser), then launch:

```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

### Option B: Docker Container

You can package and run the application in Docker. The container loads the environment variables from your local `.env`.

**1. Build the Docker Image:**
```bash
docker build -t deep-learning-tutor .
```

**2. Run the Container:**
```bash
docker run -d -p 8501:8501 --env-file .env -v ${PWD}/chroma_db:/app/chroma_db deep-learning-tutor
```

---

### Option C: Docker Compose (Recommended)

To run the application and mount the database folder automatically:

```bash
# Start container in background
docker-compose up -d

# Stop container
docker-compose down
```

---

## 🌐 Deploying to Streamlit Community Cloud

Streamlit Community Cloud allows free hosting of Streamlit apps directly from GitHub.

### 1. Ingest Embeddings
Make sure you have run `python preprocess.py` locally. This creates the `./chroma_db` folder containing the indexed vector chunks.

### 2. Push to GitHub
Commit your code **including the `chroma_db/` folder**. Since the database folder is precomputed, the deployed app will start up instantly and will not need to parse the PDF or re-download/re-embed text.

```bash
git add .
git commit -m "Add core application files and precomputed vector database"
git push origin main
```

### 3. Deploy App
1. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and log in.
2. Click **New App**, select your GitHub Repository, Branch, and specify the main file path as `app.py`.
3. In **Advanced Settings**, paste your secrets:
   ```toml
   GEMINI_API_KEY = "AIzaSy..."
   TUTOR_USERNAME = "admin"
   TUTOR_PASSWORD = "your_chosen_secure_password"
   GEMINI_LLM_MODEL = "gemini-3.5-flash"
   ```
4. Click **Deploy**.
