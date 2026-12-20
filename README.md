# AI-Powered Career Assistant

An AI-powered career guidance application built with **Streamlit**. It
helps job seekers explore IT career opportunities by matching uploaded
resumes with job descriptions and answering career-related questions
through a Retrieval-Augmented Generation (RAG) chatbot.

![AI-Powered Career Assistant screenshot](assets/Resume%20Screening.png)

## Features

-   **Semantic resume--job matching:** Uses Sentence-BERT embeddings and
    cosine similarity to rank relevant IT job roles.
-   **Multi-format resume parsing:** Extracts text from PDF, DOCX, PPTX,
    and TXT files.
-   **RAG career chatbot:** Retrieves relevant information from a FAISS
    knowledge base and uses a Groq-hosted language model to generate
    answers.
-   **IT career knowledge base:** Covers job descriptions, required
    skills, and certifications.
-   **Streamlit interface:** Provides Home, Resume Matcher, and Chatbot
    sections in a dark-themed UI.

## Tech Stack

-   **Frontend / App:** Streamlit
-   **Language:** Python
-   **Resume matching:** Sentence Transformers (`all-MiniLM-L6-v2`),
    cosine similarity
-   **RAG / LLM orchestration:** LangChain
-   **Vector store:** FAISS
-   **Chat model:** Groq API (configured model: `openai/gpt-oss-120b`)
-   **Embeddings:** Hugging Face sentence-transformer embeddings
-   **Data:** Hugging Face Datasets
-   **Document parsing:** PyMuPDF, `docx2txt`, `python-pptx`

## Project Structure

``` text
AI-Powered-Career-Assistant/
├── app.py
├── requirements.txt
├── README.md
├── assets/
│   ├── Resume Screening.png
│   └── banner7.png
└── faiss_index/
    ├── index.faiss
    └── index.pkl
```

Keep the `faiss_index/` directory and its required FAISS files in the
project if you want the chatbot to load the existing knowledge base.
Keep the screenshot in `assets/` so it displays in this README on
GitHub.

## Setup and Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create this file:

``` text
.streamlit/secrets.toml
```

Add your own Groq API key:

``` toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Get an API key from [Groq Console](https://console.groq.com/keys).

**Important:** Never commit your API key or put it directly in `app.py`.
Add `.streamlit/secrets.toml` to `.gitignore`. For Streamlit Community
Cloud, add `GROQ_API_KEY` under the app's **Settings → Secrets**.

### 5. Check the app's configuration

Make sure `app.py` reads the key from Streamlit secrets, for example:

``` python
groq_api_key = st.secrets["GROQ_API_KEY"]
```

Make sure the model name used in `ChatGroq` is available to your Groq
account. The model shown in the app screenshot is `openai/gpt-oss-120b`.

Also update any machine-specific paths (such as Google Drive paths) to
paths inside the repository or to Streamlit secrets/configuration. The
FAISS loader should point to the repository's `faiss_index/` directory.

### 6. Run the app

``` bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1.  Push the project to a GitHub repository.

2.  Open [Streamlit Community Cloud](https://share.streamlit.io/).

3.  Create a new app and select the repository, branch, and `app.py`.

4.  Open the app's **Settings → Secrets** and add:

    ``` toml
    GROQ_API_KEY = "your_groq_api_key_here"
    ```

5.  Deploy the app.

Ensure `requirements.txt`, the `assets/` folder, and the required FAISS
index files are committed to the repository. Large model files or
datasets may need to be downloaded at runtime or stored using an
appropriate external hosting option.

## Security

-   Do not commit API keys, passwords, or private credentials.
-   If an API key was ever pasted into source code or shared publicly,
    revoke it and generate a new one.
-   Keep `.streamlit/secrets.toml` out of Git.

## Notes

-   The chatbot requires a valid Groq API key and a loadable FAISS
    vector index.
-   The resume matcher downloads its Sentence Transformer model when it
    is first initialized.
-   The app's dataset and model availability depend on the configured
    Hugging Face dataset/model repositories.

## Author

**Your Name**

If you find this project useful, consider giving the repository a ⭐.
