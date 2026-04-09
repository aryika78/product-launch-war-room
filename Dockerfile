FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer — only rebuilds if requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK VADER lexicon
RUN python -c "import nltk; nltk.download('vader_lexicon', quiet=True)"

# Copy project files
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Default: run the CLI system, then launch the dashboard
CMD ["sh", "-c", "python main.py && streamlit run app.py --server.port=8501 --server.address=0.0.0.0"]
