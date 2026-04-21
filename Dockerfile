# Use the official Python lightweight image
FROM python:3.10-slim

# Set up a new user named "user" with user ID 1000 (Hugging Face Spaces requirement)
RUN useradd -m -u 1000 user

# Define the user home directory and path
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Set the working directory to the user's home directory
WORKDIR $HOME/app

# Install system dependencies (build-essential for compiling standard tools if needed)
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container and set ownership to 'user'
COPY --chown=user requirements.txt .

# Install python dependencies as the non-root user
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy the rest of the application files into the container
COPY --chown=user . .

# Ensure the Data directory is explicitly created with full read/write permissions
# This is completely required since our Streamlit pipeline organically writes SQLite .db files per-session!
RUN mkdir -p $HOME/app/Data && chmod -R 777 $HOME/app/Data

# Switch to the non-root 'user' context before running the app
USER user

# Hugging Face Spaces natively expose port 7860
EXPOSE 7860

# Execute the bridge app.py using Streamlit bound to the HF target port
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
