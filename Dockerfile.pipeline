# Dockerfile.pipeline - the DEPLOYMENT image: runs the ML pipeline and nothing else.
# (Dockerfile is the DEVELOPMENT image with JupyterLab; this one is small and has no Jupyter.)

# Start from an official small Python image, like moving into a room that already has Python installed
FROM python:3.11-slim

# Make /app the working folder inside the container
WORKDIR /app

# Copy only the package list first, so Docker can reuse the install step next time (faster rebuilds)
COPY requirements-pipeline.txt .

# Install only what the pipeline needs; --no-cache-dir keeps the image small
RUN pip install --no-cache-dir -r requirements-pipeline.txt

# Copy the pipeline itself: settings, launcher, source code and the data
COPY config.yaml run.sh ./
COPY src ./src
COPY data ./data

# When the container starts, run the whole pipeline (CSV -> SQLite -> train -> evaluate -> save)
CMD ["bash", "run.sh"]