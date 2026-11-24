# Python patch pinned on purpose (plan 6 decision 2): 3.12.16 is the current 3.12 security
# release as read on 2026-11-24, and the image tag must not move under the lock. Bump it
# with a fresh read of the 3.12 line, not by letting `3.12-slim` drift; the offline guard
# tests/test_app_dependency_lock.py reddens if this line loses its patch number.
FROM python:3.12.16-slim

WORKDIR /app

# Copy requirements file first (for better caching)
COPY requirements.txt .

# Install necessary dependencies, including FFmpeg, Calibre, and OpenGL libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    g++ \
    ffmpeg \
    curl \
    libegl1 \
    libopengl0 \
    libxcb-cursor0 \
    libnss3 \
    && rm -rf /var/lib/apt/lists/*

# Install uv package manager, pinned on purpose. uv is the tool that reads uv.lock and
# wrote requirements.txt, so an unpinned `pip install uv` moves the build every time the
# base layer is rebuilt (it takes 0.13.9 today, while the committed lock and export came
# from 0.8.11). 0.8.11 is the version verified to regenerate requirements.txt
# byte-for-byte; the offline guard tests/test_app_dependency_lock.py reddens if this line
# loses its version.
RUN pip install uv==0.8.11

# Install Calibre
RUN curl -sS https://download.calibre-ebook.com/linux-installer.sh | sh /dev/stdin

# ✅ Make Calibre CLI tools globally accessible
RUN ln -s /opt/calibre/ebook-convert /usr/local/bin/ebook-convert && \
    ln -s /opt/calibre/ebook-meta /usr/local/bin/ebook-meta

# Set PYTHONPATH
ENV PYTHONPATH=/app

# Install Python dependencies from the lock's export (regenerate it, don't hand-edit this
# file - the command is in the export's own header and in the guard's docstring).
#
# --no-deps stays, and not for speed: requirements.txt is now uv.lock's full linux runtime
# closure, so there is nothing left for a resolver to add - while uv's dependency checker
# would *reject* this set, because textract 1.6.5 caps six/argcomplete/docx2txt below what
# the image has installed since 2025-11-15 (pyproject.toml overrides those caps so the lock
# can describe reality). Dropping --no-deps therefore breaks the build rather than fixing it.
RUN uv pip install --system --no-cache-dir --no-deps -r requirements.txt

# Copy the rest of the application files
COPY . .

# ✅ Create the `generated_audiobooks` directory
RUN mkdir -p /app/generated_audiobooks

# Expose the port
EXPOSE 7860

# Run the application with Uvicorn
CMD ["uvicorn", "--access-log", "app:app", "--host", "0.0.0.0", "--port", "7860"]
