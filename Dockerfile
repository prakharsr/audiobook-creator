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

# Install uv - the tool that installs the locked closure below - pinned, and pinned forward.
# Every uv before 0.13.4 verifies TLS against a vendored copy of the root-certs bundle that
# still trusts the emSign ECC Root CA - G3, whose intermediate CA keys were compromised
# (GHSA-hq85-5cpj-mr62, CRITICAL). It is uv, not certifi, that fetches the wheels this image
# runs on, so the certifi bump inside requirements.txt does not cover this step. The same floor
# clears GHSA-4gg8-gxpx-9rph (fixed 0.11.15) and GHSA-pjjw-68hj-v9mw (0.11.6). The pin is not
# paid for in reproducibility: measured 2026-11-26, uv 0.13.4 exports the committed uv.lock with
# the same 197 name==version pairs the 0.8.11 export carried (the only difference is the -o path
# written into the generated header). The offline guard tests/test_app_dependency_lock.py reddens
# if this line loses its version or drops below that floor; only a docker build can confirm
# 0.13.4 still takes the install flags below.
RUN pip install uv==0.13.4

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
