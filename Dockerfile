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

# Install uv - the tool that installs the locked closure below - pinned to an advisory floor.
# Every uv before 0.13.4 verifies TLS against a vendored copy of the root-certs bundle that
# still trusts the emSign ECC Root CA - G3, whose intermediate CA keys were compromised
# (GHSA-hq85-5cpj-mr62, CRITICAL, first patched exactly at 0.13.4). It is uv, not certifi, that
# fetches the wheels this image runs on, so the certifi bump inside requirements.txt does not
# cover this step; the same floor clears GHSA-4gg8-gxpx-9rph (0.11.15), GHSA-pjjw-68hj-v9mw
# (0.11.6) and the Windows-only GHSA-2cv4-cqwr-gwf7 (0.12.18). It is a floor, not a target: the
# next dependency scan moves it up and measures whatever it lands on.
# Two claims about this pin, and they are no longer in the same state. Re-measured 2026-11-27
# against the committed lock: 0.13.4 exports requirements.txt holding the 197 name==version pairs
# AND the 197 `sys_platform == 'linux'` markers, byte for byte (the export was written over the
# committed file and `git diff` came back empty), so the export equivalence is now MEASURED for
# this pin rather than inferred. It is NOT true of the older uv: 0.8.11 - what sits on this box's
# PATH, and what the offline guard shells out to - exports the same 197 names at the same 197
# versions with no platform markers at all, because the revision-5 lock carries the platform
# constraint only in its header. The guard now counts those markers on every pin line, so a
# regeneration by a resolver that drops them reddens instead of passing every name/version check.
# Still inferred: that 0.13.4 takes the install flags below. Only a docker build settles that.
# The offline guard tests/test_app_dependency_lock.py reddens if this line loses its version or
# drops below that floor.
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
